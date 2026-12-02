"""Agents: the three decision-makers.

Two brains, one interface:
  * baseline (deterministic heuristics) — runs with no API key, always valid.
  * LLM (structured output) — used when an API key is set; any failure falls
    back to baseline and says so in the plan notes. Provider is chosen with
    SUPPLY_CHAIN_PROVIDER=anthropic|openai and defaults to Anthropic when
    ANTHROPIC_API_KEY is set, otherwise OpenAI. Model via SUPPLY_CHAIN_MODEL
    (default claude-sonnet-4-6 for Anthropic, gpt-4o-mini for OpenAI).

Both produce the same Pydantic schemas, so the graph, the approval gate and
the simulator never know which brain was used.
"""
from __future__ import annotations

import os
import time

from src.schemas import LogisticsPlan, Plan, ProductionOrder, ProductionPlan, TransferOrder
from src.tools import FACTORY_WAREHOUSE, SupplyData, check_capacity, lane_cost


def _llm_provider() -> str:
    """Which LLM provider to use: explicit env, else Anthropic if its key is set."""
    provider = os.environ.get("SUPPLY_CHAIN_PROVIDER", "").lower()
    if provider in ("anthropic", "openai"):
        return provider
    return "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "openai"


def _llm_model(provider: str) -> str:
    """Model id: explicit env, else the per-provider default."""
    if os.environ.get("SUPPLY_CHAIN_MODEL"):
        return os.environ["SUPPLY_CHAIN_MODEL"]
    return "claude-sonnet-4-6" if provider == "anthropic" else "gpt-4o-mini"


def _llm_desc() -> str:
    provider = _llm_provider()
    return f"{provider}/{_llm_model(provider)}"


class LLMUnavailableError(RuntimeError):
    """Raised when LLM mode was requested but no usable model is available."""


# ---------------------------------------------------------------------------
# Baseline (deterministic) agents
# ---------------------------------------------------------------------------
def baseline_net_need(data: SupplyData) -> dict[str, int]:
    """Planner: how much of each SKU must be produced (demand - on-hand)."""
    return data.net_need_by_sku()


def baseline_placement(data: SupplyData, need: dict[str, int]) -> ProductionPlan:
    """Placement: assign net need to factories, cheapest first.

    Factories are tried in ascending unit-cost order, each filled up to its
    4-week capacity. Biggest need first, so large SKUs get the cheap capacity.
    """
    remaining_cap = {f: check_capacity(data, f) for f in data.factories["factory_id"]}
    pos: list[ProductionOrder] = []
    decisions: list[str] = []
    n = 0
    # Highest unit cost first: cheap factory capacity is scarce, so it goes to
    # the SKUs where it saves the most money (savings per unit scale with cost).
    for sku_id in sorted(need, key=lambda s: -data.sku_cost(s)):
        qty_left = need[sku_id]
        if qty_left == 0:
            decisions.append(f"{sku_id}: demand covered by on-hand stock, no production.")
            continue
        factories = sorted(
            data.factories["factory_id"],
            key=lambda f: data.factory_unit_cost(sku_id, f),
        )
        for fid in factories:
            if qty_left == 0:
                break
            take = min(qty_left, remaining_cap[fid])
            if take == 0:
                continue
            n += 1
            unit_cost = data.factory_unit_cost(sku_id, fid)
            pos.append(
                ProductionOrder(
                    po_id=f"PO-{n:03d}",
                    sku_id=sku_id,
                    factory_id=fid,
                    quantity=int(take),
                    unit_cost_usd=unit_cost,
                    lead_time_days=int(data.factory(fid)["lead_time_days"]),
                )
            )
            remaining_cap[fid] -= take
            qty_left -= take
            decisions.append(
                f"{sku_id}: produce {take} at {fid} "
                f"(${unit_cost:.2f}/unit, {remaining_cap[fid]} capacity left)."
            )
        if qty_left > 0:
            decisions.append(
                f"{sku_id}: SHORT {qty_left} units — total factory capacity exhausted."
            )
    return ProductionPlan(purchase_orders=pos, notes="; ".join(decisions))


def baseline_production_plan(data: SupplyData) -> ProductionPlan:
    """Planner + Placement in one call (used by evals and the CLI shortcut)."""
    return baseline_placement(data, baseline_net_need(data))


def baseline_logistics_plan(data: SupplyData, prod: ProductionPlan) -> LogisticsPlan:
    """Logistics: serve each channel's demand from the cheapest lane first.

    Stock at a warehouse = on-hand + units produced there (POs land at the
    factory's warehouse). Draws cheapest lane first, so freight is minimised.
    """
    produced: dict[tuple[str, str], int] = {}
    for po in prod.purchase_orders:
        wh = FACTORY_WAREHOUSE[po.factory_id]
        produced[(po.sku_id, wh)] = produced.get((po.sku_id, wh), 0) + po.quantity

    available: dict[tuple[str, str], int] = {}
    for row in data.inventory.itertuples():
        available[(row.sku_id, row.warehouse_id)] = int(row.on_hand_units)
    for k, v in produced.items():
        available[k] = available.get(k, 0) + v

    tos: list[TransferOrder] = []
    decisions: list[str] = []
    n = 0
    # Worst-case lead time of stock produced at each warehouse (0 if none).
    produced_lead = {}
    for po in prod.purchase_orders:
        wh = FACTORY_WAREHOUSE[po.factory_id]
        produced_lead[wh] = max(produced_lead.get(wh, 0), po.lead_time_days)
    for (sku_id, channel), demand in sorted(data.demand_by_sku_channel().items()):
        qty_left = demand
        # On-time lanes first, then cheapest: a lane is "late" if the stock
        # behind it cannot arrive inside the 7-day service window.
        def lane_key(w: str):
            cost, transit = lane_cost(data, w, channel)
            late = 1 if produced_lead.get(w, 0) + transit > 7 or transit > 7 else 0
            return (late, cost)

        warehouses = sorted(data.warehouses["warehouse_id"], key=lane_key)
        for wh in warehouses:
            if qty_left == 0:
                break
            take = min(qty_left, available.get((sku_id, wh), 0))
            if take == 0:
                continue
            n += 1
            cost, transit = lane_cost(data, wh, channel)
            tos.append(
                TransferOrder(
                    to_id=f"TO-{n:03d}",
                    sku_id=sku_id,
                    warehouse_id=wh,
                    channel=channel,
                    quantity=int(take),
                    lane_cost_per_unit_usd=cost,
                    transit_days=transit,
                )
            )
            available[(sku_id, wh)] -= take
            qty_left -= take
        if qty_left > 0:
            decisions.append(
                f"{sku_id} -> {channel}: SHORT {qty_left} units (unfulfilled demand)."
            )
    notes = "; ".join(decisions) if decisions else "All channel demand covered from available stock."
    return LogisticsPlan(transfer_orders=tos, notes=notes)


def naive_plan(data: SupplyData) -> Plan:
    """The dumb baseline evals compare against: no optimisation at all.

    Produce everything at the MOST EXPENSIVE factory first (spilling over only
    when its capacity is exhausted) and ship via the MOST EXPENSIVE lane first.
    Same demand, same stock — only the decisions are worse. A cost-aware agent
    should beat this clearly on production + freight cost and on lateness
    (expensive factories also have the longest lead times).
    """
    need = data.net_need_by_sku()
    factories = sorted(
        data.factories["factory_id"],
        key=lambda f: float(data.factory(f)["cost_multiplier"]),
        reverse=True,
    )
    remaining_cap = {f: check_capacity(data, f) for f in factories}
    pos: list[ProductionOrder] = []
    n = 0
    for sku_id in sorted(need):
        qty_left = need[sku_id]
        for fid in factories:  # file order, NOT cheapest first
            if qty_left == 0:
                break
            take = min(qty_left, remaining_cap[fid])
            if take == 0:
                continue
            n += 1
            pos.append(
                ProductionOrder(
                    po_id=f"PO-{n:03d}",
                    sku_id=sku_id,
                    factory_id=fid,
                    quantity=int(take),
                    unit_cost_usd=data.factory_unit_cost(sku_id, fid),
                    lead_time_days=int(data.factory(fid)["lead_time_days"]),
                )
            )
            remaining_cap[fid] -= take
            qty_left -= take

    prod = ProductionPlan(purchase_orders=pos)
    produced: dict[tuple[str, str], int] = {}
    for po in pos:
        wh = FACTORY_WAREHOUSE[po.factory_id]
        produced[(po.sku_id, wh)] = produced.get((po.sku_id, wh), 0) + po.quantity
    available: dict[tuple[str, str], int] = {}
    for row in data.inventory.itertuples():
        available[(row.sku_id, row.warehouse_id)] = int(row.on_hand_units)
    for k, v in produced.items():
        available[k] = available.get(k, 0) + v

    tos: list[TransferOrder] = []
    n = 0
    for (sku_id, channel), demand in sorted(data.demand_by_sku_channel().items()):
        qty_left = demand
        # most expensive lane first — no cost awareness at all
        for wh in sorted(
            data.warehouses["warehouse_id"],
            key=lambda w: lane_cost(data, w, channel)[0],
            reverse=True,
        ):
            if qty_left == 0:
                break
            take = min(qty_left, available.get((sku_id, wh), 0))
            if take == 0:
                continue
            n += 1
            cost, transit = lane_cost(data, wh, channel)
            tos.append(
                TransferOrder(
                    to_id=f"TO-{n:03d}",
                    sku_id=sku_id,
                    warehouse_id=wh,
                    channel=channel,
                    quantity=int(take),
                    lane_cost_per_unit_usd=cost,
                    transit_days=transit,
                )
            )
            available[(sku_id, wh)] -= take
            qty_left -= take
    return Plan(
        purchase_orders=pos,
        transfer_orders=tos,
        decisions=["naive: most expensive factory, most expensive lane, no cost optimisation."],
        notes="Naive baseline (for eval comparison only).",
    )


# ---------------------------------------------------------------------------
# LLM agents (structured output, with baseline fallback)
# ---------------------------------------------------------------------------
def _data_summary(data: SupplyData) -> str:
    lines = ["SKUs (id, category, unit cost):"]
    for row in data.skus.itertuples():
        lines.append(f"  {row.sku_id} {row.category} ${row.unit_cost_usd:.2f}")
    lines.append("Factories (id, weekly capacity, cost multiplier, lead days):")
    for row in data.factories.itertuples():
        lines.append(
            f"  {row.factory_id} cap {row.capacity_units_per_week}/wk "
            f"x{row.cost_multiplier} lead {row.lead_time_days}d"
        )
    lines.append("Net need per SKU (demand - on-hand):")
    for sku, qty in data.net_need_by_sku().items():
        lines.append(f"  {sku}: {qty}")
    lines.append("Total demand: %d units" % data.total_demand())
    return "\n".join(lines)


def _llm() -> object:
    """Build the chat model, or raise a clear error if no key is configured."""
    provider = _llm_provider()
    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMUnavailableError(
                "LLM mode needs ANTHROPIC_API_KEY in the environment. "
                "Run without --llm (baseline mode) or export the key first."
            )
        from anthropic import Anthropic, omit
        from langchain_anthropic import ChatAnthropic

        # The installed Anthropic SDK sends the key as `Authorization: Bearer`,
        # but this environment only honours the key in the `X-Api-Key` header,
        # so send it there and drop the Bearer header. (A plain ChatAnthropic
        # gets a 401 "Invalid bearer" here.) The SDK's default API version
        # (2026-10-21) rejects `temperature`, so pin 2023-06-01, which
        # accepts temperature=0 and keeps runs deterministic.
        client = Anthropic(
            api_key=key,
            default_headers={
                "X-Api-Key": key,
                "Authorization": omit,
                "anthropic-version": "2023-06-01",
            },
        )
        # Generous output cap: the logistics plan is 60 transfer orders of JSON.
        return ChatAnthropic(
            model=_llm_model(provider), temperature=0, max_tokens=8192, client=client
        )
    if not os.environ.get("OPENAI_API_KEY"):
        raise LLMUnavailableError(
            "LLM mode needs OPENAI_API_KEY in the environment. "
            "Run without --llm (baseline mode) or export the key first."
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=_llm_model(provider), temperature=0)


def llm_production_plan(data: SupplyData) -> ProductionPlan:
    """Ask the LLM to produce the PO set, as structured output."""
    llm = _llm()
    prompt = (
        "You are the Planner + Placement agent for a consumer-goods supply chain.\n"
        "Decide what to produce and at which factory. Rules:\n"
        "- Produce exactly the net need per SKU (never more, never less unless capacity forces a shortfall).\n"
        "- Prefer cheaper factories (unit cost = SKU cost x factory multiplier).\n"
        "- Never exceed a factory's 4-week capacity (weekly capacity x 4).\n"
        "- Lead time and unit cost must match the data below.\n\n"
        + _data_summary(data)
    )
    t0 = time.time()
    try:
        result = llm.with_structured_output(ProductionPlan).invoke(prompt)
    except Exception as exc:  # noqa: BLE001 - fall back, never crash the run
        raise LLMUnavailableError(f"LLM production planning failed: {exc}") from exc
    result.notes = (result.notes + f" [{_llm_desc()} {time.time() - t0:.1f}s]").strip()
    return result


def llm_logistics_plan(data: SupplyData, prod: ProductionPlan) -> LogisticsPlan:
    """Ask the LLM to produce the TO set, as structured output."""
    produced: dict[tuple[str, str], int] = {}
    for po in prod.purchase_orders:
        wh = FACTORY_WAREHOUSE[po.factory_id]
        produced[(po.sku_id, wh)] = produced.get((po.sku_id, wh), 0) + po.quantity
    stock_lines = ["Available stock per (SKU, warehouse) = on-hand + produced there:"]
    for (sku, wh), qty in sorted(produced.items()):
        on_hand = int(
            data.inventory.loc[
                (data.inventory.sku_id == sku) & (data.inventory.warehouse_id == wh),
                "on_hand_units",
            ].sum()
        )
        stock_lines.append(f"  {sku} @ {wh}: {on_hand + qty} ({on_hand} on-hand + {qty} produced)")
    demand_lines = ["Demand per (SKU, channel):"]
    for (sku, ch), qty in sorted(data.demand_by_sku_channel().items()):
        lane = data.lane
        costs = ", ".join(
            f"{w} ${data.lane(w, ch)['cost_per_unit_usd']:.2f}/{data.lane(w, ch)['transit_days']}d"
            for w in data.warehouses["warehouse_id"]
        )
        demand_lines.append(f"  {sku} -> {ch}: {qty} units | lanes: {costs}")

    llm = _llm()
    prompt = (
        "You are the Logistics agent. Decide how to move stock to channels.\n"
        "Rules:\n"
        "- Serve each (SKU, channel) demand from warehouses, cheapest lane first.\n"
        "- Never ship more of a SKU from a warehouse than is available there.\n"
        "- Never ship more than the channel demand for that SKU.\n"
        "- Lane cost and transit days must match the data below.\n\n"
        + "\n".join(stock_lines)
        + "\n"
        + "\n".join(demand_lines)
    )
    t0 = time.time()
    try:
        result = llm.with_structured_output(LogisticsPlan).invoke(prompt)
    except Exception as exc:  # noqa: BLE001 - fall back, never crash the run
        raise LLMUnavailableError(f"LLM logistics planning failed: {exc}") from exc
    result.notes = (result.notes + f" [{_llm_desc()} {time.time() - t0:.1f}s]").strip()
    return result
