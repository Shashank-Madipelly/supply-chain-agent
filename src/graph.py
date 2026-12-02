"""LangGraph orchestration: Planner -> Placement -> Logistics -> Approval Gate.

Two modes:
  * baseline (default) — deterministic heuristics, no API key, always runs.
  * llm (--llm) — structured output per stage (ChatAnthropic by default when
    ANTHROPIC_API_KEY is set, else ChatOpenAI); any failure falls back to the
    baseline for that stage and records it in the notes.

The approval gate scores the plan with the simulator. A valid plan with
fill rate >= 0.95 is emitted. Anything else goes to `repair`, which rebuilds
the plan with the baseline (valid by construction) and re-scores it; the
repaired plan is emitted with a note, never silently.

LangSmith tracing: set LANGSMITH_API_KEY + LANGCHAIN_TRACING_V2=true and every
graph step is traced automatically (no code change needed).

Run:  python -m src.graph [--llm] [--scenario NAME] [--data DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import TypedDict

from langgraph.graph import END, StateGraph

from src.agents import (
    LLMUnavailableError,
    baseline_logistics_plan,
    baseline_net_need,
    baseline_placement,
    baseline_production_plan,
    llm_logistics_plan,
    llm_production_plan,
)
from src.schemas import Plan, PlanScore
from src.simulator import score_plan
from src.tools import SupplyData, apply_scenario, load_data

FILL_RATE_GATE = 0.95


class AgentState(TypedDict, total=False):
    data_dir: str
    scenario: dict | None
    mode: str  # "baseline" | "llm"
    net_need: dict[str, int]
    plan: Plan
    score: PlanScore
    notes: list[str]
    timings: dict[str, float]


def build_graph(data: SupplyData):
    """Build the graph with nodes closed over one data snapshot."""

    def timed(state: AgentState, step: str, fn):
        t0 = time.time()
        out = fn()
        state.setdefault("timings", {})[step] = round(time.time() - t0, 2)
        return out

    def planner_node(state: AgentState) -> AgentState:
        need = timed(state, "planner", lambda: baseline_net_need(data))
        state["net_need"] = need
        state.setdefault("notes", []).append(
            f"planner: net need {sum(need.values()):,} units across {len(need)} SKUs "
            f"(demand {data.total_demand():,} - on-hand "
            f"{sum(data.on_hand(s) for s in need):,})."
        )
        return state

    def placement_node(state: AgentState) -> AgentState:
        if state["mode"] == "llm":
            try:
                prod = timed(state, "placement_llm", lambda: llm_production_plan(data))
                state.setdefault("notes", []).append("placement: LLM produced the PO set.")
            except LLMUnavailableError as exc:
                state.setdefault("notes", []).append(
                    f"placement: LLM unavailable ({exc}) — baseline fallback."
                )
                prod = timed(state, "placement_baseline", lambda: baseline_production_plan(data))
        else:
            prod = timed(state, "placement", lambda: baseline_placement(data, state["net_need"]))
        state["plan"] = Plan(purchase_orders=prod.purchase_orders, decisions=[prod.notes])
        return state

    def logistics_node(state: AgentState) -> AgentState:
        prod_plan = state["plan"]
        if state["mode"] == "llm":
            try:
                log = timed(state, "logistics_llm", lambda: llm_logistics_plan(data, prod_plan))
                state.setdefault("notes", []).append("logistics: LLM produced the TO set.")
            except LLMUnavailableError as exc:
                state.setdefault("notes", []).append(
                    f"logistics: LLM unavailable ({exc}) — baseline fallback."
                )
                log = timed(state, "logistics_baseline", lambda: baseline_logistics_plan(data, prod_plan))
        else:
            log = timed(state, "logistics", lambda: baseline_logistics_plan(data, prod_plan))
        state["plan"] = Plan(
            purchase_orders=prod_plan.purchase_orders,
            transfer_orders=log.transfer_orders,
            decisions=prod_plan.decisions + [log.notes],
        )
        return state

    def approval_gate_node(state: AgentState) -> AgentState:
        score = timed(state, "approval_gate", lambda: score_plan(state["plan"], data))
        state["score"] = score
        state.setdefault("notes", []).append(
            f"approval gate: valid={score.valid}, fill rate {score.fill_rate:.1%}, "
            f"total cost ${score.total_cost_usd:,.2f}, late units {score.late_units}."
        )
        return state

    def repair_node(state: AgentState) -> AgentState:
        state.setdefault("notes", []).append(
            "repair: gate failed — rebuilding with the deterministic baseline."
        )
        prod = baseline_production_plan(data)
        log = baseline_logistics_plan(data, prod)
        state["plan"] = Plan(
            purchase_orders=prod.purchase_orders,
            transfer_orders=log.transfer_orders,
            decisions=[prod.notes, log.notes],
            notes="REPAIRED by baseline fallback after gate failure.",
        )
        state["score"] = score_plan(state["plan"], data)
        return state

    def emit_node(state: AgentState) -> AgentState:
        plan = state["plan"]
        existing = plan.notes
        plan.notes = "; ".join(state.get("notes", []))
        if existing and existing not in plan.notes:
            # Keep the repair marker: repair_node sets it, and it matters
            # that a reader of the emitted plan can see a repair happened.
            plan.notes = plan.notes + "; " + existing
        state["plan"] = plan
        return state

    def gate_ok(state: AgentState) -> str:
        score = state["score"]
        return "emit" if (score.valid and score.fill_rate >= FILL_RATE_GATE) else "repair"

    graph = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("placement", placement_node)
    graph.add_node("logistics", logistics_node)
    graph.add_node("approval_gate", approval_gate_node)
    graph.add_node("repair", repair_node)
    graph.add_node("emit", emit_node)
    graph.set_entry_point("planner")
    graph.add_edge("planner", "placement")
    graph.add_edge("placement", "logistics")
    graph.add_edge("logistics", "approval_gate")
    graph.add_conditional_edges("approval_gate", gate_ok, {"emit": "emit", "repair": "repair"})
    graph.add_edge("repair", "emit")
    graph.add_edge("emit", END)
    return graph.compile()


def run(mode: str = "baseline", scenario: dict | None = None, data_dir: str = "data") -> AgentState:
    """Run the graph once. `mode` is 'baseline' or 'llm'."""
    data = load_data(data_dir)
    if scenario:
        data = apply_scenario(data, scenario)
    if mode == "llm" and not (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
    ):
        raise LLMUnavailableError(
            "LLM mode needs ANTHROPIC_API_KEY or OPENAI_API_KEY in the environment. "
            "Run without --llm (baseline mode) or export a key first."
        )
    app = build_graph(data)
    state: AgentState = {
        "data_dir": data_dir,
        "scenario": scenario,
        "mode": mode,
        "notes": [],
        "timings": {},
    }
    return app.invoke(state)


def format_trace(state: AgentState) -> str:
    plan, score = state["plan"], state["score"]
    lines = [
        f"Mode: {state['mode']}  |  Scenario: {(state.get('scenario') or {}).get('name', 'base_case')}",
        "",
        "DECISIONS",
    ]
    for d in plan.decisions:
        lines.append(f"  - {d}")
    lines += ["", f"PURCHASE ORDERS ({len(plan.purchase_orders)})"]
    for po in plan.purchase_orders:
        lines.append(
            f"  {po.po_id}  {po.sku_id} x{po.quantity:>5,} @ {po.factory_id} "
            f"${po.unit_cost_usd:.2f}/unit (lead {po.lead_time_days}d) = ${po.cost_usd:,.2f}"
        )
    lines += ["", f"TRANSFER ORDERS ({len(plan.transfer_orders)})"]
    for to in plan.transfer_orders:
        lines.append(
            f"  {to.to_id}  {to.sku_id} x{to.quantity:>5,} {to.warehouse_id} -> {to.channel} "
            f"${to.lane_cost_per_unit_usd:.2f}/unit ({to.transit_days}d) = ${to.cost_usd:,.2f}"
        )
    lines += [
        "",
        "SCORE",
        f"  total cost      ${score.total_cost_usd:,.2f} "
        f"(production ${score.production_cost_usd:,.2f} + freight ${score.freight_cost_usd:,.2f})",
        f"  demand          {score.total_demand_units:,} units, fulfilled {score.fulfilled_units:,}",
        f"  fill rate       {score.fill_rate:.1%}",
        f"  late units      {score.late_units}",
        f"  valid           {score.valid}" + ("" if score.valid else f" — {score.violations}"),
        "",
        "TIMINGS (s): " + ", ".join(f"{k} {v}" for k, v in state.get("timings", {}).items()),
        "NOTES: " + (plan.notes or "—"),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mini-Agnes supply-chain agent")
    parser.add_argument("--llm", action="store_true", help="use the LLM agents (needs ANTHROPIC_API_KEY or OPENAI_API_KEY)")
    parser.add_argument("--scenario", default=None, help="scenario name from evals/scenarios.json")
    parser.add_argument("--data", default="data", help="data directory")
    parser.add_argument("--json", action="store_true", help="print the plan as JSON")
    args = parser.parse_args(argv)

    scenario = None
    if args.scenario:
        with open("evals/scenarios.json") as f:
            scenarios = {s["name"]: s for s in json.load(f)}
        if args.scenario not in scenarios:
            print(f"unknown scenario: {args.scenario} (see evals/scenarios.json)", file=sys.stderr)
            return 2
        scenario = scenarios[args.scenario]

    try:
        state = run(mode="llm" if args.llm else "baseline", scenario=scenario, data_dir=args.data)
    except LLMUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(state["plan"].model_dump_json(indent=2))
    else:
        print(format_trace(state))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
