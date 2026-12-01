"""Simulator: scores a plan against the world.

Given a Plan and a SupplyData snapshot it computes cost, fill rate and lateness,
and validates the hard constraints (factory capacity, stock availability).
The approval gate in the graph and every eval scenario use this one function,
so a plan can never be "good" in eval and "bad" in production, or vice versa.
"""
from __future__ import annotations

from src.schemas import Plan, PlanScore
from src.tools import FACTORY_WAREHOUSE, SERVICE_WINDOW_DAYS, SupplyData

WAREHOUSE_FACTORY = {w: f for f, w in FACTORY_WAREHOUSE.items()}


def score_plan(plan: Plan, data: SupplyData) -> PlanScore:
    violations: list[str] = []

    # -- production: capacity + cost --------------------------------------
    produced: dict[tuple[str, str], int] = {}  # (sku, warehouse) -> units made
    factory_load: dict[str, int] = {}
    production_cost = 0.0
    for po in plan.purchase_orders:
        try:
            unit_cost = data.factory_unit_cost(po.sku_id, po.factory_id)
        except (KeyError, IndexError):
            violations.append(f"{po.po_id}: unknown SKU {po.sku_id} or factory {po.factory_id}")
            continue
        if abs(unit_cost - po.unit_cost_usd) > 0.01:
            violations.append(
                f"{po.po_id}: unit cost ${po.unit_cost_usd} != data cost ${unit_cost}"
            )
        production_cost += po.quantity * unit_cost
        factory_load[po.factory_id] = factory_load.get(po.factory_id, 0) + po.quantity
        wh = FACTORY_WAREHOUSE[po.factory_id]
        produced[(po.sku_id, wh)] = produced.get((po.sku_id, wh), 0) + po.quantity

    for fid, load in factory_load.items():
        cap = data.factory_capacity(fid)
        if load > cap:
            violations.append(
                f"factory {fid} overloaded: {load} units planned vs {cap} capacity"
            )

    # -- logistics: fulfilment, freight, lateness --------------------------
    demand = data.demand_by_sku_channel()
    total_demand = sum(demand.values())
    fulfilled: dict[tuple[str, str], int] = {}
    freight_cost = 0.0
    late_units = 0

    # available stock per (sku, warehouse): on-hand first, then produced
    on_hand = {
        (row.sku_id, row.warehouse_id): int(row.on_hand_units)
        for row in data.inventory.itertuples()
    }
    produced_left = dict(produced)

    for to in plan.transfer_orders:
        key = (to.sku_id, to.channel)
        try:
            lane = data.lane(to.warehouse_id, to.channel)
        except (KeyError, IndexError):
            violations.append(f"{to.to_id}: unknown lane {to.warehouse_id} -> {to.channel}")
            continue
        freight_cost += to.quantity * float(lane["cost_per_unit_usd"])

        stock_key = (to.sku_id, to.warehouse_id)
        available = on_hand.get(stock_key, 0) + produced_left.get(stock_key, 0)
        if to.quantity > available:
            violations.append(
                f"{to.to_id}: ships {to.quantity} x {to.sku_id} from {to.warehouse_id} "
                f"but only {available} available"
            )
        # Draw on-hand first (ships immediately), then produced stock.
        from_hand = min(to.quantity, on_hand.get(stock_key, 0))
        from_produced = to.quantity - from_hand
        on_hand[stock_key] = on_hand.get(stock_key, 0) - from_hand
        produced_left[stock_key] = produced_left.get(stock_key, 0) - from_produced

        # A unit is late if time-to-delivery exceeds the service window:
        # on-hand stock waits only for transit; produced stock waits for the
        # factory lead time AND transit.
        transit = int(lane["transit_days"])
        if transit > SERVICE_WINDOW_DAYS:
            late_units += from_hand
        if from_produced > 0:
            fid = WAREHOUSE_FACTORY.get(to.warehouse_id)
            lead = int(data.factory(fid)["lead_time_days"]) if fid else 0
            if lead + transit > SERVICE_WINDOW_DAYS:
                late_units += from_produced

        fulfilled[key] = fulfilled.get(key, 0) + to.quantity

    fulfilled_units = sum(min(demand[k], fulfilled.get(k, 0)) for k in demand)
    # TOs that ship more than demand for a (sku, channel) are waste, not fulfilment.
    for k, qty in fulfilled.items():
        if qty > demand.get(k, 0):
            violations.append(f"over-shipment: {qty} x {k[0]} to {k[1]} vs {demand.get(k, 0)} demand")

    fill_rate = fulfilled_units / total_demand if total_demand else 1.0

    return PlanScore(
        total_cost_usd=round(production_cost + freight_cost, 2),
        production_cost_usd=round(production_cost, 2),
        freight_cost_usd=round(freight_cost, 2),
        total_demand_units=total_demand,
        fulfilled_units=fulfilled_units,
        fill_rate=round(fill_rate, 4),
        late_units=late_units,
        valid=len(violations) == 0,
        violations=violations,
    )
