"""Tools: the functions agents call to see the world.

Everything reads from the synthetic CSVs in data/. Tools are pure functions over
a `SupplyData` snapshot, so eval scenarios can override demand / capacity /
inventory in memory without touching the files on disk.

Factory -> warehouse mapping (where produced stock lands):
    F-OH -> W-IL,  F-TX -> W-TX,  F-CA -> W-CA   (W-NJ holds on-hand stock only)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import pandas as pd

FACTORY_WAREHOUSE = {"F-OH": "W-IL", "F-TX": "W-TX", "F-CA": "W-CA"}

# Service window: produced stock is "late" if factory lead time + lane transit
# exceeds this. On-hand stock ships immediately, so it is never late.
SERVICE_WINDOW_DAYS = 7


@dataclass
class SupplyData:
    """One snapshot of the supply chain (base data or a scenario override)."""

    skus: pd.DataFrame
    factories: pd.DataFrame
    warehouses: pd.DataFrame
    lanes: pd.DataFrame
    inventory: pd.DataFrame  # warehouse_id, sku_id, on_hand_units
    demand: pd.DataFrame  # sku_id, channel, week, units

    def copy(self) -> "SupplyData":
        return SupplyData(
            skus=self.skus.copy(deep=True),
            factories=self.factories.copy(deep=True),
            warehouses=self.warehouses.copy(deep=True),
            lanes=self.lanes.copy(deep=True),
            inventory=self.inventory.copy(deep=True),
            demand=self.demand.copy(deep=True),
        )

    # -- lookups ---------------------------------------------------------
    def sku_cost(self, sku_id: str) -> float:
        return float(self.skus.loc[self.skus.sku_id == sku_id, "unit_cost_usd"].iloc[0])

    def sku_category(self, sku_id: str) -> str:
        return str(self.skus.loc[self.skus.sku_id == sku_id, "category"].iloc[0])

    def factory(self, factory_id: str) -> dict:
        row = self.factories.loc[self.factories.factory_id == factory_id].iloc[0]
        return row.to_dict()

    def factory_unit_cost(self, sku_id: str, factory_id: str) -> float:
        f = self.factory(factory_id)
        return round(self.sku_cost(sku_id) * float(f["cost_multiplier"]), 4)

    def factory_capacity(self, factory_id: str, weeks: int = 4) -> int:
        return int(self.factory(factory_id)["capacity_units_per_week"]) * weeks

    def lane(self, warehouse_id: str, channel: str) -> dict:
        row = self.lanes.loc[
            (self.lanes.warehouse_id == warehouse_id) & (self.lanes.channel == channel)
        ].iloc[0]
        return row.to_dict()

    def on_hand(self, sku_id: str, warehouse_id: str | None = None) -> int:
        df = self.inventory.loc[self.inventory.sku_id == sku_id]
        if warehouse_id:
            df = df.loc[df.warehouse_id == warehouse_id]
        return int(df["on_hand_units"].sum())

    def total_demand(self, sku_id: str | None = None, channel: str | None = None) -> int:
        df = self.demand
        if sku_id:
            df = df.loc[df.sku_id == sku_id]
        if channel:
            df = df.loc[df.channel == channel]
        return int(df["units"].sum())

    def demand_by_sku_channel(self) -> dict[tuple[str, str], int]:
        """{(sku_id, channel): total units over the horizon}."""
        g = self.demand.groupby(["sku_id", "channel"])["units"].sum()
        return {(s, c): int(v) for (s, c), v in g.items()}

    def net_need_by_sku(self) -> dict[str, int]:
        """Units to produce per SKU: total demand minus total on-hand inventory."""
        need = {}
        for sku_id in self.skus["sku_id"]:
            need[sku_id] = max(0, self.total_demand(sku_id) - self.on_hand(sku_id))
        return need


def load_data(data_dir: str = "data") -> SupplyData:
    """Load the base snapshot from CSVs."""
    return SupplyData(
        skus=pd.read_csv(f"{data_dir}/skus.csv"),
        factories=pd.read_csv(f"{data_dir}/factories.csv"),
        warehouses=pd.read_csv(f"{data_dir}/warehouses.csv"),
        lanes=pd.read_csv(f"{data_dir}/lanes.csv"),
        inventory=pd.read_csv(f"{data_dir}/inventory.csv"),
        demand=pd.read_csv(f"{data_dir}/demand.csv"),
    )


# -- the four tools the agents call ---------------------------------------
def forecast_demand(data: SupplyData, sku_id: str, weeks: int = 4) -> int:
    """Total forecast demand for a SKU over the horizon (weeks are all in the file)."""
    return data.total_demand(sku_id)


def check_inventory(data: SupplyData, sku_id: str, warehouse_id: str | None = None) -> int:
    """On-hand units of a SKU, optionally at one warehouse."""
    return data.on_hand(sku_id, warehouse_id)


def check_capacity(data: SupplyData, factory_id: str, weeks: int = 4) -> int:
    """Total producible units at a factory over the horizon."""
    return data.factory_capacity(factory_id, weeks)


def lane_cost(data: SupplyData, warehouse_id: str, channel: str) -> tuple[float, int]:
    """(cost per unit, transit days) for a warehouse -> channel lane."""
    lane = data.lane(warehouse_id, channel)
    return float(lane["cost_per_unit_usd"]), int(lane["transit_days"])


def apply_scenario(data: SupplyData, scenario: dict) -> SupplyData:
    """Return a modified snapshot for one eval scenario.

    Supported overrides (all optional):
      demand_multiplier: {sku_id | category | channel | "ALL": factor}
      factory_outage: [factory_id, ...]            (capacity -> 0)
      lane_delay_days: {lane_id | "ALL_<warehouse>": extra_days}
      zero_inventory: {warehouse_id | "ALL": [sku_id, ...] | "ALL_SKUS"}
    """
    d = data.copy()
    ov = scenario.get("overrides", {})

    for key, factor in ov.get("demand_multiplier", {}).items():
        mask = pd.Series(True, index=d.demand.index)
        if key == "ALL":
            pass
        elif key in ("Retail", "E-commerce", "Wholesale"):
            mask &= d.demand["channel"] == key
        elif key in ("snacks", "beverages", "personal care"):
            skus = set(d.skus.loc[d.skus.category == key, "sku_id"])
            mask &= d.demand["sku_id"].isin(skus)
        else:  # a single SKU
            mask &= d.demand["sku_id"] == key
        d.demand.loc[mask, "units"] = (d.demand.loc[mask, "units"] * factor).round().astype(int)

    for fid in ov.get("factory_outage", []):
        d.factories.loc[d.factories.factory_id == fid, "capacity_units_per_week"] = 0

    for lane_key, extra in ov.get("lane_delay_days", {}).items():
        if lane_key.startswith("ALL_"):
            wh = lane_key[4:]
            mask = d.lanes["warehouse_id"] == wh
        else:
            mask = d.lanes["lane_id"] == lane_key
        d.lanes.loc[mask, "transit_days"] += int(extra)

    for wh, skus in ov.get("zero_inventory", {}).items():
        mask = pd.Series(True, index=d.inventory.index)
        if wh != "ALL":
            mask &= d.inventory["warehouse_id"] == wh
        if skus != "ALL_SKUS":
            mask &= d.inventory["sku_id"].isin(skus)
        d.inventory.loc[mask, "on_hand_units"] = 0

    return d
