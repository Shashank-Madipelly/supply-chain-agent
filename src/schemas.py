"""Pydantic schemas: every agent decision is a structured object, never free text.

A ProductionPlan / LogisticsPlan is what the graph emits; POs and TOs are the
executable artefacts (the "real-world outcomes" in the Spherecast JD).
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class ProductionOrder(BaseModel):
    """A purchase order: make `quantity` units of a SKU at one factory."""

    po_id: str = Field(description="Unique PO id, e.g. PO-001")
    sku_id: str
    factory_id: str
    quantity: int = Field(ge=0)
    unit_cost_usd: float = Field(ge=0)
    lead_time_days: int = Field(ge=0)

    @property
    def cost_usd(self) -> float:
        return round(self.quantity * self.unit_cost_usd, 2)


class TransferOrder(BaseModel):
    """A transfer order: move `quantity` units of a SKU from a warehouse to a channel."""

    to_id: str = Field(description="Unique TO id, e.g. TO-001")
    sku_id: str
    warehouse_id: str
    channel: str
    quantity: int = Field(ge=0)
    lane_cost_per_unit_usd: float = Field(ge=0)
    transit_days: int = Field(ge=0)

    @property
    def cost_usd(self) -> float:
        return round(self.quantity * self.lane_cost_per_unit_usd, 2)


class ProductionPlan(BaseModel):
    """Output of the Planner + Placement agents."""

    purchase_orders: list[ProductionOrder] = Field(default_factory=list)
    notes: str = ""


class LogisticsPlan(BaseModel):
    """Output of the Logistics agent."""

    transfer_orders: list[TransferOrder] = Field(default_factory=list)
    notes: str = ""


class Plan(BaseModel):
    """The full executable plan: production + logistics + agent reasoning trace."""

    purchase_orders: list[ProductionOrder] = Field(default_factory=list)
    transfer_orders: list[TransferOrder] = Field(default_factory=list)
    decisions: list[str] = Field(
        default_factory=list,
        description="Human-readable trace of why each decision was made.",
    )
    notes: str = ""


class PlanScore(BaseModel):
    """Simulator verdict on a plan."""

    total_cost_usd: float
    production_cost_usd: float
    freight_cost_usd: float
    total_demand_units: int
    fulfilled_units: int
    fill_rate: float = Field(ge=0, le=1)
    late_units: int = Field(ge=0)
    valid: bool
    violations: list[str] = Field(default_factory=list)
