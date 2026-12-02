# supply-chain-agent — Mini-Agnes

A small LangGraph multi-agent system that plans a consumer-goods supply chain
the way Spherecast's Agnes does: **what to produce, where to make it, and how
to move it** — then emits executable purchase orders (POs) and transfer orders
(TOs). Built as public proof of agentic-AI, evaluation, and observability
skills on synthetic data.

## Problem

Demand, inventory, factories, and lanes change every week. A planner must turn
`demand + on-hand stock` into a production plan and a logistics plan that
respect factory capacity, minimise cost, and deliver inside a 7-day service
window — and prove the plan is valid before anything is executed.

## Architecture

```
demand + inventory + capacities
        │
   ┌────┴─────┐
   │ Planner  │  net need per SKU = total demand − on-hand stock
   └────┬─────┘
   ┌────┴──────┐
   │ Placement │  assign production to factories, cheapest first;
   │           │  scarce cheap capacity goes to the highest-cost SKUs
   └────┬──────┘
   ┌────┴───────┐
   │ Logistics  │  serve each channel from the cheapest on-time lane first
   └────┬───────┘
   ┌────┴──────────┐
   │ Approval Gate │  simulator scores the plan: valid? fill rate ≥ 95%?
   └────┬──────────┘
        ├── pass ──▶ emit POs + TOs
        └── fail ──▶ repair (deterministic baseline rebuild) ──▶ emit
```

Two brains, one interface — both emit the same Pydantic schemas (`src/schemas.py`):

- **Baseline (default):** deterministic heuristics. Runs with no API key.
- **LLM (`--llm`):** structured output per stage, provider chosen by
  `SUPPLY_CHAIN_PROVIDER=anthropic|openai` (default: Anthropic when
  `ANTHROPIC_API_KEY` is set, else OpenAI). Default models are
  `claude-sonnet-4-6` and `gpt-4o-mini`; `SUPPLY_CHAIN_MODEL` changes it.
  Any failure falls back to the baseline for that stage and records it in
  the plan notes.

Tools the agents call (`src/tools.py`): demand forecast, inventory lookup,
factory capacity check, lane cost / transit lookup. All tools are pure
functions over a data snapshot, so eval scenarios can override the world
in memory.

Observability: set `LANGSMITH_API_KEY` + `LANGCHAIN_TRACING_V2=true` and
every graph step is traced in LangSmith. Per-step latency is also logged in
the plan notes on every run.

## Data

Synthetic, deterministic, in `data/`:

| file | contents |
|---|---|
| `skus.csv` | 10 SKUs (snacks, beverages, personal care), unit costs $1.80–$8.50 |
| `factories.csv` | 3 factories (OH 9,000/wk ×1.00, TX 7,000/wk ×1.08, CA 6,000/wk ×1.15) |
| `warehouses.csv` | 4 warehouses (NJ, IL, TX, CA) |
| `lanes.csv` | 12 warehouse → channel lanes, $0.30–$0.62/unit, 2–3 days transit |
| `inventory.csv` | on-hand stock per SKU per warehouse (12,843 units) |
| `demand.csv` | 4 weeks × 10 SKUs × 3 channels (51,462 units) |

Produced stock lands at the factory's warehouse (F-OH → W-IL, F-TX → W-TX,
F-CA → W-CA). A unit is late if factory lead time + lane transit exceeds the
7-day service window (on-hand stock waits only for transit).

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Baseline mode — no API key needed
python -m src.graph

# One scenario (see evals/scenarios.json)
python -m src.graph --scenario factory_outage_oh

# LLM mode — Claude (default when its key is set) or OpenAI
export ANTHROPIC_API_KEY=sk-ant-...
python -m src.graph --llm

# LLM mode — OpenAI instead
export SUPPLY_CHAIN_PROVIDER=openai OPENAI_API_KEY=sk-...
python -m src.graph --llm

# Plan as JSON (for piping into other tools)
python -m src.graph --json
```

## Sample decision trace

Base case, baseline mode — full trace in [`demo/sample_run.md`](demo/sample_run.md):

```text
Mode: baseline  |  Scenario: base_case
PURCHASE ORDERS (11)
  PO-001  SKU-03 x7,097 @ F-OH $1.80/unit (lead 4d) = $12,774.60
  ...
  PO-011  SKU-10 x1,932 @ F-TX $9.18/unit (lead 3d) = $17,735.76
TRANSFER ORDERS (60)
  TO-001  SKU-01 x1,867 W-IL -> E-commerce $0.55/unit (2d) = $1,026.85
  ...

SCORE
  total cost      $149,274.35 (production $126,945.64 + freight $22,328.71)
  demand          51,462 units, fulfilled 51,462
  fill rate       100.0%
  late units      0
  valid           True
```

## Eval results

`python -m evals.eval` runs 12 scenarios (demand spikes, factory outages,
lane delays, stockouts, holiday surge, combined stress) and compares the
agent against a naive baseline that produces at the most expensive factory
and ships via the most expensive lane. Same simulator scores both.

The table below is **baseline mode** (deterministic heuristics, no LLM).

| scenario | agent cost | naive cost | saving | agent fill | naive fill | agent late | naive late | valid |
|---|---|---|---|---|---|---|---|---|
| base_case | $149,274.35 | $165,689.14 | 9.9% | 100.0% | 100.0% | 0 | 15,622 | True |
| demand_spike_snacks | $194,646.26 | $212,003.46 | 8.2% | 100.0% | 100.0% | 0 | 15,599 | True |
| demand_spike_beverages | $182,704.67 | $198,980.70 | 8.2% | 100.0% | 100.0% | 0 | 15,621 | True |
| factory_outage_oh | $161,955.26 | $165,689.14 | 2.2% | 100.0% | 100.0% | 10,152 | 15,622 | True |
| factory_outage_tx | $149,761.48 | $160,478.18 | 6.7% | 100.0% | 100.0% | 2,619 | 15,622 | True |
| lane_delay_nj_retail | $149,274.35 | $165,689.14 | 9.9% | 100.0% | 100.0% | 0 | 16,251 | True |
| lane_delay_ca | $149,274.35 | $165,689.14 | 9.9% | 100.0% | 100.0% | 1,924 | 24,000 | True |
| stockout_nj | $164,537.62 | $181,322.89 | 9.3% | 100.0% | 100.0% | 0 | 15,963 | True |
| stockout_protein | $154,806.48 | $171,569.02 | 9.8% | 100.0% | 100.0% | 0 | 15,622 | True |
| holiday_surge | $229,663.60 | $243,743.47 | 5.8% | 100.0% | 100.0% | 0 | 16,111 | True |
| wholesale_surge | $188,008.64 | $204,968.85 | 8.3% | 100.0% | 100.0% | 0 | 17,002 | True |
| combined_stress | $209,438.78 | $212,283.05 | 1.3% | 100.0% | 100.0% | 1,924 | 0 | True |

Mean cost saving vs naive: **7.5%**. Mean agent fill rate: **100.0%**.
Agent plans valid: **12/12**. Regression gate: **PASS**
(exit code 1 if any agent plan is invalid or fill rate < 90%).

Honest notes on the numbers:

- The agent wins on cost in all 12 scenarios, but the margin shrinks when a
  factory is down — with F-OH out, both planners are forced onto the
  expensive factories, so there is less left to optimise (2.2% saving).
- Late units are **not zero** under stress, and that is by design: when F-OH
  is down, volume must come from F-CA (5-day lead), whose Retail/Wholesale
  lanes exceed the 7-day window — no on-time alternative exists for that
  volume. Where a choice exists the agent avoids lateness (base case: agent
  0 late vs naive 15,622).
- The lane-choice heuristic is conservative: it judges a lane by the
  worst-case lead time of stock at that warehouse, so it sometimes avoids a
  lane whose on-hand stock would actually arrive on time.
- `combined_stress` is the one scenario where the naive plan has 0 late
  units: it ships the delayed W-CA stock to E-commerce (7 days, just inside
  the window) by accident of its most-expensive-first ordering, while the
  agent's cost-first ordering leaves that stock for Retail/Wholesale (8
  days). Cost still favours the agent (+1.3%).

## LLM-mode eval (Claude)

`python -m evals.eval --llm` runs the same 12 scenarios through the real
LangGraph with Claude (`claude-sonnet-4-6`, temperature 0, `max_tokens`
8192, `anthropic-version` pinned to `2023-06-01`). Run Dec 2, 2026.

**The honest headline: the LLM's own plans failed the approval gate in
every scenario where they ran, and the repair path emitted the baseline
plan instead.** The emitted 12-scenario table is therefore identical to
the baseline table above — the regression gate PASS belongs to the emitted
(repaired) plans, not to the LLM. Do not quote the 7.5% mean saving as an
LLM result.

The LLM plans the gate actually scored (final run):

| scenario | LLM plan cost | LLM fill | LLM valid |
|---|---|---|---|
| base_case | $151,480.80 | 100.0% | False |
| demand_spike_snacks | $197,468.71 | 98.9% | False |
| demand_spike_beverages | $182,009.97 | 88.3% | False |
| factory_outage_oh | $158,473.74 | 84.1% | False |

The failures are two kinds: under-fill (the beverages and factory-outage
plans simply do not cover demand) and invalid-at-full-fill (the base-case
and snacks plans cover demand but violate a constraint — e.g. a factory
capacity or a stock limit — so the simulator marks them invalid). Earlier
single runs showed the same pattern with different numbers
($146,553.88 at 86.6% fill; $148,594.48 at 100% fill, invalid), so the
LLM is also non-deterministic run to run despite temperature 0.

The remaining 8 scenarios in the final run produced no LLM plan at all:
the API key hit its monthly usage limit part-way through the eval
(Anthropic: "You have reached your specified API usage limits. You will
regain access on 2027-01-01 at 00:00 UTC"), so both LLM stages fell back
instantly and the baseline ran instead (~1.4 s per scenario). No further
LLM runs are possible on this key until that date unless the limit is
raised in the Anthropic console.

What this proves, and what it does not:

- It proves the **gate + repair design works**: a plausible-looking but
  invalid LLM plan never ships — it is caught, rebuilt deterministically,
  and the failure is recorded in the plan notes. That is the point of the
  approval gate.
- It does **not** prove the LLM can plan this supply chain unaided. The
  next step is a self-verification pass: have each agent check its own
  totals (produced = net need; shipped = demand; no capacity or stock
  exceeded) before emitting, or add a validator node that retries an
  invalid plan instead of going straight to repair.

## What it proves

- Multi-agent orchestration with LangGraph: Planner → Placement → Logistics
  → Approval Gate, with a repair path — not a single prompt.
- Structured outputs throughout: every decision is a validated Pydantic
  model; POs/TOs are executable artefacts, not prose.
- Evaluation as a first-class citizen: 12 scenarios, one simulator scoring
  agent and naive identically, a regression gate that fails the run.
- Observability: LangSmith tracing + per-step latency logging.
- Graceful degradation: the system runs fully without an API key, and LLM
  failures fall back to the deterministic baseline with a note — it never
  silently produces an invalid plan.

## What's next

- LLM self-verification before the gate: have each agent check its own
  totals (produced = net need; shipped = demand; no capacity or stock
  exceeded) and retry once on failure, instead of going straight to the
  baseline repair — the Dec 2 LLM eval showed the LLM's own plans failing
  the gate in every scenario where they ran.
- Lateness-aware lane scoring that distinguishes on-hand from produced stock
  instead of using worst-case lead time.
- Swap the LLM for a self-hosted model (the `_llm()` factory is the only
  place that knows about a provider; it already supports Anthropic and
  OpenAI behind `SUPPLY_CHAIN_PROVIDER`).
- Real ERP data in place of the synthetic CSVs (same schemas, same tools).
- A human-approval step before POs/TOs are emitted (currently the gate
  approves automatically when the plan is valid and fill rate ≥ 95%).
