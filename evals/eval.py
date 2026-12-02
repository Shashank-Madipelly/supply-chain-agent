"""Eval runner: every scenario, agent vs naive baseline, one table.

The agent plan goes through the real LangGraph (baseline or --llm); the naive
plan is the unoptimised heuristic from src/agents.py. Both are scored by the
same simulator, so the comparison is apples-to-apples.

Regression gate: exit code 1 if any agent plan is invalid or its fill rate
falls below 0.90. Run this before shipping any change to the agents.

Run:  python -m evals.eval [--llm] [--scenario NAME]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents import LLMUnavailableError, naive_plan  # noqa: E402
from src.graph import run  # noqa: E402
from src.simulator import score_plan  # noqa: E402
from src.tools import apply_scenario, load_data  # noqa: E402

FILL_RATE_FLOOR = 0.90


def load_scenarios(path: str = "evals/scenarios.json") -> list[dict]:
    with open(path) as f:
        return json.load(f)


def evaluate_one(scenario: dict, mode: str, data_dir: str = "data") -> dict:
    base = load_data(data_dir)
    data = apply_scenario(base, scenario)

    t0 = time.time()
    state = run(mode=mode, scenario=scenario, data_dir=data_dir)
    agent_latency = time.time() - t0
    agent_score = state["score"]

    # What the LLM itself produced, before the repair path (if any): the
    # "approval gate:" note in the plan notes is the verdict on the first
    # plan. The repair node writes "repair: gate failed ..." into the state
    # notes, which emit_node joins into plan.notes — that is the marker that
    # the emitted plan is the baseline rebuild. (The Plan.notes="REPAIRED..."
    # set in repair_node is overwritten by emit_node, so do not match on it.)
    notes = state["plan"].notes or ""
    repaired = "repair: gate failed" in notes
    llm_fallback = "baseline fallback" in notes
    gate_m = re.search(
        r"approval gate: valid=(\w+), fill rate ([\d.]+)%, total cost \$([\d,]+\.\d+)",
        notes,
    )
    llm_plan = None
    if gate_m:
        llm_plan = {
            "valid": gate_m.group(1) == "True",
            "fill": float(gate_m.group(2)) / 100,
            "cost": float(gate_m.group(3).replace(",", "")),
        }

    t0 = time.time()
    naive = naive_plan(data)
    naive_latency = time.time() - t0
    naive_score = score_plan(naive, data)

    saving = (
        round((naive_score.total_cost_usd - agent_score.total_cost_usd) / naive_score.total_cost_usd, 4)
        if naive_score.total_cost_usd
        else 0.0
    )
    return {
        "scenario": scenario["name"],
        "agent_cost": agent_score.total_cost_usd,
        "naive_cost": naive_score.total_cost_usd,
        "saving_pct": saving,
        "agent_fill": agent_score.fill_rate,
        "naive_fill": naive_score.fill_rate,
        "agent_late": agent_score.late_units,
        "naive_late": naive_score.late_units,
        "agent_valid": agent_score.valid,
        "naive_valid": naive_score.valid,
        "agent_latency_s": round(agent_latency, 2),
        "naive_latency_s": round(naive_latency, 2),
        "violations": agent_score.violations,
        "repaired": repaired,
        "llm_fallback": llm_fallback,
        "llm_plan": llm_plan,
    }


def format_table(results: list[dict]) -> str:
    header = (
        "| scenario | agent cost | naive cost | saving | agent fill | naive fill | "
        "agent late | naive late | valid | agent s |\n"
        "|---|---|---|---|---|---|---|---|---|"
    )
    rows = [header]
    for r in results:
        rows.append(
            f"| {r['scenario']} | ${r['agent_cost']:,.2f} | ${r['naive_cost']:,.2f} | "
            f"{r['saving_pct']:.1%} | {r['agent_fill']:.1%} | {r['naive_fill']:.1%} | "
            f"{r['agent_late']:,} | {r['naive_late']:,} | {r['agent_valid']} | {r['agent_latency_s']} |"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the supply-chain eval suite")
    parser.add_argument("--llm", action="store_true", help="evaluate the LLM agents (needs ANTHROPIC_API_KEY or OPENAI_API_KEY)")
    parser.add_argument("--scenario", default=None, help="run one scenario by name")
    parser.add_argument("--data", default="data", help="data directory")
    args = parser.parse_args(argv)

    mode = "llm" if args.llm else "baseline"
    if mode == "llm" and not (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
    ):
        print(
            "error: LLM mode needs ANTHROPIC_API_KEY or OPENAI_API_KEY in the environment. "
            "Run without --llm (baseline mode) or export a key first.",
            file=sys.stderr,
        )
        return 1

    scenarios = load_scenarios()
    if args.scenario:
        scenarios = [s for s in scenarios if s["name"] == args.scenario]
        if not scenarios:
            print(f"unknown scenario: {args.scenario}", file=sys.stderr)
            return 2

    results = []
    try:
        for sc in scenarios:
            results.append(evaluate_one(sc, mode, args.data))
    except LLMUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"# Eval results — mode: {mode} ({len(results)} scenarios)\n")
    print(format_table(results))
    print()

    failures = [
        r for r in results if not r["agent_valid"] or r["agent_fill"] < FILL_RATE_FLOOR
    ]
    avg_saving = sum(r["saving_pct"] for r in results) / len(results)
    avg_fill = sum(r["agent_fill"] for r in results) / len(results)
    print(f"Mean cost saving vs naive: {avg_saving:.1%}")
    print(f"Mean agent fill rate: {avg_fill:.1%}")
    print(f"Agent plans valid: {sum(r['agent_valid'] for r in results)}/{len(results)}")
    repaired = [r for r in results if r.get("repaired")]
    fallbacks = [r for r in results if r.get("llm_fallback")]
    if repaired:
        print(f"\nScenarios where the gate failed and the repair path rebuilt the plan: {len(repaired)}")
        for r in repaired:
            lp = r.get("llm_plan") or {}
            print(
                f"  - {r['scenario']}: LLM plan itself cost "
                f"${lp.get('cost', 0):,.2f}, fill {lp.get('fill', 0):.1%}, "
                f"valid={lp.get('valid')} (emitted plan is the baseline repair)"
            )
    if fallbacks:
        print(f"\nScenarios with an LLM stage falling back to baseline: {len(fallbacks)}")
        for r in fallbacks:
            print(f"  - {r['scenario']}")
    if failures:
        print("\nREGRESSION GATE FAILED:")
        for r in failures:
            print(f"  - {r['scenario']}: valid={r['agent_valid']}, fill={r['agent_fill']:.1%}, {r['violations']}")
        return 1
    print("\nRegression gate: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
