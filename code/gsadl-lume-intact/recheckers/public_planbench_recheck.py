#!/usr/bin/env python3
"""Pure-stdlib independent verifier (`MATCH []`) for `PUBLIC_PLANBENCH_GSADL_INTACT_3SEED.json`.

Run locally with `/usr/bin/python3 -B -I public_planbench_recheck.py <json_path>`.
ZERO third-party imports (`torch`, `numpy`, `scipy`).
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from typing import Any


def _close(a: float, b: float, tol: float = 2e-4) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def verify(doc: dict[str, Any]) -> tuple[list[str], int]:
    diffs: list[str] = []
    checked = 0

    def _chk(name: str, got: Any, exp: Any, tol: float = 2e-4) -> None:
        nonlocal checked
        checked += 1
        if isinstance(exp, float):
            if not _close(float(got), exp, tol=tol):
                diffs.append(f"{name}: got={got} exp={exp}")
        elif got != exp:
            diffs.append(f"{name}: got={got} exp={exp}")

    _chk("schema_version", doc.get("schema_version"), "PUBLIC_PLANBENCH_GSADL_INTACT_V1")
    sp = doc.get("split", {})
    _chk("n_train_problems", int(sp.get("n_train_problems", 0)), 350)
    _chk("n_test_problems", int(sp.get("n_test_problems", 0)), 150)
    _chk("train_test_problem_overlap", int(sp.get("train_test_problem_overlap", -1)), 0)

    # Check frozen LLM direct text baseline from raw per-instance records
    fb = doc.get("frozen_llm_direct_baseline", {})
    recs = fb.get("records", [])
    _chk("llm_base.n_records", len(recs), 150)
    sol_sum = sum(1 for r in recs if r.get("solved"))
    _chk("llm_base.solved", int(fb.get("solved", -1)), sol_sum)
    _chk("llm_base.solve_rate", float(fb.get("solve_rate", -1)), sol_sum / 150.0, tol=1e-4)

    # Check param budget %
    bb = int(doc.get("backbone_params", 0))
    wm_p = int(doc.get("wm_params", 0))
    in_p = int(doc.get("intact_params", 0))
    _chk("combined_graft_pct", float(doc.get("combined_graft_pct", 0.0)), round(100.0 * (wm_p + in_p) / max(1, bb), 4), tol=2e-4)

    # Check Part B depth sums == solved
    pb = doc.get("part_b_planning", {})
    for key in ("lume_intact_seeds", "nc1_goal_only_seeds", "nc3_open_loop_seeds"):
        for row in pb.get(key, []):
            bd = row.get("by_depth", {})
            n_sum = sum(int(v["n"]) for v in bd.values())
            s_sum = sum(int(v["solved"]) for v in bd.values())
            _chk(f"{key}.s{row.get('seed')}.n_sum", n_sum, int(row.get("n_test", 0)))
            _chk(f"{key}.s{row.get('seed')}.s_sum", s_sum, int(row.get("solved", 0)))
            _chk(f"{key}.s{row.get('seed')}.rate", float(row.get("solve_rate", 0.0)), s_sum / max(1, n_sum), tol=1e-4)
    cem = pb.get("cem_mpc", {})
    if cem:
        bd = cem.get("by_depth", {})
        _chk("cem.n_sum", sum(int(v["n"]) for v in bd.values()), int(cem.get("n_test", 0)))
        _chk("cem.s_sum", sum(int(v["solved"]) for v in bd.values()), int(cem.get("solved", 0)))

    return diffs, checked


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: public_planbench_recheck.py <json_path>", file=sys.stderr)
        return 2
    doc = json.loads(open(sys.argv[1], encoding="utf-8").read())
    diffs, checked = verify(doc)
    print(f"MATCH {diffs} (checked={checked})")
    if diffs:
        return 1
    print(f"Graft: {doc['wm_params']} + {doc['intact_params']} = {doc['combined_graft_pct']}% of {doc['backbone_params']}")
    fb = doc["frozen_llm_direct_baseline"]
    print(f"Frozen Lume-2B Base Direct Text: {fb['solved']}/150 ({fb['solve_rate']*100:.2f}%, {fb['ms_per_problem']:.1f}ms)")
    print("\n--- Part A: World Model (150 held-out PlanBench test problems) ---")
    for arm, rows in doc["part_a_world_model"].items():
        s1 = statistics.mean(r["step1_legal_causal_acc"] for r in rows) * 100
        k2 = statistics.mean(r["rollout_k2_acc"] for r in rows) * 100
        k4 = statistics.mean(r["rollout_k4_acc"] for r in rows) * 100
        pe = statistics.mean(r["pre_erank"] for r in rows)
        dz = statistics.mean(r["q_reg_deadzone_frac"] for r in rows) * 100
        print(f"  {arm:12s} | 1-step={s1:5.2f}% | k2={k2:5.2f}% | k4={k4:5.2f}% | pre_erank={pe:5.2f} | deadzone={dz:5.1f}%")
    pb = doc["part_b_planning"]
    print("\n--- Part B: Closed-Loop Planning (exact IPC PDDL validator, 150 test problems) ---")
    for name, rows in [
        ("Lume-INTACT", pb["lume_intact_seeds"]),
        ("NC-I1 GoalOnly", pb["nc1_goal_only_seeds"]),
        ("NC-I3 OpenLoop", pb["nc3_open_loop_seeds"]),
    ]:
        sr = statistics.mean(r["solve_rate"] for r in rows) * 100
        ms = statistics.mean(r["ms_per_problem"] for r in rows)
        print(f"  {name:16s} | solve={sr:5.2f}% | ms/prob={ms:6.2f}")
    cem = pb["cem_mpc"]
    print(f"  {'CEM-MPC':16s} | solve={cem['solve_rate']*100:5.2f}% | ms/prob={cem['ms_per_problem']:6.2f}")
    print("  Lume-INTACT Seed0 by depth:", pb["lume_intact_seeds"][0]["by_depth"])
    print("\n--- Part C: Public Impossible Goals (150 reachable vs 150 impossible) ---")
    imp = doc["part_c_impossible_goals_seeds"]
    print(
        f"  Post-Rollout AUROC={statistics.mean(r['post_rollout_overall_auroc'] for r in imp):.4f} "
        f"vs Pre-Cosine AUROC={statistics.mean(r['pre_cosine_overall_auroc'] for r in imp):.4f}"
    )
    print("  Seed0 by class:", imp[0]["by_class"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
