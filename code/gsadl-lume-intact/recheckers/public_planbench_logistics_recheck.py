#!/usr/bin/env python3
"""Pure-stdlib independent verifier (`MATCH []`) for `PUBLIC_PLANBENCH_LOGISTICS_GSADL_INTACT_V1`."""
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

    _chk("schema_version", doc.get("schema_version"), "PUBLIC_PLANBENCH_LOGISTICS_GSADL_INTACT_V1")
    sp = doc.get("split", {})
    _chk("n_train", int(sp.get("n_train", 0)), 200)
    _chk("n_test", int(sp.get("n_test", 0)), 85)
    _chk("overlap", int(sp.get("overlap", -1)), 0)

    bb = int(doc.get("backbone_params", 0))
    tot = int(doc.get("wm_params", 0)) + int(doc.get("intact_params", 0)) + int(doc.get("iqe_params", 0))
    _chk("combined_graft_params", int(doc.get("combined_graft_params", -1)), tot)
    _chk("combined_graft_pct", float(doc.get("combined_graft_pct", -1)), round(100.0 * tot / max(1, bb), 4), tol=2e-4)

    for k in ("sigreg_only", "raw_sadl", "gsadl_v3"):
        rows = doc.get("part_a_world_model", {}).get(k, [])
        _chk(f"wm.{k}.n", len(rows), 3)
        for r in rows:
            _chk(f"wm.{k}.s{r.get('seed')}.s1", 0.0 <= float(r["step1_legal_causal_acc"]) <= 1.0, True)

    pb = doc.get("part_b_planning", {})
    for k in ("intact_pure_seeds", "intact_iqe_lyapunov_seeds", "nc1_goal_only_seeds", "nc2_shuffled_wm_seeds", "nc3_open_loop_seeds"):
        for r in pb.get(k, []):
            _chk(f"{k}.s{r.get('seed')}.rate", float(r["solve_rate"]), int(r["solved"]) / max(1, int(r["n_test"])), tol=1e-4)
    return diffs, checked


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: public_planbench_logistics_recheck.py <json_path>", file=sys.stderr)
        return 2
    doc = json.loads(open(sys.argv[1], encoding="utf-8").read())
    diffs, checked = verify(doc)
    print(f"MATCH {diffs} (checked={checked})")
    if diffs:
        return 1
    print(f"Logistics Budget: {doc['combined_graft_params']:,} ({doc['combined_graft_pct']}%)")
    fl = doc.get("frozen_llm_direct_baselines", {})
    for dn, r in fl.items():
        print(f"Frozen Lume-2B Direct ({dn}): {r['solved']}/{r['n_test']} ({r['solve_rate']*100:.2f}%, {r['ms_per_problem']:.1f} ms)")
    print("\n--- Part A (Logistics 6-Op Multi-City World Model, 85 test problems) ---")
    for arm, rows in doc["part_a_world_model"].items():
        s1 = statistics.mean(r["step1_legal_causal_acc"] for r in rows) * 100
        k2 = statistics.mean(r["rollout_k2_acc"] for r in rows) * 100
        k4 = statistics.mean(r["rollout_k4_acc"] for r in rows) * 100
        pe = statistics.mean(r["pre_erank"] for r in rows)
        dz = statistics.mean(r["q_reg_deadzone_frac"] for r in rows) * 100
        print(f"  {arm:12s} | 1-step={s1:5.2f}% | k2={k2:5.2f}% | k4={k4:5.2f}% | erank={pe:5.2f} | dz={dz:4.1f}%")
    print("\n--- Part B (Logistics 85 Held-Out Test Problems, Depths 3..48) ---")
    for name, key in [
        ("INTACT-Pure", "intact_pure_seeds"),
        ("INTACT+IQE-Lyap", "intact_iqe_lyapunov_seeds"),
        ("NC1-GoalOnly", "nc1_goal_only_seeds"),
        ("NC2-ShufWM", "nc2_shuffled_wm_seeds"),
        ("NC3-OpenLoop", "nc3_open_loop_seeds"),
    ]:
        rows = doc["part_b_planning"][key]
        sa = statistics.mean(r["step_action_acc"] for r in rows) * 100
        sr = statistics.mean(r["solve_rate"] for r in rows) * 100
        sg = statistics.mean(r["mean_subgoal_frac"] for r in rows) * 100
        print(f"  {name:16s} | step_acc={sa:5.2f}% | full_solve={sr:5.2f}% | subgoal={sg:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
