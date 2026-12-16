#!/usr/bin/env python3
"""Pure-stdlib independent verifier (`MATCH []`) for `PUBLIC_PLANBENCH_V3_RELATIONAL_IQE_V1` JSONs."""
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

    _chk("schema_version", doc.get("schema_version"), "PUBLIC_PLANBENCH_V3_RELATIONAL_IQE_V1")
    sp = doc.get("split", {})
    _chk("n_train", int(sp.get("n_train", 0)), 350)
    _chk("n_test", int(sp.get("n_test", 0)), 150)
    _chk("overlap", int(sp.get("overlap", -1)), 0)
    _chk("split_sum", int(sp.get("n_test_4blk", 0)) + int(sp.get("n_test_5blk_ood", 0)), 150)

    bb = int(doc.get("backbone_params", 0))
    tot = int(doc.get("wm_params", 0)) + int(doc.get("intact_params", 0)) + int(doc.get("iqe_params", 0))
    _chk("combined_graft_params", int(doc.get("combined_graft_params", -1)), tot)
    _chk("combined_graft_pct", float(doc.get("combined_graft_pct", -1)), round(100.0 * tot / max(1, bb), 4), tol=2e-4)

    pb = doc.get("part_b_planning", {})
    for k in ("intact_pure_seeds", "intact_iqe_lyapunov_seeds", "nc1_goal_only_seeds", "nc2_shuffled_wm_seeds", "nc3_open_loop_seeds"):
        for r in pb.get(k, []):
            bd = r.get("by_depth", {})
            ns = sum(int(v["n"]) for v in bd.values())
            ss = sum(int(v["solved"]) for v in bd.values())
            _chk(f"{k}.s{r.get('seed')}.n", ns, int(r.get("n_test", 0)))
            _chk(f"{k}.s{r.get('seed')}.s", ss, int(r.get("solved", 0)))
            _chk(f"{k}.s{r.get('seed')}.rate", float(r.get("solve_rate", 0)), ss / max(1, ns), tol=1e-4)
            bo = r.get("by_n_objects", {})
            if bo:
                _chk(f"{k}.s{r.get('seed')}.on", sum(int(v["n"]) for v in bo.values()), int(r.get("n_test", 0)))
                _chk(f"{k}.s{r.get('seed')}.os", sum(int(v["solved"]) for v in bo.values()), int(r.get("solved", 0)))
    cem = pb.get("cem_mpc_iqe", {})
    if cem:
        bd = cem.get("by_depth", {})
        _chk("cem.n", sum(int(v["n"]) for v in bd.values()), int(cem.get("n_test", 0)))
        _chk("cem.s", sum(int(v["solved"]) for v in bd.values()), int(cem.get("solved", 0)))
    return diffs, checked


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: public_planbench_v3_recheck.py <json_path>", file=sys.stderr)
        return 2
    doc = json.loads(open(sys.argv[1], encoding="utf-8").read())
    diffs, checked = verify(doc)
    print(f"MATCH {diffs} (checked={checked})")
    if diffs:
        return 1
    print(f"Domain: {doc['domain']} | Budget: WM={doc['wm_params']:,} + INTACT={doc['intact_params']:,} + IQE={doc['iqe_params']:,} = {doc['combined_graft_params']:,} ({doc['combined_graft_pct']}%)")
    if doc.get("frozen_llm_direct_baseline"):
        lb = doc["frozen_llm_direct_baseline"]
        print(f"Frozen Lume-2B Direct Text: {lb['solved']}/{lb['n_test']} ({lb['solve_rate']*100:.2f}%, {lb['ms_per_problem']:.1f} ms/prob)")
    print("\n--- Part A (V3 Shared-Relational World Model, 150 test problems) ---")
    for arm, rows in doc["part_a_world_model"].items():
        s1 = statistics.mean(r["step1_legal_causal_acc"] for r in rows) * 100
        k2 = statistics.mean(r["rollout_k2_acc"] for r in rows) * 100
        k4 = statistics.mean(r["rollout_k4_acc"] for r in rows) * 100
        gs = statistics.mean(r["goal_sat_bal_acc"] for r in rows) * 100
        pe = statistics.mean(r["pre_erank"] for r in rows)
        dz = statistics.mean(r["q_reg_deadzone_frac"] for r in rows) * 100
        print(f"  {arm:12s} | 1-step={s1:5.2f}% | k2={k2:5.2f}% | k4={k4:5.2f}% | sat={gs:5.2f}% | erank={pe:5.2f} | dz={dz:4.1f}%")
    pb = doc["part_b_planning"]
    print("\n--- Part B (Exact IPC PDDL Closed-Loop, 150 held-out PlanBench test problems) ---")
    for name, key in [
        ("INTACT-Pure", "intact_pure_seeds"),
        ("INTACT+IQE-Lyap", "intact_iqe_lyapunov_seeds"),
        ("NC1-GoalOnly", "nc1_goal_only_seeds"),
        ("NC2-ShufWM", "nc2_shuffled_wm_seeds"),
        ("NC3-OpenLoop", "nc3_open_loop_seeds"),
    ]:
        rows = pb[key]
        sr = statistics.mean(r["solve_rate"] for r in rows) * 100
        sd = statistics.stdev(r["solve_rate"] for r in rows) * 100 if len(rows) > 1 else 0.0
        r4 = statistics.mean(r["by_n_objects"].get("4", {}).get("rate", 0.0) for r in rows) * 100
        r5 = statistics.mean(r["by_n_objects"].get("5", {}).get("rate", 0.0) for r in rows) * 100
        ms = statistics.mean(r["ms_per_problem"] for r in rows)
        print(f"  {name:16s} | overall={sr:5.2f}±{sd:4.2f}% (4blk={r4:5.1f}%, 5blk-OOD={r5:4.1f}%) | ms/prob={ms:6.2f}")
    cem = pb["cem_mpc_iqe"]
    print(f"  {'CEM-MPC+IQE':16s} | overall={cem['solve_rate']*100:5.2f}%       | ms/prob={cem['ms_per_problem']:6.2f}")
    print("  Seed0 INTACT+IQE-Lyap by depth:", pb["intact_iqe_lyapunov_seeds"][0]["by_depth"])
    print("\n--- Part C (150 Reachable vs 150 Impossible Public PDDL Goals, 0 impossible train labels) ---")
    imp = doc["part_c_impossible_goals_seeds"]
    print(
        f"  PreCos={statistics.mean(r['pre_cosine_only_auroc'] for r in imp):.4f} | "
        f"PCASub={statistics.mean(r['pca_subspace_auroc'] for r in imp):.4f} | "
        f"Unified={statistics.mean(r['unified_manifold_auroc'] for r in imp):.4f}"
    )
    print("  Seed0 by class:", imp[0]["by_class"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
