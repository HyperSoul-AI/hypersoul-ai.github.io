#!/usr/bin/env python3
"""Pure-stdlib offline rechecker for `PUBLIC_PLANBENCH_V4_HADAMARD_IQE_V1`."""
from __future__ import annotations

import json
import statistics
import sys


def main() -> int:
    path = sys.argv[1]
    d = json.load(open(path, encoding="utf-8"))
    errs: list[str] = []
    checked = 0

    def chk(name: str, got: float, exp: float, tol: float = 1e-4) -> None:
        nonlocal checked
        checked += 1
        if abs(float(got) - float(exp)) > tol:
            errs.append(f"{name}: got={got} exp={exp}")

    assert d["schema_version"] == "PUBLIC_PLANBENCH_V4_HADAMARD_IQE_V1"
    assert d["split"]["overlap"] == 0 and d["split"]["n_train"] == 350 and d["split"]["n_test"] == 150
    checked += 3
    rows = d["per_seed"]
    assert len(rows) == len(d["seeds"]) == 3
    checked += 1

    for r in rows:
        for k in ("pure", "lyapunov", "nc2_shuffled_wm", "nc3_open_loop"):
            b = r[k]
            chk(f"s{r['seed']}.{k}.sr", b["solve_rate"], b["solved"] / b["n_test"], 2e-5)
            chk(f"s{r['seed']}.{k}.sum_nobj", sum(v["solved"] for v in b["by_n_objects"].values()), b["solved"], 1e-9)
            chk(f"s{r['seed']}.{k}.sum_dep", sum(v["solved"] for v in b["by_depth"].values()), b["solved"], 1e-9)

    s = d["summary"]
    srs = [r["lyapunov"]["solve_rate"] for r in rows]
    chk("solve_rate_mean", s["solve_rate_mean"], statistics.mean(srs))
    chk("solve_rate_std", s["solve_rate_std"], statistics.pstdev(srs))
    chk("solve_rate_max", s["solve_rate_max"], max(srs))
    chk("pure_mean", s["pure_solve_rate_mean"], statistics.mean([r["pure"]["solve_rate"] for r in rows]))
    chk("rate_4blk_mean", s["rate_4blk_mean"], statistics.mean([r["lyapunov"]["by_n_objects"]["4"]["rate"] for r in rows]))
    chk("rate_5blk_mean", s["rate_5blk_mean"], statistics.mean([r["lyapunov"]["by_n_objects"]["5"]["rate"] for r in rows]))
    chk("ms_mean", s["ms_per_problem_mean"], statistics.mean([r["lyapunov"]["ms_per_problem"] for r in rows]), 0.02)
    chk("k4_mean", s["rollout_k4_mean"], statistics.mean([r["wm"]["rollout_k4_acc"] for r in rows]))
    chk("erank_mean", s["pre_erank_mean"], statistics.mean([r["wm"]["pre_erank"] for r in rows]), 0.01)
    chk("dz_mean", s["deadzone_mean"], statistics.mean([r["wm"]["q_reg_deadzone_frac"] for r in rows]))
    chk("nc2_mean", s["nc2_mean"], statistics.mean([r["nc2_shuffled_wm"]["solve_rate"] for r in rows]))
    chk("nc3_mean", s["nc3_mean"], statistics.mean([r["nc3_open_loop"]["solve_rate"] for r in rows]))
    chk("imp_auroc_mean", s["imp_auroc_mean"], statistics.mean([r["impossible"]["unified_manifold_auroc"] for r in rows]))

    print(f"MATCH {errs} checked={checked} domain={d['domain']} solve={s['solve_rate_mean']*100:.2f}%±{s['solve_rate_std']*100:.2f}% pure={s['pure_solve_rate_mean']*100:.2f}% ms={s['ms_per_problem_mean']} graft={s['total_graft_pct']}%")
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
