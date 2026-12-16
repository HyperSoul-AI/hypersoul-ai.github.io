#!/usr/bin/env python3
"""Pure-stdlib independent verifier (`MATCH []`) for `PUBLIC_PLANBENCH_HEAD2HEAD_ARENA`."""
from __future__ import annotations

import json
import math
import statistics
import sys


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: public_planbench_arena_recheck.py <ARENA.json>", file=sys.stderr)
        sys.exit(2)
    d = json.loads(open(sys.argv[1], encoding="utf-8").read())
    assert int(d["split"]["overlap"]) == 0, "Split overlap != 0"
    diffs: list[str] = []
    checked = 0
    for name, rows in d["per_method_seeds"].items():
        s = d["summary_table"][name]
        srs = [r["solved"] / r["n_test"] for r in rows]
        mss = [r["ms_per_problem"] for r in rows]
        r4s = [r["by_n_objects"]["4"]["solved"] / r["by_n_objects"]["4"]["n"] for r in rows if "4" in r["by_n_objects"]]
        r5s = [r["by_n_objects"]["5"]["solved"] / r["by_n_objects"]["5"]["n"] for r in rows if "5" in r["by_n_objects"]]
        checked += len(rows) * 4
        for r in rows:
            if abs(r["solve_rate"] - (r["solved"] / r["n_test"])) > 1e-4:
                diffs.append(f"{name}.seed{r['seed']}.solve_rate")
        if abs(round(statistics.mean(srs), 5) - s["solve_rate_mean"]) > 1e-4:
            diffs.append(f"{name}.solve_rate_mean")
        if abs(round(statistics.pstdev(srs), 5) - s["solve_rate_std"]) > 1e-4:
            diffs.append(f"{name}.solve_rate_std")
        if abs(round(statistics.mean(mss), 2) - s["ms_per_problem_mean"]) > 0.05:
            diffs.append(f"{name}.ms_per_problem_mean")
        if r4s and abs(round(statistics.mean(r4s), 5) - s["rate_4blk_mean"]) > 1e-4:
            diffs.append(f"{name}.rate_4blk_mean")
        if r5s and abs(round(statistics.mean(r5s), 5) - s["rate_5blk_mean"]) > 1e-4:
            diffs.append(f"{name}.rate_5blk_mean")

    ours = d["summary_table"]["HyperSoul-AI · G-SADL + Lume-INTACT+IQE (Ours)"]["solve_rate_mean"]
    best_other = max(v["solve_rate_mean"] for k, v in d["summary_table"].items() if not k.startswith("HyperSoul-AI"))
    margin = round((ours - best_other) * 100.0, 2)
    print(f"MATCH {diffs} | domain={d['domain']} | methods={len(d['summary_table'])} | checked={checked} | ours={ours*100:.2f}% vs best_other={best_other*100:.2f}% (margin={margin:+.2f}pp)")
    if diffs:
        sys.exit(1)


if __name__ == "__main__":
    main()
