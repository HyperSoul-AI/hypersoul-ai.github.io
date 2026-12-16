#!/usr/bin/env python3
"""Pure-stdlib independent verifier (`MATCH []`) for `PUBLIC_RMSNORM_GSADL_BANKING77_STSB_10SEED.json`.

Run locally with `/usr/bin/python3 -B -I public_rmsnorm_gsadl_recheck.py <json_path>`.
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

    _chk("schema_version", doc.get("schema_version"), "PUBLIC_RMSNORM_GSADL_V1")
    ds = doc.get("datasets", {})
    _chk("b77_train_n", int(ds.get("banking77_train_n", 0)), 9993)
    _chk("b77_test_n", int(ds.get("banking77_test_n", 0)), 3076)
    _chk("stsb_test_n", int(ds.get("stsb_test_n", 0)), 1379)

    seeds = list(doc.get("seeds", []))
    regimes = doc.get("regimes", {})
    for rname, rdata in regimes.items():
        arms = rdata.get("arms", {})
        summ = rdata.get("summary", {})
        for arm, rows in arms.items():
            _chk(f"{rname}.{arm}.n_seeds", len(rows), len(seeds))
            s_exp = summ.get(arm, {})
            _chk(f"{rname}.{arm}.summary.n_seeds", s_exp.get("n_seeds"), len(rows))
            for k_row, k_sum in (
                ("banking77_linear_probe_acc", "banking77_acc"),
                ("stsb_zeroshot_spearman", "stsb_spearman"),
                ("pre_erank", "pre_erank"),
                ("pre_kappa_active", "pre_kappa_active"),
                ("post_erank", "post_erank"),
                ("post_kappa_active", "post_kappa_active"),
                ("q_reg_deadzone_frac", "q_reg_deadzone_frac"),
                ("q_reg_mean", "q_reg_mean"),
            ):
                vals = [float(r[k_row]) for r in rows]
                m = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                _chk(f"{rname}.{arm}.{k_sum}.mean", float(s_exp[k_sum]["mean"]), m, tol=5e-4)
                _chk(f"{rname}.{arm}.{k_sum}.std", float(s_exp[k_sum]["std"]), sd, tol=5e-4)

    return diffs, checked


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: public_rmsnorm_gsadl_recheck.py <json_path>", file=sys.stderr)
        return 2
    doc = json.loads(open(sys.argv[1], encoding="utf-8").read())
    diffs, checked = verify(doc)
    print(f"MATCH {diffs} (checked={checked})")
    if diffs:
        return 1
    for rname, rdata in doc["regimes"].items():
        print(f"\n=== {rname} (lambda={rdata['lambda']}) ===")
        for arm in ("jepa_only", "sigreg_only", "raw_sadl", "gsadl"):
            s = rdata["summary"][arm]
            print(
                f"  {arm:12s} | B77={s['banking77_acc']['mean']*100:5.2f}±{s['banking77_acc']['std']*100:4.2f}% "
                f"| STSB={s['stsb_spearman']['mean']:.4f}±{s['stsb_spearman']['std']:.4f} "
                f"| pre_erank={s['pre_erank']['mean']:5.2f} | pre_k={s['pre_kappa_active']['mean']:6.1f} "
                f"| deadzone={s['q_reg_deadzone_frac']['mean']*100:5.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
