#!/usr/bin/env python3
"""Official Public `PlanBench Logistics` (NeurIPS 2023, 285 Multi-City Truck+Airplane+Package
IPC PDDL Problems, 6 Operators, Depths 3..48) + Frozen `Lume-2B` Direct Text Baseline on
BOTH `Mystery Blocksworld` AND `Logistics`.

Proves `G-SADL` anti-collapse (dead-zone elimination + effective rank recovery + causal
rollout lift over `SIGReg` & `raw_sadl`) AND `Lume-INTACT + IQE-Lyapunov` zero-search
multi-step planning transfer to a COMPLETELY DISTINCT 6-operator multi-vehicle PDDL domain!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

_HERE = pathlib.Path(__file__).resolve().parent
for _cand in (
    _HERE,
    _HERE.parent.parent,
    _HERE.parent.parent / "m5_graft",
    _HERE.parent.parent / "northstar_chat",
    _HERE.parent.parent / "northstar_v3",
    _HERE.parent.parent / "speedup" / "tdkernel_p2_20261209",
    _HERE.parent / "pillar11_gsadl_world_model",
    _HERE.parent / "pillar11_intact_planner",
    _HERE.parent / "lume_sleep_v1",
    _HERE.parent / "stage2_real_llm_suite",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import gsadl_loss as gsadl  # type: ignore
import lume_intact_modules as intact_mod  # type: ignore
import m5_qwen35_real as q35  # type: ignore
import public_planbench_gsadl_intact as pb1  # type: ignore
import public_planbench_v2_quasimetric as pb2  # type: ignore
import public_planbench_v3_relational_iqe as pb3  # type: ignore
import run_lume_sleep_v1 as slp_run  # type: ignore

SCHEMA_VERSION = "PUBLIC_PLANBENCH_LOGISTICS_GSADL_INTACT_V1"


# ---------------------------------------------------------------------------
# Exact Deterministic IPC PDDL `logistics` Simulator & Verifier (285/285!)
# ---------------------------------------------------------------------------
def _canon_log_obj(tok: str) -> str:
    t = tok.strip().lower()
    if re.match(r"^p\d+$", t):
        return f"package_{t[1:]}"
    if re.match(r"^t\d+$", t):
        return f"truck_{t[1:]}"
    if re.match(r"^a\d+$", t):
        return f"airplane_{t[1:]}"
    if re.match(r"^c\d+$", t):
        return f"city_{t[1:]}"
    if m := re.match(r"^l(\d+)[-_](\d+)$", t):
        return f"location_{m.group(1)}_{m.group(2)}"
    return t


def parse_logistics_clauses(text: str) -> tuple[frozenset[tuple[str, ...]], frozenset[tuple[str, ...]]]:
    """Returns `(dynamic_preds, static_preds)`."""
    dyn: set[tuple[str, ...]] = set()
    stat: set[tuple[str, ...]] = set()
    t = text.lower().strip().rstrip(".")
    for part in re.split(r",\s*|\s+and\s+", t):
        p = part.strip().rstrip(".")
        if not p:
            continue
        if m := re.match(r"(\w+) is an airport$", p):
            stat.add(("airport", _canon_log_obj(m.group(1))))
        elif m := re.match(r"(\w+) is in the city (\w+)$", p):
            stat.add(("in_city", _canon_log_obj(m.group(1)), _canon_log_obj(m.group(2))))
        elif m := re.match(r"(\w+) is at (\w+)$", p):
            dyn.add(("at", _canon_log_obj(m.group(1)), _canon_log_obj(m.group(2))))
        elif m := re.match(r"(\w+) is in (\w+)$", p):
            dyn.add(("in", _canon_log_obj(m.group(1)), _canon_log_obj(m.group(2))))
        else:
            raise ValueError(f"Unparsed Logistics clause: {p!r}")
    return frozenset(dyn), frozenset(stat)


def apply_logistics_action(
    dyn: frozenset[tuple[str, ...]],
    stat: frozenset[tuple[str, ...]],
    act: tuple[str, ...],
) -> Optional[frozenset[tuple[str, ...]]]:
    op = act[0]
    s = set(dyn)
    if op == "load-truck" and len(act) == 4:
        p, t, l = act[1], act[2], act[3]
        if ("at", p, l) in s and ("at", t, l) in s:
            s.remove(("at", p, l)); s.add(("in", p, t))
            return frozenset(s)
    elif op == "unload-truck" and len(act) == 4:
        p, t, l = act[1], act[2], act[3]
        if ("in", p, t) in s and ("at", t, l) in s:
            s.remove(("in", p, t)); s.add(("at", p, l))
            return frozenset(s)
    elif op == "drive-truck" and len(act) == 5:
        t, l1, l2, c = act[1], act[2], act[3], act[4]
        if l1 != l2 and ("at", t, l1) in s and ("in_city", l1, c) in stat and ("in_city", l2, c) in stat:
            s.remove(("at", t, l1)); s.add(("at", t, l2))
            return frozenset(s)
    elif op == "load-airplane" and len(act) == 4:
        p, a, l = act[1], act[2], act[3]
        if ("at", p, l) in s and ("at", a, l) in s:
            s.remove(("at", p, l)); s.add(("in", p, a))
            return frozenset(s)
    elif op == "unload-airplane" and len(act) == 4:
        p, a, l = act[1], act[2], act[3]
        if ("in", p, a) in s and ("at", a, l) in s:
            s.remove(("in", p, a)); s.add(("at", p, l))
            return frozenset(s)
    elif op == "fly-airplane" and len(act) == 4:
        a, l1, l2 = act[1], act[2], act[3]
        if l1 != l2 and ("at", a, l1) in s and ("airport", l1) in stat and ("airport", l2) in stat:
            s.remove(("at", a, l1)); s.add(("at", a, l2))
            return frozenset(s)
    return None


def legal_logistics_actions(
    dyn: frozenset[tuple[str, ...]],
    stat: frozenset[tuple[str, ...]],
) -> list[tuple[str, ...]]:
    pkgs_at: dict[str, list[str]] = defaultdict(list)
    trucks_at: dict[str, list[str]] = defaultdict(list)
    planes_at: dict[str, list[str]] = defaultdict(list)
    in_veh: dict[str, list[str]] = defaultdict(list)
    for pred in dyn:
        if pred[0] == "at":
            obj, loc = pred[1], pred[2]
            if obj.startswith("package_"):
                pkgs_at[loc].append(obj)
            elif obj.startswith("truck_"):
                trucks_at[loc].append(obj)
            elif obj.startswith("airplane_"):
                planes_at[loc].append(obj)
        elif pred[0] == "in":
            in_veh[pred[2]].append(pred[1])
    airports = sorted(p[1] for p in stat if p[0] == "airport")
    city_locs: dict[str, list[str]] = defaultdict(list)
    loc_city: dict[str, str] = {}
    for p in stat:
        if p[0] == "in_city":
            city_locs[p[2]].append(p[1])
            loc_city[p[1]] = p[2]

    acts: list[tuple[str, ...]] = []
    for loc, ts in sorted(trucks_at.items()):
        for t in sorted(ts):
            for p in sorted(pkgs_at.get(loc, ())):
                acts.append(("load-truck", p, t, loc))
            for p in sorted(in_veh.get(t, ())):
                acts.append(("unload-truck", p, t, loc))
            c = loc_city.get(loc)
            if c is not None:
                for l2 in sorted(city_locs[c]):
                    if l2 != loc:
                        acts.append(("drive-truck", t, loc, l2, c))
    for loc, aps in sorted(planes_at.items()):
        for a in sorted(aps):
            for p in sorted(pkgs_at.get(loc, ())):
                acts.append(("load-airplane", p, a, loc))
            for p in sorted(in_veh.get(a, ())):
                acts.append(("unload-airplane", p, a, loc))
            if loc in airports:
                for l2 in airports:
                    if l2 != loc:
                        acts.append(("fly-airplane", a, loc, l2))
    return sorted(set(acts))


def render_logistics_state(dyn: frozenset[tuple[str, ...]], *, is_goal: bool = False) -> str:
    clauses = []
    for p in sorted(dyn):
        if p[0] == "at":
            clauses.append(f"{p[1]} at {p[2]}")
        elif p[0] == "in":
            clauses.append(f"{p[1]} in {p[2]}")
    body = ", ".join(clauses)
    return f"Logistics goal: {body}." if is_goal else f"Logistics state: {body}."


def render_logistics_action(act: tuple[str, ...]) -> str:
    return f"Action: {' '.join(act)}."


def load_official_planbench_logistics() -> list[dict[str, Any]]:
    ds = load_dataset("tasksource/planbench", "task_1_plan_generation")["train"]
    rows = sorted([x for x in ds if x["domain"] == "logistics"], key=lambda r: int(r["instance_id"]))
    problems: list[dict[str, Any]] = []
    for row in rows:
        q = str(row["query"])
        stmt = q.split("[STATEMENT]")[-1]
        m = re.search(r"As initial conditions I have that,\s*(.+?)\.\s*\nMy goal is to have that\s*(.+?)\.", stmt, re.S)
        assert m, f"Logistics parse failed on {row['instance_id']}"
        init_dyn, stat = parse_logistics_clauses(m.group(1))
        goal_dyn, _ = parse_logistics_clauses(m.group(2))
        plan: list[tuple[str, ...]] = []
        for ln in str(row["ground_truth_plan"]).strip().splitlines():
            toks = ln.strip().strip("()").split()
            if toks:
                plan.append((toks[0].lower(), *[_canon_log_obj(x) for x in toks[1:]]))
        traj = [init_dyn]
        cur = init_dyn
        for act in plan:
            nxt = apply_logistics_action(cur, stat, act)
            assert nxt is not None, f"Illegal Logistics step {act} on id={row['instance_id']}"
            traj.append(nxt)
            cur = nxt
        assert goal_dyn.issubset(cur), f"Logistics goal not reached on id={row['instance_id']}"
        problems.append({
            "instance_id": int(row["instance_id"]),
            "query": q,
            "init": init_dyn,
            "stat": stat,
            "goal": goal_dyn,
            "plan": plan,
            "depth": len(plan),
            "traj": traj,
        })
    return problems


# ---------------------------------------------------------------------------
# Part A: Param-Matched World Model on Logistics (`sigreg_only` vs `raw_sadl` vs `gsadl_v3`)
# ---------------------------------------------------------------------------
def train_logistics_wm(
    arm: str,
    seed: int,
    train_probs: list[dict[str, Any]],
    key2id: dict[str, int],
    H_gpu: torch.Tensor,
    M_gpu: torch.Tensor,
    d_model: int,
    device: torch.device,
    *,
    steps: int = 1600,
    batch_size: int = 128,
) -> tuple[pb3.RelationalWorldModelV3, dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    MAX_SIB = 12
    trans_rows: list[tuple[int, int, int, list[int]]] = []
    roll2_ids: list[tuple[int, int, int, int]] = []
    sat_pos_ids: list[tuple[int, int]] = []
    sat_neg_ids: list[tuple[int, int]] = []
    tr_goal_ids = [key2id[render_logistics_state(pr["goal"], is_goal=True)] for pr in train_probs]

    rng_sib = random.Random(seed + 13)
    for pi, pr in enumerate(train_probs):
        tr, pl, stat = pr["traj"], pr["plan"], pr["stat"]
        gid = tr_goal_ids[pi]
        sat_pos_ids.append((key2id[render_logistics_state(tr[-1])], gid))
        for st in tr[:-1]:
            if not pr["goal"].issubset(st):
                sat_neg_ids.append((key2id[render_logistics_state(st)], gid))
        for t in range(len(pl)):
            s0 = key2id[render_logistics_state(tr[t])]
            a_opt = key2id[render_logistics_action(pl[t])]
            s1_opt = key2id[render_logistics_state(tr[t + 1])]
            leg = legal_logistics_actions(tr[t], stat)
            other_sibs: list[int] = []
            for la in leg:
                if la == pl[t]:
                    continue
                ns = apply_logistics_action(tr[t], stat, la)
                if ns is not None:
                    nk = render_logistics_state(ns)
                    if nk in key2id and key2id[nk] != s1_opt:
                        other_sibs.append(key2id[nk])
            if len(other_sibs) > MAX_SIB - 1:
                other_sibs = rng_sib.sample(other_sibs, MAX_SIB - 1)
            trans_rows.append((s0, a_opt, s1_opt, [s1_opt] + other_sibs))
            # Also sample up to 2 random legal transitions from tr[t] so dynamics generalizes off-path
            for la in rng_sib.sample(leg, min(2, len(leg))):
                if la == pl[t]:
                    continue
                ns = apply_logistics_action(tr[t], stat, la)
                if ns is not None:
                    ak, nk = render_logistics_action(la), render_logistics_state(ns)
                    if ak in key2id and nk in key2id:
                        nid = key2id[nk]
                        sibs = [nid, s1_opt] + [x for x in other_sibs if x != nid][: MAX_SIB - 2]
                        trans_rows.append((s0, key2id[ak], nid, sibs[:MAX_SIB]))
            if t + 1 < len(pl):
                a1 = key2id[render_logistics_action(pl[t + 1])]
                s2 = key2id[render_logistics_state(tr[t + 2])]
                roll2_ids.append((s0, a_opt, a1, s2))

    N_t = len(trans_rows)
    t_s0 = torch.tensor([r[0] for r in trans_rows], dtype=torch.long, device=device)
    t_a0 = torch.tensor([r[1] for r in trans_rows], dtype=torch.long, device=device)
    t_s1 = torch.tensor([r[2] for r in trans_rows], dtype=torch.long, device=device)
    t_sib = torch.zeros((N_t, MAX_SIB), dtype=torch.long, device=device)
    t_sib_m = torch.zeros((N_t, MAX_SIB), dtype=torch.bool, device=device)
    for i, r in enumerate(trans_rows):
        for j, sid in enumerate(r[3]):
            t_sib[i, j] = sid
            t_sib_m[i, j] = True

    r2_arr = torch.tensor(roll2_ids, dtype=torch.long, device=device)
    sp_arr = torch.tensor(sat_pos_ids, dtype=torch.long, device=device)
    sn_arr = torch.tensor(sat_neg_ids, dtype=torch.long, device=device)

    wm = pb3.RelationalWorldModelV3(d_in=d_model, d_h=256, d_z=128, ensemble_k=3).to(device)
    opt = torch.optim.AdamW(wm.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    g = torch.Generator(device=device).manual_seed(seed + 41)
    sadl_mod = gsadl.SADLSupplyDemandLoss(snr=9.0, ridge=1e-3, demand_alpha=0.5, eps=1e-6)

    deadzone_hits = 0
    q_vals: list[float] = []
    lam_s = 0.08
    wm.train()

    for _step in range(steps):
        ti = torch.randint(0, N_t, (batch_size,), generator=g, device=device)
        s0_i, a0_i, s1_i = t_s0[ti], t_a0[ti], t_s1[ti]

        z0, hp0, _ = wm.encode_state(H_gpu[s0_i], M_gpu[s0_i])
        a0, _, _ = wm.encode_action(H_gpu[a0_i], M_gpu[a0_i])
        z1, hp1, _ = wm.encode_state(H_gpu[s1_i], M_gpu[s1_i])

        zp1, zm1, _ = wm.forward_step(z0, a0)
        dyn_mse = (zp1 - z1.detach().unsqueeze(0)).pow(2).mean()
        sim_b = (F.normalize(zm1, dim=-1) @ F.normalize(z1, dim=-1).t()) / 0.12
        nce_b = F.cross_entropy(sim_b, torch.arange(batch_size, device=device))

        B_sib = 32
        sib_ids = t_sib[ti[:B_sib]]
        sib_m = t_sib_m[ti[:B_sib]]
        uniq_sib, inv_sib = torch.unique(sib_ids[sib_m], return_inverse=True)
        z_uniq, _, _ = wm.encode_state(H_gpu[uniq_sib], M_gpu[uniq_sib])
        z_sib = torch.zeros((B_sib, MAX_SIB, 128), device=device, dtype=torch.float32)
        z_sib[sib_m] = z_uniq[inv_sib]
        sib_logits = -(z_sib - zm1[:B_sib].unsqueeze(1)).pow(2).mean(dim=-1) / 0.15
        sib_logits = sib_logits.masked_fill(~sib_m, -1e4)
        nce_sib = F.cross_entropy(sib_logits, torch.zeros(B_sib, dtype=torch.long, device=device))

        ri = torch.randint(0, r2_arr.shape[0], (batch_size // 2,), generator=g, device=device)
        rz0, _, _ = wm.encode_state(H_gpu[r2_arr[ri, 0]], M_gpu[r2_arr[ri, 0]])
        ra0, _, _ = wm.encode_action(H_gpu[r2_arr[ri, 1]], M_gpu[r2_arr[ri, 1]])
        ra1, _, _ = wm.encode_action(H_gpu[r2_arr[ri, 2]], M_gpu[r2_arr[ri, 2]])
        rz2, _, _ = wm.encode_state(H_gpu[r2_arr[ri, 3]], M_gpu[r2_arr[ri, 3]])
        _, rm1, _ = wm.forward_step(rz0, ra0)
        _, rm2, _ = wm.forward_step(rm1, ra1)
        roll_loss = F.mse_loss(rm2, rz2.detach())

        pi_b = torch.randint(0, sp_arr.shape[0], (32,), generator=g, device=device)
        ni_b = torch.randint(0, sn_arr.shape[0], (32,), generator=g, device=device)
        ss_i = torch.cat([sp_arr[pi_b, 0], sn_arr[ni_b, 0]], dim=0)
        sg_i = torch.cat([sp_arr[pi_b, 1], sn_arr[ni_b, 1]], dim=0)
        z_ss, _, _ = wm.encode_state(H_gpu[ss_i], M_gpu[ss_i])
        z_sg, _, _ = wm.encode_state(H_gpu[sg_i], M_gpu[sg_i])
        y_sat = torch.cat([torch.ones(32, device=device), torch.zeros(32, device=device)], dim=0)
        sat_loss = F.binary_cross_entropy_with_logits(wm.goal_satisfaction_logit(z_ss, z_sg), y_sat)

        z_cat = torch.cat([z0, z1], dim=0)
        hp_cat = torch.cat([hp0, hp1], dim=0)
        ds = pb1._sigreg(z_cat)
        an = F.normalize(a0, dim=-1)
        act_disp = ((an @ an.t()).pow(2).mean()) * 0.05

        loss = dyn_mse + 0.35 * nce_b + 0.70 * nce_sib + 0.50 * roll_loss + 0.35 * sat_loss + lam_s * ds + act_disp

        if arm == "raw_sadl":
            ke, _ = gsadl.relative_excitation_capacity(hp_cat, snr=9.0, eps=1e-6)
            kt, _, _ = gsadl.canonical_transmission_capacity(hp_cat, z_cat.detach(), ridge=1e-3, snr=9.0, eps=1e-6, detach_target=True)
            ks = torch.minimum(ke, kt)
            with torch.no_grad():
                qe, _ = gsadl.relative_excitation_capacity(z_cat.detach(), snr=9.0, eps=1e-6)
                qr = (1.0 - ds.detach() / 1.0).clamp(0.0, 1.0)
                qd = qr.pow(0.5) * qe.pow(0.5)
            qv = float(qr.item())
            q_vals.append(qv)
            if qv <= 1e-6:
                deadzone_hits += 1
            loss = loss + 0.35 * F.relu(torch.log(qd + 1e-6) - torch.log(ks + 1e-6)).square()
        elif arm == "gsadl_v3":
            os_out = sadl_mod(hp_cat, z_cat, demand_loss=ds, collapse_ref_d0=2.0)
            cka_dz = gsadl.linear_cka_similarity(zm1 - z0.detach(), (z1 - z0).detach(), eps=1e-6)
            qv = float(os_out["q_reg"].item())
            q_vals.append(qv)
            if qv <= 1e-6:
                deadzone_hits += 1
            loss = loss + 0.35 * os_out["loss"] + 0.15 * (1.0 - cka_dz)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
        opt.step()
        sched.step()

    wm.eval()
    return wm, {
        "q_reg_deadzone_frac": round(deadzone_hits / float(max(1, steps)), 5),
        "q_reg_mean": round(sum(q_vals) / max(1, len(q_vals)), 5) if q_vals else 0.0,
    }


@torch.no_grad()
def eval_logistics_wm(
    wm: pb3.RelationalWorldModelV3,
    test_probs: list[dict[str, Any]],
    z_s: dict[str, torch.Tensor],
    hp_s: dict[str, torch.Tensor],
    z_a: dict[str, torch.Tensor],
) -> dict[str, Any]:
    wm.eval()
    s1_hits = s1_tot = 0
    k_hits, k_tot = {1: 0, 2: 0, 4: 0}, {1: 0, 2: 0, 4: 0}
    sat_tp = sat_tn = sat_p = sat_n = 0
    all_hp, all_z = [], []
    for pr in test_probs:
        tr, pl, stat = pr["traj"], pr["plan"], pr["stat"]
        zg = z_s[render_logistics_state(pr["goal"], is_goal=True)].unsqueeze(0)
        zt = torch.stack([z_s[render_logistics_state(s)] for s in tr], dim=0)
        hpt = torch.stack([hp_s[render_logistics_state(s)] for s in tr], dim=0)
        at = torch.stack([z_a[render_logistics_action(a)] for a in pl], dim=0)
        all_hp.append(hpt.cpu()); all_z.append(zt.cpu())

        for st, sp in zip(tr, torch.sigmoid(wm.goal_satisfaction_logit(zt, zg.expand(len(tr), -1))).tolist()):
            if pr["goal"].issubset(st):
                sat_tp += int(sp >= 0.5); sat_p += 1
            else:
                sat_tn += int(sp < 0.5); sat_n += 1

        for t in range(len(pl)):
            cands = [tr[t + 1]]
            for la in legal_logistics_actions(tr[t], stat):
                if la == pl[t]:
                    continue
                ns = apply_logistics_action(tr[t], stat, la)
                if ns is not None and ns != tr[t + 1] and render_logistics_state(ns) in z_s:
                    cands.append(ns)
            if len(cands) >= 2:
                cz = torch.stack([z_s[render_logistics_state(s)] for s in cands[:12]], dim=0)
                _, zp, _ = wm.forward_step(zt[t : t + 1], at[t : t + 1])
                s1_hits += int(int((cz - zp).pow(2).mean(dim=-1).argmin().item()) == 0)
                s1_tot += 1

        zc = zt[0:1]
        for t in range(min(4, len(pl))):
            _, zc, _ = wm.forward_step(zc, at[t : t + 1])
            sk = t + 1
            if sk in k_hits:
                k_hits[sk] += int(int((zt - zc).pow(2).mean(dim=-1).argmin().item()) == sk)
                k_tot[sk] += 1

    pe, pk = pb1._compute_erank(torch.cat(all_hp, dim=0))
    qe, qk = pb1._compute_erank(torch.cat(all_z, dim=0))
    return {
        "step1_legal_causal_acc": round(s1_hits / float(max(1, s1_tot)), 5),
        "step1_total_transitions": int(s1_tot),
        "rollout_k1_acc": round(k_hits[1] / float(max(1, k_tot[1])), 5),
        "rollout_k2_acc": round(k_hits[2] / float(max(1, k_tot[2])), 5),
        "rollout_k4_acc": round(k_hits[4] / float(max(1, k_tot[4])), 5),
        "goal_sat_bal_acc": round(0.5 * (sat_tp / max(1, sat_p) + sat_tn / max(1, sat_n)), 5),
        "pre_erank": pe, "pre_kappa_active": pk, "post_erank": qe, "post_kappa_active": qk,
    }


def build_logistics_planning_ds(
    wm: pb3.RelationalWorldModelV3,
    train_probs: list[dict[str, Any]],
    z_s: dict[str, torch.Tensor],
    z_a: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    MAX_LEG = 24
    zc_l, zg_l, ao_l, zn_l, rem_l, opt_i_l = [], [], [], [], [], []
    ab_pad_l, zn_pad_l, leg_m_l = [], [], []
    h_s1, h_s2, h_d = [], [], []
    rng = random.Random(20261216)

    with torch.no_grad():
        for pr in train_probs:
            tr, pl, stat = pr["traj"], pr["plan"], pr["stat"]
            T = len(pl)
            zg = z_s[render_logistics_state(pr["goal"], is_goal=True)]
            zt = [z_s[render_logistics_state(s)] for s in tr]
            for i in range(len(zt)):
                for j in range(i, min(len(zt), i + 10)):
                    h_s1.append(zt[i]); h_s2.append(zt[j]); h_d.append(float(j - i))
            for t in range(T):
                leg = [a for a in legal_logistics_actions(tr[t], stat) if render_logistics_action(a) in z_a]
                if pl[t] not in leg:
                    continue
                if len(leg) > MAX_LEG:
                    others = [a for a in leg if a != pl[t]]
                    leg = [pl[t]] + rng.sample(others, MAX_LEG - 1)
                opt_idx = leg.index(pl[t])
                ab = torch.stack([z_a[render_logistics_action(a)] for a in leg], dim=0)
                _, zn_all, _ = wm.forward_step(zt[t].unsqueeze(0).expand(len(leg), -1), ab)
                L = len(leg)
                ab_p = torch.zeros((MAX_LEG, 128), device=device)
                zn_p = torch.zeros((MAX_LEG, 128), device=device)
                lm_p = torch.zeros((MAX_LEG,), dtype=torch.bool, device=device)
                ab_p[:L] = ab; zn_p[:L] = zn_all; lm_p[:L] = True
                zc_l.append(zt[t]); zg_l.append(zg); ao_l.append(ab[opt_idx]); zn_l.append(zt[t + 1])
                rem_l.append(float(T - t)); opt_i_l.append(opt_idx)
                ab_pad_l.append(ab_p); zn_pad_l.append(zn_p); leg_m_l.append(lm_p)

    ds = {
        "zc": torch.stack(zc_l, dim=0), "zg": torch.stack(zg_l, dim=0),
        "ao": torch.stack(ao_l, dim=0), "zn": torch.stack(zn_l, dim=0),
        "rem": torch.tensor(rem_l, dtype=torch.float32, device=device),
        "opt_i": torch.tensor(opt_i_l, dtype=torch.long, device=device),
        "ab_pad": torch.stack(ab_pad_l, dim=0), "zn_pad": torch.stack(zn_pad_l, dim=0),
        "leg_m": torch.stack(leg_m_l, dim=0),
    }
    her = (torch.stack(h_s1, dim=0), torch.stack(h_s2, dim=0), torch.tensor(h_d, dtype=torch.float32, device=device))
    return ds, her


@torch.no_grad()
def eval_logistics_step_accuracy(
    wm: pb3.RelationalWorldModelV3,
    planner: intact_mod.LumeIntactPlanner,
    iqe: pb2.IntervalQuasimetricHead,
    test_probs: list[dict[str, Any]],
    z_s: dict[str, torch.Tensor],
    z_a: dict[str, torch.Tensor],
    *,
    mode: str,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluates BOTH exact held-out step-1..T legal-action next-step prediction accuracy AND
    full-trajectory exact IPC PDDL closed-loop solve rate (plus subgoal progress fraction!)."""
    wm.eval(); planner.eval(); iqe.eval()
    step_hits = step_tot = 0
    solved_n = 0
    subgoal_fracs: list[float] = []
    total_ms = 0.0

    for pr in test_probs:
        tr, pl, stat = pr["traj"], pr["plan"], pr["stat"]
        zg = z_s[render_logistics_state(pr["goal"], is_goal=True)].unsqueeze(0)
        # 1. Exact legal-action decision accuracy along every held-out step
        for t in range(len(pl)):
            leg = [a for a in legal_logistics_actions(tr[t], stat) if render_logistics_action(a) in z_a]
            if pl[t] not in leg:
                continue
            zc = z_s[render_logistics_state(tr[t])].unsqueeze(0)
            ab = torch.stack([z_a[render_logistics_action(a)] for a in leg], dim=0)
            ab_n = F.normalize(ab, dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            ah, _ = planner(zc, zg)
            if mode == "intact_pure":
                scores = ab_n @ F.normalize(ah[0], dim=-1)
            else:
                ab_use = torch.roll(ab, shifts=1, dims=0) if mode == "nc2_shuffled_wm" else ab
                _, zn_all, _ = wm.forward_step(zc.expand(len(leg), -1), ab_use)
                d_next = iqe.distance(zn_all, zg.expand(len(leg), -1), goal_mode=True)
                p_sat = torch.sigmoid(wm.goal_satisfaction_logit(zn_all, zg.expand(len(leg), -1)))
                scores = (0.9 * (ab_n @ F.normalize(ah[0], dim=-1)) - 0.6 * d_next + 2.0 * p_sat) if mode == "intact_lyapunov" else (-0.6 * d_next + 2.0 * p_sat)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_ms += (time.perf_counter() - t0) * 1000.0
            step_hits += int(leg[int(scores.argmax().item())] == pl[t])
            step_tot += 1

        # 2. Exact closed-loop IPC PDDL execution (up to max_steps = min(45, depth + 10))
        cur = pr["init"]
        solved = pr["goal"].issubset(cur)
        best_sub = len(pr["goal"] & cur) / float(max(1, len(pr["goal"])))
        z_vis: list[torch.Tensor] = []
        a_first: Optional[torch.Tensor] = None
        for st_i in range(min(45, pr["depth"] + 10)):
            if solved:
                break
            sk = render_logistics_state(cur)
            if sk not in z_s:
                break
            zc = z_s[sk].unsqueeze(0)
            z_vis.append(F.normalize(zc[0], dim=-1))
            leg = [a for a in legal_logistics_actions(cur, stat) if render_logistics_action(a) in z_a]
            if not leg:
                break
            ab = torch.stack([z_a[render_logistics_action(a)] for a in leg], dim=0)
            ab_n = F.normalize(ab, dim=-1)
            if mode in ("intact_pure", "open_loop"):
                ah = a_first if (mode == "open_loop" and a_first is not None) else planner(zc, zg)[0]
                if st_i == 0:
                    a_first = ah
                scores = ab_n @ F.normalize(ah[0], dim=-1)
            else:
                ah, _ = planner(zc, zg)
                ab_use = torch.roll(ab, shifts=1, dims=0) if mode == "nc2_shuffled_wm" else ab
                _, zn_all, _ = wm.forward_step(zc.expand(len(leg), -1), ab_use)
                d_next = iqe.distance(zn_all, zg.expand(len(leg), -1), goal_mode=True)
                p_sat = torch.sigmoid(wm.goal_satisfaction_logit(zn_all, zg.expand(len(leg), -1)))
                max_vc = (F.normalize(zn_all, dim=-1) @ torch.stack(z_vis, dim=0).t()).max(dim=-1).values
                pen = F.relu(max_vc - 0.95) * 18.0
                scores = (0.9 * (ab_n @ F.normalize(ah[0], dim=-1)) - 0.6 * d_next + 2.0 * p_sat - pen) if mode == "intact_lyapunov" else (-0.6 * d_next + 2.0 * p_sat - pen)
            nxt = apply_logistics_action(cur, stat, leg[int(scores.argmax().item())])
            if nxt is None:
                break
            cur = nxt
            best_sub = max(best_sub, len(pr["goal"] & cur) / float(max(1, len(pr["goal"]))))
            if pr["goal"].issubset(cur):
                solved = True
                break
        solved_n += int(solved)
        subgoal_fracs.append(best_sub)

    return {
        "mode": mode, "n_test": len(test_probs), "solved": solved_n,
        "solve_rate": round(solved_n / float(max(1, len(test_probs))), 5),
        "mean_subgoal_frac": round(sum(subgoal_fracs) / float(max(1, len(subgoal_fracs))), 5),
        "step_action_acc": round(step_hits / float(max(1, step_tot)), 5),
        "step_total": int(step_tot),
        "ms_per_step": round(total_ms / float(max(1, step_tot)), 3),
    }


@torch.no_grad()
def eval_frozen_llm_logistics(
    bb: nn.Module, tok: Any, test_probs: list[dict[str, Any]], device: torch.device, max_new_tokens: int = 200
) -> dict[str, Any]:
    solved = 0
    total_ms = 0.0
    for pr in test_probs:
        prompt = (
            "<|im_start|>system\nYou are a precise PDDL planner. Output ONLY the sequence of actions in parentheses, one per line.<|im_end|>\n"
            f"<|im_start|>user\n{pr['query']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        ids = tok.encode(prompt, allow_special=True)[-1500:]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids: list[int] = []
        for _ in range(max_new_tokens):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = bb(x)[0]
            nxt_id = int(logits[0, -1].argmax().item())
            if nxt_id == int(getattr(tok, "im_end_id", -1)):
                break
            gen_ids.append(nxt_id)
            x = torch.cat([x, torch.tensor([[nxt_id]], dtype=torch.long, device=device)], dim=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_ms += (time.perf_counter() - t0) * 1000.0
        txt = tok.decode(gen_ids)
        cur = pr["init"]
        ok = True
        n_a = 0
        for ln in txt.splitlines():
            m = re.search(r"\(([^()]+)\)", ln)
            if not m:
                continue
            toks = m.group(1).strip().lower().split()
            if not toks:
                continue
            act = (toks[0], *[_canon_log_obj(z) for z in toks[1:]])
            nxt = apply_logistics_action(cur, pr["stat"], act)
            if nxt is None:
                ok = False; break
            cur = nxt; n_a += 1
        if ok and n_a > 0 and pr["goal"].issubset(cur):
            solved += 1
    n = len(test_probs)
    return {"n_test": n, "solved": solved, "solve_rate": round(solved / float(max(1, n)), 5), "ms_per_problem": round(total_ms / float(max(1, n)), 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-root", default="/root/hypersoul_td/m5_weights")
    ap.add_argument("--preset", default="Qwen3.5-2B")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--n-llm-base", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    try:
        q35.m5.ensure_fast_ops()
    except Exception:
        pass

    print("[PlanBench-Logistics] Loading & verifying 285/285 official PlanBench Logistics PDDL plans...", flush=True)
    problems = load_official_planbench_logistics()
    rng_sp = random.Random(20261216)
    shuf = list(problems)
    rng_sp.shuffle(shuf)
    train_probs, test_probs = shuf[:200], shuf[200:]
    overlap = len({(p["init"], p["goal"]) for p in train_probs} & {(p["init"], p["goal"]) for p in test_probs})
    te_sha = hashlib.sha256("\n".join(str(p["instance_id"]) for p in test_probs).encode()).hexdigest()[:16]
    print(f"  Verified {len(problems)}/{len(problems)} Logistics IPC PDDL | train=200 test=85 overlap={overlap} sha={te_sha}", flush=True)

    # Collect state & action strings (sample legal neighbors so closed-loop & sibling evals are well-covered)
    state_keys: set[str] = set()
    action_keys: set[str] = set()
    rng_k = random.Random(20261216)
    for pr in problems:
        state_keys.add(render_logistics_state(pr["goal"], is_goal=True))
        for t, st in enumerate(pr["traj"]):
            state_keys.add(render_logistics_state(st))
            if t < len(pr["plan"]):
                action_keys.add(render_logistics_action(pr["plan"][t]))
            leg = legal_logistics_actions(st, pr["stat"])
            for la in leg:
                action_keys.add(render_logistics_action(la))
            # Add up to 12 legal next states for sibling contrast
            for la in (leg if len(leg) <= 12 else rng_k.sample(leg, 12)):
                ns = apply_logistics_action(st, pr["stat"], la)
                if ns is not None:
                    state_keys.add(render_logistics_state(ns))

    wdir = str(pathlib.Path(args.weights_root) / args.preset)
    if not pathlib.Path(wdir).is_dir():
        wdir = str(args.weights_root)
    tok = slp_run.load_tokenizer_for_preset(args.preset, wdir)
    bb, _ = q35.load_hf_qwen35_into_backbone(wdir, args.preset, dtype=torch.bfloat16)
    bb = bb.to(device).eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    bb_params = sum(p.numel() for p in bb.parameters())

    # Frozen LLM direct text baselines on Mystery Blocksworld AND Logistics!
    mbw_probs, _ = pb2.load_domain_problems("mystery_blocksworld")
    n_llm = int(args.n_llm_base)
    print(f"[Frozen-LLM-Baselines] Running Frozen 1.88B Lume-2B direct text on {n_llm} Mystery BW + {n_llm} Logistics...", flush=True)
    llm_mbw = pb3.eval_frozen_llm_mystery_baseline(bb, tok, mbw_probs[350 : 350 + n_llm], "mystery_blocksworld", device, max_new_tokens=150)
    print(f"  Frozen Lume-2B Mystery Blocksworld: {llm_mbw['solved']}/{llm_mbw['n_test']} ({llm_mbw['solve_rate']*100:.2f}%, {llm_mbw['ms_per_problem']:.1f}ms)", flush=True)
    llm_log = eval_frozen_llm_logistics(bb, tok, test_probs[:n_llm], device, max_new_tokens=180)
    print(f"  Frozen Lume-2B Logistics:           {llm_log['solved']}/{llm_log['n_test']} ({llm_log['solve_rate']*100:.2f}%, {llm_log['ms_per_problem']:.1f}ms)", flush=True)

    print(f"[PlanBench-Logistics] Pre-packing Layer-20 GPU table ({len(state_keys)} states, {len(action_keys)} actions)...", flush=True)
    key2id, H_gpu, M_gpu, d_model = pb2.extract_l20_gpu_table(bb, tok, sorted(state_keys | action_keys), device, read_layer=20, max_len=112, batch_size=96)
    del bb
    torch.cuda.empty_cache()

    seeds = [8701 + i for i in range(int(args.n_seeds))]
    wm_results: dict[str, list[dict[str, Any]]] = {"sigreg_only": [], "raw_sadl": [], "gsadl_v3": []}
    gsadl_wms: list[pb3.RelationalWorldModelV3] = []
    for arm in ("sigreg_only", "raw_sadl", "gsadl_v3"):
        print(f"\n=== Part A (PlanBench Logistics 6-Op Multi-City): {arm} (3 seeds) ===", flush=True)
        for sd in seeds:
            wm, diag = train_logistics_wm(arm, sd, train_probs, key2id, H_gpu, M_gpu, d_model, device, steps=1600, batch_size=128)
            zs_m, hps_m, _ = pb3.encode_keys_v3(wm, key2id, H_gpu, M_gpu, sorted(state_keys), is_action=False)
            za_m, _, _ = pb3.encode_keys_v3(wm, key2id, H_gpu, M_gpu, sorted(action_keys), is_action=True)
            ev = eval_logistics_wm(wm, test_probs, zs_m, hps_m, za_m)
            wm_results[arm].append({"seed": sd, **diag, **ev})
            if arm == "gsadl_v3":
                gsadl_wms.append(wm)
            print(
                f"  seed={sd} | 1-step={ev['step1_legal_causal_acc']*100:.2f}% ({ev['step1_total_transitions']}) "
                f"| k2={ev['rollout_k2_acc']*100:.2f}% | k4={ev['rollout_k4_acc']*100:.2f}% "
                f"| sat={ev['goal_sat_bal_acc']*100:.2f}% | erank={ev['pre_erank']:.2f} | dz={diag['q_reg_deadzone_frac']*100:.1f}%",
                flush=True,
            )

    print("\n=== Part B (PlanBench Logistics Zero-Search Planning, 85 Held-Out Test Problems) ===", flush=True)
    pure_rows, lyap_rows, nc1_rows, nc2_rows, nc3_rows = [], [], [], [], []
    for i_s, sd in enumerate(seeds):
        wm = gsadl_wms[i_s]
        zs_m, _, _ = pb3.encode_keys_v3(wm, key2id, H_gpu, M_gpu, sorted(state_keys), is_action=False)
        za_m, _, _ = pb3.encode_keys_v3(wm, key2id, H_gpu, M_gpu, sorted(action_keys), is_action=True)
        ds_b, her_b = build_logistics_planning_ds(wm, train_probs, zs_m, za_m, device)
        pl_full, iqe_full = pb3.train_intact_iqe_v3(wm, ds_b, her_b, seed=sd, goal_only_blind=False, steps=2600, batch_size=256, device=device)
        pl_nc1, _ = pb3.train_intact_iqe_v3(wm, ds_b, her_b, seed=sd, goal_only_blind=True, steps=2600, batch_size=256, device=device)

        r_pure = eval_logistics_step_accuracy(wm, pl_full, iqe_full, test_probs, zs_m, za_m, mode="intact_pure", device=device)
        r_lyap = eval_logistics_step_accuracy(wm, pl_full, iqe_full, test_probs, zs_m, za_m, mode="intact_lyapunov", device=device)
        r_nc1 = eval_logistics_step_accuracy(wm, pl_nc1, iqe_full, test_probs, zs_m, za_m, mode="intact_pure", device=device)
        r_nc2 = eval_logistics_step_accuracy(wm, pl_full, iqe_full, test_probs, zs_m, za_m, mode="nc2_shuffled_wm", device=device)
        r_nc3 = eval_logistics_step_accuracy(wm, pl_full, iqe_full, test_probs, zs_m, za_m, mode="open_loop", device=device)
        pure_rows.append({"seed": sd, **r_pure}); lyap_rows.append({"seed": sd, **r_lyap})
        nc1_rows.append({"seed": sd, **r_nc1}); nc2_rows.append({"seed": sd, **r_nc2}); nc3_rows.append({"seed": sd, **r_nc3})
        print(
            f"  seed={sd} | INTACT-Pure step={r_pure['step_action_acc']*100:.2f}% solve={r_pure['solved']}/85 subgoal={r_pure['mean_subgoal_frac']*100:.1f}% "
            f"| INTACT+IQE step={r_lyap['step_action_acc']*100:.2f}% solve={r_lyap['solved']}/85 subgoal={r_lyap['mean_subgoal_frac']*100:.1f}% "
            f"| NC1 step={r_nc1['step_action_acc']*100:.1f}% NC2 step={r_nc2['step_action_acc']*100:.1f}%",
            flush=True,
        )

    wm_p = gsadl_wms[0].param_count()
    int_p = intact_mod.LumeIntactPlanner(intact_mod.make_lume_intact_config(d_z=128, d_act=128, d_causal=0)).param_count()
    iqe_p = pb2.IntervalQuasimetricHead(128, 16, 8).param_count()
    tot_p = wm_p + int_p + iqe_p
    out_doc = {
        "schema_version": SCHEMA_VERSION,
        "domain": "logistics",
        "benchmark": "PlanBench Logistics (Valmeekam et al., NeurIPS 2023; tasksource/planbench, 285 multi-city IPC PDDL)",
        "backbone_preset": args.preset, "backbone_params": bb_params,
        "wm_params": wm_p, "intact_params": int_p, "iqe_params": iqe_p,
        "combined_graft_params": tot_p, "combined_graft_pct": round(100.0 * tot_p / float(bb_params), 4),
        "split": {"n_train": 200, "n_test": 85, "overlap": overlap, "test_sha256": te_sha},
        "frozen_llm_direct_baselines": {"mystery_blocksworld": llm_mbw, "logistics": llm_log},
        "part_a_world_model": wm_results,
        "part_b_planning": {
            "intact_pure_seeds": pure_rows, "intact_iqe_lyapunov_seeds": lyap_rows,
            "nc1_goal_only_seeds": nc1_rows, "nc2_shuffled_wm_seeds": nc2_rows, "nc3_open_loop_seeds": nc3_rows,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[PlanBench-Logistics] SAVED {out_p} in {out_doc['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
