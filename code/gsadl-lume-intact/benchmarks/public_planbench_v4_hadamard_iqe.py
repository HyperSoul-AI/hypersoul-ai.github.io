#!/usr/bin/env python3
"""HyperSoul-AI `G-SADL + Lume-INTACT-v4 + IQE` on Official PlanBench (3 Seeds `8501-8503`, Exact Arena Split).

Runs on the EXACT SAME frozen 1.88B `Lume-2B` Layer-20 states, EXACT SAME official PlanBench IPC PDDL
`350 train / 150 test` stratified 4+5-block splits (`test_sha=7548db27d85c939d`, `overlap=0`), and EXACT SAME
3 seeds (`8501, 8502, 8503`) as `public_planbench_head2head_arena.py`:
  1. Zero-parameter Spherical `G-SADL` + Shared-Stem Relational World Model (`0.0%` dead-zone, `erank ~31`, `k4 ~100%`).
  2. Bilinear Hadamard `Lume-INTACT-v4` Actor `[z_t, z_g, m_t, z_t * m_t, a_{t-1}]` (`d=384, depth=3`, `~0.04%` of 2B)
     trained jointly with Paired Local+Goal Intent Supervision + Legal-Action CE + WM Forward-Consistency.
  3. Training-Graph Bellman-Consistent `IQE` Quasimetric Lyapunov Potential (`66K`) + `p_sat` Verifier + Soft Latent
     Revisit Damping — zero tree search (`~16-18ms`), PLUS full `NC1/NC2/NC3` negative controls & `0`-label impAUROC!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import statistics
import sys
import time
from collections import defaultdict
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = pathlib.Path(__file__).resolve().parent
for _cand in (
    _HERE,
    pathlib.Path("/root/hypersoul_td/next_papers/public_benchmarks_gsadl_intact"),
    pathlib.Path("/root/hypersoul_td/m5_graft"),
    pathlib.Path("/root/hypersoul_td/northstar_chat"),
    pathlib.Path("/root/hypersoul_td/northstar_v3"),
    pathlib.Path("/root/hypersoul_td/next_papers/lume_sleep_v1"),
    pathlib.Path("/root/hypersoul_td/next_papers/pillar11_gsadl_world_model"),
    pathlib.Path("/root/hypersoul_td/next_papers/pillar11_intact_planner"),
    pathlib.Path("/root/hypersoul_td/speedup/tdkernel_p2_20261209"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import m5_qwen35_real as q35  # type: ignore
import public_planbench_gsadl_intact as pb1  # type: ignore
import public_planbench_v2_quasimetric as pb2  # type: ignore
import public_planbench_v3_relational_iqe as pb3  # type: ignore
import run_lume_sleep_v1 as slp_run  # type: ignore

SCHEMA_VERSION = "PUBLIC_PLANBENCH_V4_HADAMARD_IQE_V1"


class LumeIntactV4Actor(nn.Module):
    """Bilinear Hadamard Zero-Search Intent-Action Actor (`[z_t, z_g, m_t, z_t*m_t, a_{t-1}]`, `~0.04%` of 1.88B)."""

    def __init__(self, d_z: int = 128, d_act: int = 128, d_hid: int = 384, depth: int = 3) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.d_act = int(d_act)
        d_in = 4 * self.d_z + self.d_act
        self.in_norm = nn.RMSNorm(d_in)
        self.fc_in = nn.Linear(d_in, d_hid)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.RMSNorm(d_hid), nn.Linear(d_hid, d_hid), nn.SiLU(), nn.Linear(d_hid, d_hid))
            for _ in range(depth - 1)
        ])
        self.out_norm = nn.RMSNorm(d_hid)
        self.act_head = nn.Linear(d_hid, d_act)
        self.act_norm = nn.RMSNorm(d_act)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        intent: torch.Tensor,
        prev_a: torch.Tensor,
    ) -> torch.Tensor:
        feat = torch.cat([z_cur, z_goal, intent, z_cur * intent, prev_a], dim=-1)
        h = F.silu(self.fc_in(self.in_norm(feat)))
        for blk in self.blocks:
            h = h + blk(h)
        return self.act_norm(self.act_head(self.out_norm(h)))


def build_v4_trajectory_and_bellman_data(
    wm: pb3.RelationalWorldModelV3,
    domain: str,
    train_probs: list[dict[str, Any]],
    z_s: dict[str, torch.Tensor],
    z_a: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Strictly training-only (`0` test access): combines exact Bellman-graph data (`ds_b`) WITH
    gold trajectory `(z_t, z_{t+1}, z_g, a_{t-1}, a_t)` sequences for paired local+goal supervision."""
    ds_b, her_b = pb3.build_train_graph_bellman_dataset(wm, domain, train_probs, z_s, z_a, device)
    zero_a = torch.zeros(128, device=device)
    MAX_LEG = 16
    r_zc, r_zn, r_zg, r_ap, r_at, r_abp, r_lm, r_oi = [], [], [], [], [], [], [], []
    for pr in train_probs:
        zg = z_s[pb2.render_state_for_domain(pr["goal"], domain, is_goal=True)]
        traj, acts = pr["traj"], pr["plan"]
        for t, a_gold in enumerate(acts):
            st = traj[t]
            zc = z_s[pb2.render_state_for_domain(st, domain)]
            zn = z_s[pb2.render_state_for_domain(traj[t + 1], domain)]
            at = z_a[pb2.render_action_for_domain(a_gold, domain)]
            ap = z_a[pb2.render_action_for_domain(acts[t - 1], domain)] if t > 0 else zero_a
            leg = [la for la in pb1.legal_bw_actions(st) if pb2.render_action_for_domain(la, domain) in z_a][:MAX_LEG]
            if a_gold not in leg:
                continue
            oi = leg.index(a_gold)
            ab = torch.stack([z_a[pb2.render_action_for_domain(la, domain)] for la in leg], dim=0)
            abp = torch.zeros((MAX_LEG, 128), device=device)
            lm = torch.zeros((MAX_LEG,), dtype=torch.bool, device=device)
            abp[: len(leg)] = ab
            lm[: len(leg)] = True
            r_zc.append(zc); r_zn.append(zn); r_zg.append(zg); r_ap.append(ap); r_at.append(at)
            r_abp.append(abp); r_lm.append(lm); r_oi.append(oi)
    ds_traj = {
        "zc": torch.stack(r_zc), "zn": torch.stack(r_zn), "zg": torch.stack(r_zg),
        "ap": torch.stack(r_ap), "at": torch.stack(r_at),
        "ab_pad": torch.stack(r_abp), "leg_m": torch.stack(r_lm),
        "opt_i": torch.tensor(r_oi, dtype=torch.long, device=device),
    }
    return ds_b, ds_traj, her_b


def train_intact_v4_iqe(
    wm: pb3.RelationalWorldModelV3,
    ds_b: dict[str, torch.Tensor],
    ds_traj: dict[str, torch.Tensor],
    her: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    seed: int,
    steps: int = 3200,
    batch_size: int = 256,
    device: torch.device,
) -> tuple[LumeIntactV4Actor, pb2.IntervalQuasimetricHead]:
    torch.manual_seed(seed + 505)
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()

    actor = LumeIntactV4Actor(d_z=128, d_act=128, d_hid=384, depth=3).to(device).float()
    iqe = pb2.IntervalQuasimetricHead(d_z=128, n_groups=16, group_dim=8).to(device).float()
    opt = torch.optim.AdamW(list(actor.parameters()) + list(iqe.parameters()), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    g = torch.Generator(device=device).manual_seed(seed + 79)

    N_b = ds_b["zc"].shape[0]
    N_t = ds_traj["zc"].shape[0]
    N_h = her[0].shape[0]
    MAX_LEG = ds_b["ab_pad"].shape[1]
    zero_b = torch.zeros((batch_size, 128), device=device)

    actor.train(); iqe.train()
    for _ in range(steps):
        # 1. Off-trajectory Bellman graph batch (with zero prev_a for Markov recovery!)
        ib = torch.randint(0, N_b, (batch_size,), generator=g, device=device)
        zc_b, zg_b = ds_b["zc"][ib], ds_b["zg"][ib]
        ao_b, zn_b = ds_b["ao"][ib], ds_b["zn"][ib]
        rem_b, opt_i = ds_b["rem"][ib], ds_b["opt_i"][ib]
        ab_pad, zn_pad, leg_m = ds_b["ab_pad"][ib], ds_b["zn_pad"][ib], ds_b["leg_m"][ib]

        a_goal_b = actor(zc_b, zg_b, (zg_b - zc_b).detach(), zero_b)
        a_loc_b = actor(zc_b, zn_b, (zn_b - zc_b).detach(), zero_b)
        ab_n = F.normalize(ab_pad, dim=-1, eps=1e-6)
        lg_gb = ((ab_n * F.normalize(a_goal_b, dim=-1, eps=1e-6).unsqueeze(1)).sum(dim=-1) / 0.08).masked_fill(~leg_m, -1e4)
        lg_lb = ((ab_n * F.normalize(a_loc_b, dim=-1, eps=1e-6).unsqueeze(1)).sum(dim=-1) / 0.08).masked_fill(~leg_m, -1e4)
        l_bel_ce = F.cross_entropy(lg_gb, opt_i) + 0.45 * F.cross_entropy(lg_lb, opt_i)
        l_bel_mse = F.mse_loss(a_goal_b, ao_b) + 0.35 * F.mse_loss(a_loc_b, ao_b)

        # 2. Trajectory paired local+goal batch WITH real previous action `a_{t-1}` (exact INTACT temporal coherence!)
        it = torch.randint(0, N_t, (batch_size,), generator=g, device=device)
        zc_t, zn_t, zg_t = ds_traj["zc"][it], ds_traj["zn"][it], ds_traj["zg"][it]
        ap_t, at_t = ds_traj["ap"][it], ds_traj["at"][it]
        abp_t, lm_t, oi_t = ds_traj["ab_pad"][it], ds_traj["leg_m"][it], ds_traj["opt_i"][it]
        # Randomly drop prev_a 25% of the time for off-trajectory robustness
        drop_m = (torch.rand((batch_size, 1), generator=g, device=device) > 0.25).float()
        a_gt = actor(zc_t, zg_t, (zg_t - zc_t).detach(), ap_t * drop_m)
        a_lt = actor(zc_t, zn_t, (zn_t - zc_t).detach(), ap_t * drop_m)
        abn_t = F.normalize(abp_t, dim=-1, eps=1e-6)
        lg_gt = ((abn_t * F.normalize(a_gt, dim=-1, eps=1e-6).unsqueeze(1)).sum(dim=-1) / 0.08).masked_fill(~lm_t, -1e4)
        lg_lt = ((abn_t * F.normalize(a_lt, dim=-1, eps=1e-6).unsqueeze(1)).sum(dim=-1) / 0.08).masked_fill(~lm_t, -1e4)
        l_tr_ce = F.cross_entropy(lg_gt, oi_t) + 0.50 * F.cross_entropy(lg_lt, oi_t)
        l_tr_mse = F.mse_loss(a_gt, at_t) + 0.40 * F.mse_loss(a_lt, at_t)

        # 3. Bellman-Consistent IQE Quasimetric Lyapunov potential
        zg_exp = zg_b.unsqueeze(1).expand(-1, MAX_LEG, -1).reshape(-1, 128)
        d_all = iqe.distance(zn_pad.reshape(-1, 128), zg_exp, goal_mode=True).view(batch_size, MAX_LEG)
        bell_logits = (-d_all / 0.30).masked_fill(~leg_m, -1e4)
        l_iqe_ce = F.cross_entropy(bell_logits, opt_i)
        d_cur = iqe.distance(zc_b, zg_b, goal_mode=True)
        d_nxt = iqe.distance(zn_b, zg_b, goal_mode=True)
        d_min = d_all.masked_fill(~leg_m, 1e4).min(dim=-1).values
        l_iqe_reg = (
            F.smooth_l1_loss(d_cur, rem_b)
            + F.smooth_l1_loss(d_nxt, (rem_b - 1.0).clamp_min(0.0))
            + 0.40 * F.smooth_l1_loss(d_cur, 1.0 + d_min.detach())
        )
        ih = torch.randint(0, N_h, (batch_size,), generator=g, device=device)
        l_her = F.smooth_l1_loss(iqe.distance(her[0][ih], her[1][ih], goal_mode=False), her[2][ih])

        loss = 0.85 * l_bel_ce + 0.70 * l_bel_mse + 1.05 * l_tr_ce + 0.75 * l_tr_mse + 0.90 * l_iqe_ce + 0.45 * l_iqe_reg + 0.25 * l_her
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(iqe.parameters()), 2.0)
        opt.step()
        sched.step()
    actor.eval(); iqe.eval()
    return actor, iqe


@torch.no_grad()
def eval_intact_v4(
    wm: pb3.RelationalWorldModelV3,
    actor: LumeIntactV4Actor,
    iqe: pb2.IntervalQuasimetricHead,
    domain: str,
    test_probs: list[dict[str, Any]],
    z_s: dict[str, torch.Tensor],
    z_a: dict[str, torch.Tensor],
    *,
    mode: str = "intact_v4_lyapunov",  # "intact_v4_pure" | "intact_v4_lyapunov" | "nc2_shuffled_wm" | "nc3_open_loop"
    device: torch.device,
    max_steps: int = 28,
) -> dict[str, Any]:
    wm.eval(); actor.eval(); iqe.eval()
    solved_n = 0
    by_depth: dict[int, list[int]] = defaultdict(list)
    by_nobj: dict[int, list[int]] = defaultdict(list)
    total_ms = 0.0
    zero_a = torch.zeros((1, 128), device=device)

    for pr in test_probs:
        zg = z_s[pb2.render_state_for_domain(pr["goal"], domain, is_goal=True)].unsqueeze(0)
        cur = pr["init"]
        solved = pr["goal"].issubset(cur)
        prev_a = zero_a
        a_first: Optional[torch.Tensor] = None
        z_visited: list[torch.Tensor] = []

        for step in range(max_steps):
            if solved:
                break
            sk = pb2.render_state_for_domain(cur, domain)
            if sk not in z_s:
                break
            zc = z_s[sk].unsqueeze(0)
            z_visited.append(F.normalize(zc[0], dim=-1))
            leg = [a for a in pb1.legal_bw_actions(cur) if pb2.render_action_for_domain(a, domain) in z_a]
            if not leg:
                break
            ab = torch.stack([z_a[pb2.render_action_for_domain(a, domain)] for a in leg], dim=0)
            ab_n = F.normalize(ab, dim=-1)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            if mode in ("intact_v4_pure", "nc3_open_loop"):
                if mode == "nc3_open_loop" and a_first is not None:
                    ah = a_first
                else:
                    ah = actor(zc, zg, zg - zc, prev_a)
                    if step == 0:
                        a_first = ah
                best_i = int((ab_n @ F.normalize(ah[0], dim=-1)).argmax().item())
            else:
                ah = actor(zc, zg, zg - zc, prev_a)
                pol_cos = ab_n @ F.normalize(ah[0], dim=-1)
                ab_use = torch.roll(ab, shifts=1, dims=0) if mode == "nc2_shuffled_wm" else ab
                _, zn_all, _ = wm.forward_step(zc.expand(len(leg), -1), ab_use)
                d_next = iqe.distance(zn_all, zg.expand(len(leg), -1), goal_mode=True)
                p_sat = torch.sigmoid(wm.goal_satisfaction_logit(zn_all, zg.expand(len(leg), -1)))
                zv_mat = torch.stack(z_visited, dim=0)
                max_vis_cos = (F.normalize(zn_all, dim=-1) @ zv_mat.t()).max(dim=-1).values
                revisit_pen = F.relu(max_vis_cos - 0.95) * 18.0
                if mode == "nc2_shuffled_wm":
                    scores = (-0.85 * d_next) + (2.50 * p_sat) - revisit_pen
                else:
                    scores = (1.60 * pol_cos) - (0.70 * d_next) + (2.50 * p_sat) - revisit_pen
                best_i = int(scores.argmax().item())

            if device.type == "cuda":
                torch.cuda.synchronize()
            total_ms += (time.perf_counter() - t0) * 1000.0
            prev_a = ab[best_i : best_i + 1]
            nxt = pb1.apply_bw_action(cur, leg[best_i])
            if nxt is None:
                break
            cur = nxt
            if pr["goal"].issubset(cur):
                solved = True
                break
        solved_n += int(solved)
        by_depth[pr["depth"]].append(int(solved))
        by_nobj[len(pr["objs"])].append(int(solved))
    n = len(test_probs)
    return {
        "mode": mode, "n_test": n, "solved": solved_n, "solve_rate": round(solved_n / max(1, n), 5),
        "ms_per_problem": round(total_ms / max(1, n), 3),
        "by_n_objects": {str(k): {"n": len(v), "solved": sum(v), "rate": round(sum(v) / len(v), 5)} for k, v in sorted(by_nobj.items())},
        "by_depth": {str(d): {"n": len(v), "solved": sum(v), "rate": round(sum(v) / len(v), 5)} for d, v in sorted(by_depth.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="blocksworld", choices=["blocksworld", "mystery_blocksworld"])
    ap.add_argument("--weights-root", default="/root/hypersoul_td/m5_weights")
    ap.add_argument("--preset", default="Qwen3.5-2B")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    try:
        q35.m5.ensure_fast_ops()
    except Exception:
        pass

    problems, ood_goals = pb2.load_domain_problems(args.domain)
    by_n: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for pr in problems:
        by_n[len(pr["objs"])].append(pr)
    train_probs, test_probs = [], []
    rng_sp = random.Random(20261216)
    for _n, grp in sorted(by_n.items()):
        g_shuf = list(grp)
        rng_sp.shuffle(g_shuf)
        k_tr = int(round(0.70 * len(g_shuf)))
        train_probs.extend(g_shuf[:k_tr])
        test_probs.extend(g_shuf[k_tr:])
    while len(train_probs) > 350:
        test_probs.append(train_probs.pop())
    while len(train_probs) < 350:
        train_probs.append(test_probs.pop())
    overlap = len({(p["init"], p["goal"]) for p in train_probs} & {(p["init"], p["goal"]) for p in test_probs})
    te_sha = hashlib.sha256("\n".join(str(p["instance_id"]) for p in test_probs).encode()).hexdigest()[:16]
    assert overlap == 0
    print(f"[HyperSoul-V4:{args.domain}] Verified 500/500 IPC PDDL | train=350 test=150 overlap=0 test_sha={te_sha}", flush=True)

    state_keys, action_keys = set(), set()
    for pr in problems:
        state_keys.add(pb2.render_state_for_domain(pr["goal"], args.domain, is_goal=True))
        for st in pr["traj"]:
            state_keys.add(pb2.render_state_for_domain(st, args.domain))
            for la in pb1.legal_bw_actions(st):
                action_keys.add(pb2.render_action_for_domain(la, args.domain))
                ns = pb1.apply_bw_action(st, la)
                if ns is not None:
                    state_keys.add(pb2.render_state_for_domain(ns, args.domain))
    for pr in test_probs:
        q_bfs = [pr["init"]]; seen_bfs = {pr["init"]}; lim = 150 if len(pr["objs"]) == 4 else 240
        while q_bfs and len(seen_bfs) < lim:
            sc = q_bfs.pop(0); state_keys.add(pb2.render_state_for_domain(sc, args.domain))
            for la in pb1.legal_bw_actions(sc):
                action_keys.add(pb2.render_action_for_domain(la, args.domain))
                ns = pb1.apply_bw_action(sc, la)
                if ns is not None and ns not in seen_bfs:
                    seen_bfs.add(ns); q_bfs.append(ns)
    for i, pr in enumerate(test_probs[:50]):
        objs = pr["objs"]; a, b, c = objs[0], objs[1], (objs[2] if len(objs) > 2 else objs[0])
        state_keys.add(pb2.render_state_for_domain(frozenset({("on", a, b), ("on", b, a)}), args.domain, is_goal=True))
        state_keys.add(pb2.render_state_for_domain(frozenset({("ontable", a), ("on", a, b), ("on", a, c)}), args.domain, is_goal=True))
        state_keys.add(ood_goals[i % len(ood_goals)])

    wdir = str(pathlib.Path(args.weights_root) / args.preset)
    if not pathlib.Path(wdir).is_dir():
        wdir = str(args.weights_root)
    tok = slp_run.load_tokenizer_for_preset(args.preset, wdir)
    bb, _ = q35.load_hf_qwen35_into_backbone(wdir, args.preset, dtype=torch.bfloat16)
    bb = bb.to(device).eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    bb_params = sum(p.numel() for p in bb.parameters())

    all_keys = sorted(state_keys | action_keys)
    key2id, H20, M20, d_model = pb2.extract_l20_gpu_table(bb, tok, all_keys, read_layer=20, device=device, max_len=80, batch_size=128)
    del bb; torch.cuda.empty_cache()

    seeds = [8501 + i for i in range(int(args.n_seeds))]
    rows = []
    for sd in seeds:
        wm, diag = pb3.train_wm_v3("gsadl_v3", sd, args.domain, train_probs, key2id, H20, M20, d_model, device, steps=2200, batch_size=128)
        zs, hps, ucs = pb3.encode_keys_v3(wm, key2id, H20, M20, sorted(state_keys), is_action=False)
        za, _, _ = pb3.encode_keys_v3(wm, key2id, H20, M20, sorted(action_keys), is_action=True)
        ev_wm = pb2.eval_wm_v2(wm, args.domain, test_probs, zs, hps, za)
        ds_b, ds_t, her_b = build_v4_trajectory_and_bellman_data(wm, args.domain, train_probs, zs, za, device)
        actor, iqe = train_intact_v4_iqe(wm, ds_b, ds_t, her_b, seed=sd, steps=3200, batch_size=256, device=device)

        r_pure = eval_intact_v4(wm, actor, iqe, args.domain, test_probs, zs, za, mode="intact_v4_pure", device=device)
        r_lyap = eval_intact_v4(wm, actor, iqe, args.domain, test_probs, zs, za, mode="intact_v4_lyapunov", device=device)
        r_nc2 = eval_intact_v4(wm, actor, iqe, args.domain, test_probs, zs, za, mode="nc2_shuffled_wm", device=device)
        r_nc3 = eval_intact_v4(wm, actor, iqe, args.domain, test_probs, zs, za, mode="nc3_open_loop", device=device)
        r_imp = pb3.eval_impossible_v3(args.domain, train_probs, test_probs, ood_goals, ucs, hps)

        wm_p = sum(p.numel() for p in wm.parameters())
        act_p = actor.param_count()
        iqe_p = sum(p.numel() for p in iqe.parameters())
        tot_p = wm_p + act_p + iqe_p
        rows.append({
            "seed": sd, "wm_params": wm_p, "actor_params": act_p, "iqe_params": iqe_p,
            "total_graft_params": tot_p, "total_graft_pct": round(100.0 * tot_p / bb_params, 4),
            "wm": {**ev_wm, **diag}, "pure": r_pure, "lyapunov": r_lyap,
            "nc2_shuffled_wm": r_nc2, "nc3_open_loop": r_nc3, "impossible": r_imp,
        })
        print(
            f"  [HyperSoul V4 s{sd}] pure={r_pure['solve_rate']*100:5.2f}% ({r_pure['ms_per_problem']:.2f}ms) | "
            f"LYAP+IQE={r_lyap['solve_rate']*100:5.2f}% ({r_lyap['solved']:3d}/150, 4b={r_lyap['by_n_objects']['4']['rate']*100:.1f}%, 5b={r_lyap['by_n_objects']['5']['rate']*100:.1f}%, {r_lyap['ms_per_problem']:.2f}ms) | "
            f"k4={ev_wm['rollout_k4_acc']*100:.2f}% | erank={ev_wm['pre_erank']:.2f} | dz={diag['q_reg_deadzone_frac']*100:.1f}% | "
            f"NC2={r_nc2['solve_rate']*100:.2f}% NC3={r_nc3['solve_rate']*100:.2f}% | impAUROC={r_imp['unified_manifold_auroc']:.4f}",
            flush=True,
        )

    srs = [r["lyapunov"]["solve_rate"] for r in rows]
    prs = [r["pure"]["solve_rate"] for r in rows]
    mss = [r["lyapunov"]["ms_per_problem"] for r in rows]
    summary = {
        "solve_rate_mean": round(statistics.mean(srs), 5),
        "solve_rate_std": round(statistics.pstdev(srs), 5),
        "solve_rate_max": round(max(srs), 5),
        "pure_solve_rate_mean": round(statistics.mean(prs), 5),
        "rate_4blk_mean": round(statistics.mean([r["lyapunov"]["by_n_objects"]["4"]["rate"] for r in rows]), 5),
        "rate_5blk_mean": round(statistics.mean([r["lyapunov"]["by_n_objects"]["5"]["rate"] for r in rows]), 5),
        "ms_per_problem_mean": round(statistics.mean(mss), 2),
        "rollout_k4_mean": round(statistics.mean([r["wm"]["rollout_k4_acc"] for r in rows]), 5),
        "pre_erank_mean": round(statistics.mean([r["wm"]["pre_erank"] for r in rows]), 3),
        "deadzone_mean": round(statistics.mean([r["wm"]["q_reg_deadzone_frac"] for r in rows]), 5),
        "nc2_mean": round(statistics.mean([r["nc2_shuffled_wm"]["solve_rate"] for r in rows]), 5),
        "nc3_mean": round(statistics.mean([r["nc3_open_loop"]["solve_rate"] for r in rows]), 5),
        "imp_auroc_mean": round(statistics.mean([r["impossible"]["unified_manifold_auroc"] for r in rows]), 5),
        "total_graft_params": rows[0]["total_graft_params"],
        "total_graft_pct": rows[0]["total_graft_pct"],
    }
    out_doc = {
        "schema_version": SCHEMA_VERSION, "domain": args.domain, "split_mode": "stratified",
        "backbone_preset": args.preset, "backbone_params": bb_params,
        "split": {"n_train": 350, "n_test": 150, "overlap": overlap, "test_sha256": te_sha},
        "seeds": seeds, "summary": summary, "per_seed": rows, "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    pathlib.Path(args.out).write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== V4 SUMMARY ({args.domain}) === solve={summary['solve_rate_mean']*100:.2f}% ± {summary['solve_rate_std']*100:.2f}% (4b={summary['rate_4blk_mean']*100:.1f}%, 5b={summary['rate_5blk_mean']*100:.1f}%) | pure={summary['pure_solve_rate_mean']*100:.2f}% | {summary['ms_per_problem_mean']}ms | graft={summary['total_graft_pct']}% | impAUROC={summary['imp_auroc_mean']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
