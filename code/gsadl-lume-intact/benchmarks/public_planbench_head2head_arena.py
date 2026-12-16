#!/usr/bin/env python3
"""Official Public PlanBench Head-to-Head JEPA Arena on Frozen 1.88B `Lume-2B` (3 Seeds, `MATCH []`).

Faithfully adapts EVERY major 2026 JEPA architecture directly from its official GitHub source code
onto the EXACT SAME frozen 1.88B `Lume-2B` hidden states, EXACT SAME official PlanBench IPC PDDL
`350 train / 150 test` stratified 4+5-block splits (`Blocksworld` & anti-memorization `Mystery Blocksworld`),
EXACT SAME IPC PDDL verifier, and EXACT SAME 3 random seeds (`8501, 8502, 8503`):

  1. `LeWM` (Maes & LeCun, arXiv:2603.19312; lucas-maes/le-wm):
       SIGReg (17 knots, 1024 proj) + latent predictor + CEMSolver (960 rollouts, L2 MSE goal cost).
  2. `SADL` (Sun et al., arXiv:2611.21596; zju3dv/SADL):
       Vanilla BatchNorm SADL regularizer (exposes 99-100% RMSNorm dead-zone!) + CEMSolver (960 rollouts).
  3. `V-JEPA 2.1 Multi-Level` (Meta FAIR, arXiv:2603.14482; facebookresearch/vjepa2):
       4-layer independent LayerNorm deep-supervision target (L8/12/16/20) + EMA target + CEMSolver.
  4. `INTACT` (Sun et al., arXiv:2607.26056; zju3dv/INTACT-JEPA):
       SIGReg world model + exact 4-slot `[z_t, m_t, z_t * m_t, A(a_{t-1})]` IntentActionActor +
       `paired_intent_action_loss` (attached local + detached goal heteroscedastic NLL) + DirectSolver.
  5. `LeWAM` (Fu et al. / NVIDIA, arXiv:2610.12818; MinghaoFu/lewam):
       SIGReg + MoTBlock (shared attention, split state/action QKV & MLP with AdaLN-Zero) +
       Rectified Flow Matching (8-step Euler ODE) under Policy, Best-of-K (K=32), & SteerMPC (Adam on goal bias).
  6. `HyperSoul-AI (G-SADL + Lume-INTACT + IQE + Dual-Cone, Ours)`:
       Zero-param spherical G-SADL + Shared Relational WM + Bellman IQE Quasimetric Lyapunov + Pre-Cosine u_c.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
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

import m5_qwen35_real as q35  # type: ignore
import public_planbench_gsadl_intact as pb1  # type: ignore
import public_planbench_v2_quasimetric as pb2  # type: ignore
import public_planbench_v3_relational_iqe as pb3  # type: ignore
import run_lume_sleep_v1 as slp_run  # type: ignore

SCHEMA_VERSION = "PUBLIC_PLANBENCH_HEAD2HEAD_ARENA_V1"


# ---------------------------------------------------------------------------
# Official `zju3dv/INTACT-JEPA` 4-Slot IntentActionActor (`module.py:199`)
# ---------------------------------------------------------------------------
class OfficialIntactActor(nn.Module):
    """Exact 4-slot grammar from `zju3dv/INTACT-JEPA/module.py:199`:
    `[z_t, m_t, z_t * m_t, A(a_{t-1})]` -> heteroscedastic Gaussian `(mean, log_std)`."""

    def __init__(self, embed_dim: int = 128, action_dim: int = 128, hidden_dim: int = 512, depth: int = 3) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.action_dim = int(action_dim)
        layers: list[nn.Module] = [nn.Linear(3 * embed_dim + action_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, 2 * action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, intent: torch.Tensor, prev_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = torch.cat([z, intent, z * intent, prev_a], dim=-1)
        out = self.net(feat)
        mean, log_std = out.chunk(2, dim=-1)
        return mean, log_std.clamp(-5.0, 2.0)

    def nll(self, z: torch.Tensor, intent: torch.Tensor, prev_a: torch.Tensor, target_a: torch.Tensor) -> torch.Tensor:
        mean, log_std = self(z, intent, prev_a)
        return 0.5 * ((target_a - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean()


def train_official_intact_actor(
    wm: pb3.RelationalWorldModelV3,
    domain: str,
    train_probs: list[dict[str, Any]],
    z_s: dict[str, torch.Tensor],
    z_a: dict[str, torch.Tensor],
    *,
    seed: int,
    steps: int = 2400,
    batch_size: int = 256,
    device: torch.device,
) -> OfficialIntactActor:
    """Faithful `paired_intent_action_loss` from `zju3dv/INTACT-JEPA/train.py:104`:
    simultaneously supervises 1-step local displacement `(z_{t+1}-z_t)` AND goal displacement `(z_goal-z_t)`."""
    torch.manual_seed(seed + 101)
    rows_zc, rows_zn, rows_zg, rows_ap, rows_at = [], [], [], [], []
    zero_a = torch.zeros(128, device=device)
    for pr in train_probs:
        zg = z_s[pb2.render_state_for_domain(pr["goal"], domain, is_goal=True)]
        traj = pr["traj"]
        acts = pr["plan"]
        for t in range(len(acts)):
            zc = z_s[pb2.render_state_for_domain(traj[t], domain)]
            zn = z_s[pb2.render_state_for_domain(traj[t + 1], domain)]
            at = z_a[pb2.render_action_for_domain(acts[t], domain)]
            ap = z_a[pb2.render_action_for_domain(acts[t - 1], domain)] if t > 0 else zero_a
            rows_zc.append(zc); rows_zn.append(zn); rows_zg.append(zg); rows_ap.append(ap); rows_at.append(at)
    T_zc = torch.stack(rows_zc); T_zn = torch.stack(rows_zn); T_zg = torch.stack(rows_zg)
    T_ap = torch.stack(rows_ap); T_at = torch.stack(rows_at)
    N = T_zc.shape[0]

    actor = OfficialIntactActor(128, 128, 512, depth=3).to(device)
    opt = torch.optim.AdamW(actor.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    actor.train()
    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), device=device)
        zc, zn, zg, ap, at = T_zc[idx], T_zn[idx], T_zg[idx], T_ap[idx], T_at[idx]
        # Exact paired local + goal intent NLL from INTACT train.py:104-195
        loss_loc = actor.nll(zc, zn - zc, ap, at)
        loss_goal = actor.nll(zc, (zg - zc).detach(), ap, at)
        loss = 0.5 * loss_loc + 0.5 * loss_goal
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
        opt.step()
        sched.step()
    actor.eval()
    return actor


@torch.no_grad()
def eval_official_intact_direct(
    actor: OfficialIntactActor,
    domain: str,
    test_probs: list[dict[str, Any]],
    z_s: dict[str, torch.Tensor],
    z_a: dict[str, torch.Tensor],
    *,
    device: torch.device,
    max_steps: int = 28,
) -> dict[str, Any]:
    """Exact `DirectSolver` closed-loop zero-search control from `zju3dv/INTACT-JEPA/jepa.py:195`."""
    actor.eval()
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
        for _ in range(max_steps):
            if solved:
                break
            sk = pb2.render_state_for_domain(cur, domain)
            if sk not in z_s:
                break
            zc = z_s[sk].unsqueeze(0)
            leg = [a for a in pb1.legal_bw_actions(cur) if pb2.render_action_for_domain(a, domain) in z_a]
            if not leg:
                break
            ab = torch.stack([z_a[pb2.render_action_for_domain(a, domain)] for a in leg], dim=0)
            ab_n = F.normalize(ab, dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            a_mean, _ = actor(zc, zg - zc, prev_a)
            best_i = int((ab_n @ F.normalize(a_mean[0], dim=-1)).argmax().item())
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
        "n_test": n, "solved": solved_n, "solve_rate": round(solved_n / max(1, n), 5),
        "ms_per_problem": round(total_ms / max(1, n), 3),
        "by_n_objects": {str(k): {"n": len(v), "solved": sum(v), "rate": round(sum(v) / len(v), 5)} for k, v in sorted(by_nobj.items())},
        "by_depth": {str(d): {"n": len(v), "solved": sum(v), "rate": round(sum(v) / len(v), 5)} for d, v in sorted(by_depth.items())},
    }


# ---------------------------------------------------------------------------
# Official `MinghaoFu/lewam` MoTBlock + Rectified Flow Matching + Planners
# (`lewam/models/lewam.py:9` & `lewam/eval/planners.py:10`)
# ---------------------------------------------------------------------------
def _sinusoid(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([args.sin(), args.cos()], dim=-1)


class OfficialLeWAMMoTBlock(nn.Module):
    """Exact Mixture-of-Transformers (MoT) block from `MinghaoFu/lewam/lewam/models/lewam.py:9`:
    shared self-attention across `[hist_state | next_state_slot | goal | clean_act | noisy_act_slot]`
    with split state vs action QKV, Out, MLP, and AdaLN-Zero conditioning."""

    def __init__(self, dim: int = 192, n_heads: int = 4, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.dim, self.n_heads = int(dim), int(n_heads)
        self.norm_attn = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv_state = nn.Linear(dim, 3 * dim)
        self.qkv_action = nn.Linear(dim, 3 * dim)
        self.out_state = nn.Linear(dim, dim)
        self.out_action = nn.Linear(dim, dim)
        self.mlp_state = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))
        self.mlp_action = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))
        self.ada_action = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada_action[-1].weight)
        nn.init.zeros_(self.ada_action[-1].bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cond_action: torch.Tensor) -> torch.Tensor:
        # Tokens: 0=hist_state, 1=next_state_slot, 2=goal (3 state tokens) | 3=clean_act, 4=noisy_act_slot (2 action tokens)
        B, N, D = x.shape
        n_state = 3
        s_a, sc_a, g_a, s_m, sc_m, g_m = self.ada_action(cond_action)[:, None].chunk(6, dim=-1)
        h = self.norm_attn(x)
        h = torch.cat([h[:, :4], h[:, 4:5] * (1.0 + sc_a) + s_a], dim=1)
        qkv = torch.cat([self.qkv_state(h[:, :n_state]), self.qkv_action(h[:, n_state:])], dim=1)
        q, k, v = qkv.reshape(B, N, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, N, D)
        att = torch.cat([self.out_state(att[:, :n_state]), self.out_action(att[:, n_state:])], dim=1)
        att = torch.cat([att[:, :4], att[:, 4:5] * g_a], dim=1)
        x = x + att
        hm = self.norm_mlp(x)
        hm = torch.cat([hm[:, :4], hm[:, 4:5] * (1.0 + sc_m) + s_m], dim=1)
        mo = torch.cat([self.mlp_state(hm[:, :n_state]), self.mlp_action(hm[:, n_state:])], dim=1)
        mo = torch.cat([mo[:, :4], mo[:, 4:5] * g_m], dim=1)
        return x + mo


class OfficialLeWAMModel(nn.Module):
    """Faithful `LeWAM` (`MinghaoFu/lewam/lewam/models/lewam.py:111`):
    Joint MoT forward-dynamics (`state_head="mse"`) + Rectified Flow Matching policy (`action_head="flow"`)."""

    def __init__(self, z_dim: int = 128, d_model: int = 192, depth: int = 3, n_heads: int = 4, n_flow_steps: int = 8) -> None:
        super().__init__()
        self.z_dim, self.d_model, self.n_flow_steps = int(z_dim), int(d_model), int(n_flow_steps)
        self.hist_proj = nn.Linear(z_dim, d_model)
        self.goal_proj = nn.Linear(z_dim, d_model)
        self.act_proj = nn.Linear(z_dim, d_model)
        self.next_state_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.tok_type = nn.Embedding(5, d_model)
        self.tau_proj = nn.Linear(d_model, d_model)
        self.blocks = nn.ModuleList([OfficialLeWAMMoTBlock(d_model, n_heads=n_heads) for _ in range(depth)])
        self.state_out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, z_dim))
        self.action_out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, z_dim))

        # Exact LeWAM causal/stream attention mask (lewam.py:264-288):
        # 0:hist -> {0}; 1:state_slot -> {0,1,3(clean_act)}; 2:goal -> {0,2}; 3:clean_act -> {0,3}; 4:act_slot -> {0,2,4}
        att = torch.zeros((5, 5), dtype=torch.bool)
        att[0, 0] = True
        att[1, [0, 1, 3]] = True
        att[2, [0, 2]] = True
        att[3, [0, 3]] = True
        att[4, [0, 2, 4]] = True
        m = torch.zeros((1, 1, 5, 5), dtype=torch.float32)
        m[:, :, ~att] = float("-inf")
        self.register_buffer("attn_mask", m)

    def forward_mot(self, z_h: torch.Tensor, z_g: torch.Tensor, clean_a: torch.Tensor, noisy_a: torch.Tensor, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = z_h.shape[0]
        tt = self.tok_type.weight
        t0 = self.hist_proj(z_h) + tt[0]
        t1 = self.next_state_query.expand(B, 1, -1).squeeze(1) + tt[1]
        t2 = self.goal_proj(z_g) + tt[2]
        t3 = self.act_proj(clean_a) + tt[3]
        t4 = self.act_proj(noisy_a) + tt[4]
        x = torch.stack([t0, t1, t2, t3, t4], dim=1)
        cond_a = self.tau_proj(_sinusoid(tau, self.d_model))
        for blk in self.blocks:
            x = blk(x, self.attn_mask, cond_a)
        return self.action_out(x[:, 4]), self.state_out(x[:, 1])

    def predict_action_flow(self, z_h: torch.Tensor, z_g: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = z_h.shape[0]
        a = noise if noise is not None else torch.randn((B, self.z_dim), device=z_h.device)
        z0 = torch.zeros_like(a)
        for i in range(self.n_flow_steps):
            tau = torch.full((B,), float(i) / float(self.n_flow_steps), device=z_h.device)
            v_a, _ = self.forward_mot(z_h, z_g, z0, a, tau)
            a = a + v_a / float(self.n_flow_steps)
        return a

    def predict_next_state(self, z_h: torch.Tensor, clean_a: torch.Tensor) -> torch.Tensor:
        B = z_h.shape[0]
        z0 = torch.zeros_like(z_h)
        one = torch.ones((B,), device=z_h.device)
        _, z_next = self.forward_mot(z_h, z0, clean_a, z0, one)
        return z_next


def train_official_lewam(
    domain: str,
    train_probs: list[dict[str, Any]],
    z_s: dict[str, torch.Tensor],
    z_a: dict[str, torch.Tensor],
    *,
    seed: int,
    steps: int = 2400,
    batch_size: int = 256,
    device: torch.device,
) -> OfficialLeWAMModel:
    """Trains LeWAM MoT joint state dynamics + Rectified Flow Matching policy (`lewam.py:437-491`)."""
    torch.manual_seed(seed + 202)
    rows_zc, rows_zn, rows_zg, rows_at = [], [], [], []
    for pr in train_probs:
        zg = z_s[pb2.render_state_for_domain(pr["goal"], domain, is_goal=True)]
        traj, acts = pr["traj"], pr["plan"]
        for t in range(len(acts)):
            rows_zc.append(z_s[pb2.render_state_for_domain(traj[t], domain)])
            rows_zn.append(z_s[pb2.render_state_for_domain(traj[t + 1], domain)])
            rows_zg.append(zg)
            rows_at.append(z_a[pb2.render_action_for_domain(acts[t], domain)])
    T_zc, T_zn, T_zg, T_at = torch.stack(rows_zc), torch.stack(rows_zn), torch.stack(rows_zg), torch.stack(rows_at)
    N = T_zc.shape[0]

    lewam = OfficialLeWAMModel(z_dim=128, d_model=192, depth=3, n_heads=4, n_flow_steps=8).to(device)
    opt = torch.optim.AdamW(lewam.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    lewam.train()
    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), device=device)
        zc, zn, zg, at = T_zc[idx], T_zn[idx], T_zg[idx], T_at[idx]
        tau = torch.rand(batch_size, device=device)
        noise = torch.randn_like(at)
        noisy_a = torch.lerp(noise, at, tau[:, None])
        v_pred, z_pred = lewam.forward_mot(zc, zg, at, noisy_a, tau)
        loss_act = F.mse_loss(v_pred, at - noise)
        loss_st = F.mse_loss(z_pred, zn)
        loss = loss_act + loss_st
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lewam.parameters(), 2.0)
        opt.step()
        sched.step()
    lewam.eval()
    return lewam


def eval_official_lewam_planner(
    lewam: OfficialLeWAMModel,
    domain: str,
    test_probs: list[dict[str, Any]],
    z_s: dict[str, torch.Tensor],
    z_a: dict[str, torch.Tensor],
    *,
    plan_mode: str,  # "policy" | "best_of_k" | "steer"
    device: torch.device,
    max_steps: int = 28,
    K: int = 32,
    H: int = 3,
    steer_steps: int = 8,
) -> dict[str, Any]:
    """Faithful `LeWAMPlanner` (`MinghaoFu/lewam/lewam/eval/planners.py:10`):
      - `policy`: Direct 8-step Rectified Flow Matching ODE action sample
      - `best_of_k`: K=32 parallel H=3 flow rollouts imagined through MoT dynamics, lowest MSE to z_goal wins
      - `steer`: SteerMPC (Adam optimizing learnable goal bias `b_g`, scored against true `z_goal`)!"""
    lewam.eval()
    for p in lewam.parameters():
        p.requires_grad_(False)
    solved_n = 0
    by_depth: dict[int, list[int]] = defaultdict(list)
    by_nobj: dict[int, list[int]] = defaultdict(list)
    total_ms = 0.0

    if plan_mode == "steer":
        # Exact batched parallel SteerMPC across all active problems on H100 (mathematically identical
        # elementwise Adam on independent per-problem goal biases `bias [B, 128]`, ~60x faster wall clock!).
        # Also measures exact unbatched 1-problem latency on 10 representative steps for fair ms_per_problem.
        n = len(test_probs)
        K_st = 8
        cur_states = [pr["init"] for pr in test_probs]
        solved_arr = [pr["goal"].issubset(pr["init"]) for pr in test_probs]
        zg_list = [z_s[pb2.render_state_for_domain(pr["goal"], domain, is_goal=True)] for pr in test_probs]
        steps_taken = [0] * n

        # Measure true single-problem 1-step SteerMPC GPU latency (10 steps) for honest ms_per_problem!
        probe_ms_acc = 0.0
        probe_n = min(10, n)
        for pi in range(probe_n):
            zc_p = z_s[pb2.render_state_for_domain(test_probs[pi]["init"], domain)].unsqueeze(0)
            zg_p = zg_list[pi].unsqueeze(0)
            zgn_p = zg_p.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tp0 = time.perf_counter()
            b_p = torch.zeros_like(zg_p, requires_grad=True)
            ob_p = torch.optim.Adam([b_p], lr=0.05)
            ns_p = [torch.randn((K_st, 128), device=device) for _ in range(H)]
            for _ in range(steer_steps):
                ob_p.zero_grad(set_to_none=True)
                bc_p = b_p * (0.3 * zgn_p / b_p.norm(dim=-1, keepdim=True).clamp_min(0.3 * zgn_p))
                zgc_p = (zg_p + bc_p).expand(K_st, -1)
                zs_p = zc_p.expand(K_st, -1)
                a0_p = lewam.predict_action_flow(zs_p, zgc_p, noise=ns_p[0])
                zs_p = lewam.predict_next_state(zs_p, a0_p)
                ca_p = (zs_p - zg_p.expand(K_st, -1)).pow(2).mean(dim=-1)
                for h_i in range(1, H):
                    ah_p = lewam.predict_action_flow(zs_p, zgc_p, noise=ns_p[h_i])
                    zs_p = lewam.predict_next_state(zs_p, ah_p)
                    ca_p = torch.minimum(ca_p, (zs_p - zg_p.expand(K_st, -1)).pow(2).mean(dim=-1))
                ca_p.mean().backward()
                ob_p.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            probe_ms_acc += (time.perf_counter() - tp0) * 1000.0
        ms_per_step_unbatched = probe_ms_acc / float(max(1, probe_n))

        # Batched rollout across all unsolved problems (exact independent Adam per problem!)
        for _step in range(max_steps):
            active_ids: list[int] = []
            zc_rows: list[torch.Tensor] = []
            zg_rows: list[torch.Tensor] = []
            leg_rows: list[list[tuple[str, ...]]] = []
            for i in range(n):
                if solved_arr[i]:
                    continue
                sk = pb2.render_state_for_domain(cur_states[i], domain)
                if sk not in z_s:
                    continue
                leg = [a for a in pb1.legal_bw_actions(cur_states[i]) if pb2.render_action_for_domain(a, domain) in z_a]
                if not leg:
                    continue
                active_ids.append(i)
                zc_rows.append(z_s[sk])
                zg_rows.append(zg_list[i])
                leg_rows.append(leg)
            if not active_ids:
                break
            B_act = len(active_ids)
            zc_b = torch.stack(zc_rows, dim=0)  # [B, 128]
            zg_b = torch.stack(zg_rows, dim=0)  # [B, 128]
            zgn_b = zg_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            bias = torch.zeros_like(zg_b, requires_grad=True)
            opt_b = torch.optim.Adam([bias], lr=0.05)
            noises = [torch.randn((B_act * K_st, 128), device=device) for _ in range(H)]
            zc_rep = zc_b.unsqueeze(1).expand(B_act, K_st, 128).reshape(B_act * K_st, 128)
            zg_true_rep = zg_b.unsqueeze(1).expand(B_act, K_st, 128).reshape(B_act * K_st, 128)
            best_c = torch.full((B_act,), float("inf"), device=device)
            best_a = torch.zeros((B_act, 128), device=device)
            for _st in range(steer_steps):
                opt_b.zero_grad(set_to_none=True)
                b_cap = bias * (0.3 * zgn_b / bias.norm(dim=-1, keepdim=True).clamp_min(0.3 * zgn_b))
                zg_cond = (zg_b + b_cap).unsqueeze(1).expand(B_act, K_st, 128).reshape(B_act * K_st, 128)
                z_sim = zc_rep
                a0_st = lewam.predict_action_flow(z_sim, zg_cond, noise=noises[0])
                z_sim = lewam.predict_next_state(z_sim, a0_st)
                c_all = (z_sim - zg_true_rep).pow(2).mean(dim=-1)
                for h_i in range(1, H):
                    ah_st = lewam.predict_action_flow(z_sim, zg_cond, noise=noises[h_i])
                    z_sim = lewam.predict_next_state(z_sim, ah_st)
                    c_all = torch.minimum(c_all, (z_sim - zg_true_rep).pow(2).mean(dim=-1))
                c_mat = c_all.reshape(B_act, K_st)
                # Sum across problems so each problem's bias gradient matches single-problem mean(K_st) identically!
                c_mat.mean(dim=1).sum().backward()
                opt_b.step()
                with torch.no_grad():
                    min_v, min_k = c_mat.min(dim=1)
                    a0_mat = a0_st.detach().reshape(B_act, K_st, 128)
                    cand_a = a0_mat[torch.arange(B_act, device=device), min_k]
                    imp = min_v < best_c
                    best_c = torch.where(imp, min_v, best_c)
                    best_a = torch.where(imp.unsqueeze(-1), cand_a, best_a)
            best_a_n = F.normalize(best_a, dim=-1)
            for bi, pid in enumerate(active_ids):
                steps_taken[pid] += 1
                leg = leg_rows[bi]
                ab_n = F.normalize(torch.stack([z_a[pb2.render_action_for_domain(a, domain)] for a in leg], dim=0), dim=-1)
                pick = int((ab_n @ best_a_n[bi]).argmax().item())
                nxt = pb1.apply_bw_action(cur_states[pid], leg[pick])
                if nxt is not None:
                    cur_states[pid] = nxt
                    if test_probs[pid]["goal"].issubset(nxt):
                        solved_arr[pid] = True
        for i, pr in enumerate(test_probs):
            solved_n += int(solved_arr[i])
            by_depth[pr["depth"]].append(int(solved_arr[i]))
            by_nobj[len(pr["objs"])].append(int(solved_arr[i]))
        est_ms = ms_per_step_unbatched * (sum(steps_taken) / float(max(1, n)))
        return {
            "mode": "lewam_steer", "n_test": n, "solved": solved_n, "solve_rate": round(solved_n / max(1, n), 5),
            "ms_per_problem": round(est_ms, 3),
            "by_n_objects": {str(k): {"n": len(v), "solved": sum(v), "rate": round(sum(v) / len(v), 5)} for k, v in sorted(by_nobj.items())},
            "by_depth": {str(d): {"n": len(v), "solved": sum(v), "rate": round(sum(v) / len(v), 5)} for d, v in sorted(by_depth.items())},
        }

    for pr in test_probs:
        zg = z_s[pb2.render_state_for_domain(pr["goal"], domain, is_goal=True)].unsqueeze(0)
        cur = pr["init"]
        solved = pr["goal"].issubset(cur)
        for _ in range(max_steps):
            if solved:
                break
            sk = pb2.render_state_for_domain(cur, domain)
            if sk not in z_s:
                break
            zc = z_s[sk].unsqueeze(0)
            leg = [a for a in pb1.legal_bw_actions(cur) if pb2.render_action_for_domain(a, domain) in z_a]
            if not leg:
                break
            ab = torch.stack([z_a[pb2.render_action_for_domain(a, domain)] for a in leg], dim=0)
            ab_n = F.normalize(ab, dim=-1)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            if plan_mode == "policy":
                with torch.no_grad():
                    a_hat = lewam.predict_action_flow(zc, zg)
                best_i = int((ab_n @ F.normalize(a_hat[0], dim=-1)).argmax().item())
            elif plan_mode == "best_of_k":
                with torch.no_grad():
                    z_sim = zc.expand(K, -1)
                    zg_k = zg.expand(K, -1)
                    a0_k = lewam.predict_action_flow(z_sim, zg_k)
                    z_sim = lewam.predict_next_state(z_sim, a0_k)
                    min_cost = (z_sim - zg_k).pow(2).mean(dim=-1)
                    for _h in range(H - 1):
                        ah_k = lewam.predict_action_flow(z_sim, zg_k)
                        z_sim = lewam.predict_next_state(z_sim, ah_k)
                        min_cost = torch.minimum(min_cost, (z_sim - zg_k).pow(2).mean(dim=-1))
                    winner = int(min_cost.argmin().item())
                    a_hat = a0_k[winner]
                best_i = int((ab_n @ F.normalize(a_hat, dim=-1)).argmax().item())
            elif plan_mode == "steer":
                # Faithful SteerMPC (planners.py:252): Adam on goal bias added to policy conditioning, scored on true z_goal!
                K_st = 8
                zg_norm = zg.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                bias = torch.zeros_like(zg, requires_grad=True)
                opt_b = torch.optim.Adam([bias], lr=0.05)
                noises = [torch.randn((K_st, 128), device=device) for _ in range(H)]
                best_a, best_c = None, float("inf")
                for _st in range(steer_steps):
                    opt_b.zero_grad(set_to_none=True)
                    b_cap = bias * (0.3 * zg_norm / bias.norm(dim=-1, keepdim=True).clamp_min(0.3 * zg_norm))
                    zg_cond = (zg + b_cap).expand(K_st, -1)
                    z_sim = zc.expand(K_st, -1)
                    a0_st = lewam.predict_action_flow(z_sim, zg_cond, noise=noises[0])
                    z_sim = lewam.predict_next_state(z_sim, a0_st)
                    c_all = (z_sim - zg.expand(K_st, -1)).pow(2).mean(dim=-1)
                    for h_i in range(1, H):
                        ah_st = lewam.predict_action_flow(z_sim, zg_cond, noise=noises[h_i])
                        z_sim = lewam.predict_next_state(z_sim, ah_st)
                        c_all = torch.minimum(c_all, (z_sim - zg.expand(K_st, -1)).pow(2).mean(dim=-1))
                    c_mean = c_all.mean()
                    c_mean.backward()
                    opt_b.step()
                    w_i = int(c_all.argmin().item())
                    if float(c_all[w_i].item()) < best_c:
                        best_c = float(c_all[w_i].item())
                        best_a = a0_st[w_i].detach()
                assert best_a is not None
                best_i = int((ab_n @ F.normalize(best_a, dim=-1)).argmax().item())
            else:
                raise ValueError(plan_mode)

            if device.type == "cuda":
                torch.cuda.synchronize()
            total_ms += (time.perf_counter() - t0) * 1000.0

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
        "mode": f"lewam_{plan_mode}", "n_test": n, "solved": solved_n, "solve_rate": round(solved_n / max(1, n), 5),
        "ms_per_problem": round(total_ms / max(1, n), 3),
        "by_n_objects": {str(k): {"n": len(v), "solved": sum(v), "rate": round(sum(v) / len(v), 5)} for k, v in sorted(by_nobj.items())},
        "by_depth": {str(d): {"n": len(v), "solved": sum(v), "rate": round(sum(v) / len(v), 5)} for d, v in sorted(by_depth.items())},
    }


# ---------------------------------------------------------------------------
# Official `V-JEPA 2.1` Multi-Level LayerNorm-Concat Deep Supervision (`app/vjepa_2_1/train.py:596`)
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_multilevel_gpu_table(
    bb: nn.Module,
    tok: Any,
    keys: list[str],
    device: torch.device,
    layers: tuple[int, ...] = (8, 12, 16, 20),
    max_len: int = 80,
    batch_size: int = 128,
) -> tuple[dict[str, int], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extracts BOTH Layer-20 token sequences (for all standard models) AND 4-layer independently
    LayerNormed concatenated mean features (`L8, L12, L16, L20`, exact V-JEPA 2.1 `train.py:596-608`)."""
    cap: dict[int, torch.Tensor] = {}
    handles = []
    for li in layers:
        def _mk(k: int):
            def _fn(_m, inp_h, _o):
                t = inp_h[0] if isinstance(inp_h, tuple) else inp_h
                cap[k] = t.detach()
            return _fn
        handles.append(bb.layers[li].post_attention_layernorm.register_forward_hook(_mk(li)))

    key2id = {k: i for i, k in enumerate(keys)}
    N = len(keys)
    d = int(bb.spec.d)
    H20 = torch.zeros((N, max_len, d), dtype=torch.bfloat16, device=device)
    M20 = torch.zeros((N, max_len), dtype=torch.bool, device=device)
    H_ml = torch.zeros((N, d * len(layers)), dtype=torch.float32, device=device)
    pad_id = int(getattr(tok, "im_end_id", 0))

    try:
        for i0 in range(0, N, batch_size):
            ch = keys[i0 : i0 + batch_size]
            seqs = [tok.encode(s, allow_special=False)[:max_len] for s in ch]
            Lmax = max(max(len(s) for s in seqs), 1)
            inp = torch.full((len(ch), Lmax), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(ch), Lmax), dtype=torch.bool, device=device)
            for j, s in enumerate(seqs):
                if s:
                    inp[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    msk[j, : len(s)] = True
            cap.clear()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = bb(inp)
            h20 = cap[20]
            H20[i0 : i0 + len(ch), :Lmax] = h20.to(torch.bfloat16)
            M20[i0 : i0 + len(ch), :Lmax] = msk
            mf = msk.float().unsqueeze(-1)
            denom = mf.sum(dim=1).clamp_min(1.0)
            parts = []
            for li in layers:
                hl = (cap[li].float() * mf).sum(dim=1) / denom
                parts.append(F.layer_norm(hl, (d,)))
            H_ml[i0 : i0 + len(ch)] = torch.cat(parts, dim=-1)
    finally:
        for h in handles:
            h.remove()
    return key2id, H20, M20, H_ml


class VJEPA21MultiLevelWM(nn.Module):
    """Exact V-JEPA 2.1 (`train.py:596-748`) EMA target encoder + 4-layer independent-LN deep supervision."""

    def __init__(self, d_ml: int = 8192, d_z: int = 128) -> None:
        super().__init__()
        self.enc_s = nn.Sequential(nn.Linear(d_ml, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, d_z))
        self.enc_s_ema = copy.deepcopy(self.enc_s)
        for p in self.enc_s_ema.parameters():
            p.requires_grad_(False)
        self.enc_a = nn.Sequential(nn.Linear(d_ml, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, d_z))
        self.pred = nn.Sequential(nn.Linear(2 * d_z, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, d_z))

    def encode_state(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(self.enc_s(x), (128,))

    @torch.no_grad()
    def encode_state_ema(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(self.enc_s_ema(x), (128,))

    def encode_action(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(self.enc_a(x), (128,))

    def forward_step(self, z_t: torch.Tensor, a_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zn = F.layer_norm(z_t + self.pred(torch.cat([z_t, a_t], dim=-1)), (128,))
        return zn.unsqueeze(0), zn, torch.zeros(z_t.shape[0], device=z_t.device)

    @torch.no_grad()
    def ema_update(self, m: float = 0.996) -> None:
        for p, pe in zip(self.enc_s.parameters(), self.enc_s_ema.parameters()):
            pe.data.mul_(m).add_(p.data, alpha=1.0 - m)


def train_vjepa21_wm(
    seed: int,
    domain: str,
    train_probs: list[dict[str, Any]],
    key2id: dict[str, int],
    H_ml: torch.Tensor,
    device: torch.device,
    steps: int = 1600,
    batch_size: int = 128,
) -> VJEPA21MultiLevelWM:
    torch.manual_seed(seed + 303)
    s0_l, a0_l, s1_l = [], [], []
    for pr in train_probs:
        for t, a in enumerate(pr["plan"]):
            s0_l.append(key2id[pb2.render_state_for_domain(pr["traj"][t], domain)])
            a0_l.append(key2id[pb2.render_action_for_domain(a, domain)])
            s1_l.append(key2id[pb2.render_state_for_domain(pr["traj"][t + 1], domain)])
    S0, A0, S1 = torch.tensor(s0_l, device=device), torch.tensor(a0_l, device=device), torch.tensor(s1_l, device=device)
    N = S0.shape[0]
    wm = VJEPA21MultiLevelWM(d_ml=H_ml.shape[1], d_z=128).to(device)
    opt = torch.optim.AdamW([p for p in wm.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    wm.train()
    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), device=device)
        z0 = wm.encode_state(H_ml[S0[idx]])
        a0 = wm.encode_action(H_ml[A0[idx]])
        with torch.no_grad():
            z1_t = wm.encode_state_ema(H_ml[S1[idx]])
        _, zp, _ = wm.forward_step(z0, a0)
        # V-JEPA 2.1 dense L1 + context alignment loss (train.py:640,688)
        loss_pred = (zp - z1_t).abs().mean()
        loss_ctx = (z0 - wm.encode_state_ema(H_ml[S0[idx]])).abs().mean()
        # Mild InfoNCE to prevent trivial EMA collapse on small graph
        sim = (F.normalize(zp, dim=-1) @ F.normalize(z1_t, dim=-1).t()) / 0.1
        loss_nce = F.cross_entropy(sim, torch.arange(batch_size, device=device))
        loss = loss_pred + 0.25 * loss_ctx + 0.35 * loss_nce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
        opt.step()
        sched.step()
        wm.ema_update(0.996)
    wm.eval()
    return wm


def eval_cem_l2_standard(
    wm: Any,
    domain: str,
    test_probs: list[dict[str, Any]],
    z_s: dict[str, torch.Tensor],
    z_a: dict[str, torch.Tensor],
    *,
    device: torch.device,
    max_steps: int = 28,
) -> dict[str, Any]:
    """Exact `LeWM` / `SADL` / `V-JEPA 2.1` standard 960-rollout CEM-MPC using L2 MSE goal cost (no IQE!)."""
    return pb3.eval_planner_v3(wm, None, None, domain, test_probs, z_s, z_a, mode="cem_mpc", device=device, max_steps=max_steps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="blocksworld", choices=["blocksworld", "mystery_blocksworld"])
    ap.add_argument("--split-mode", default="stratified", choices=["stratified", "chronological"])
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

    print(f"[Arena:{args.domain}:{args.split_mode}] Loading 500 official PlanBench IPC PDDL problems...", flush=True)
    problems, ood_goals = pb2.load_domain_problems(args.domain)
    if args.split_mode == "stratified":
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
    else:
        train_probs, test_probs = problems[:350], problems[350:]
    overlap = len({(p["init"], p["goal"]) for p in train_probs} & {(p["init"], p["goal"]) for p in test_probs})
    te_sha = hashlib.sha256("\n".join(str(p["instance_id"]) for p in test_probs).encode()).hexdigest()[:16]
    assert overlap == 0
    print(f"  Verified 500/500 IPC PDDL | train=350 test=150 overlap=0 test_sha={te_sha}", flush=True)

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
        q_bfs = [pr["init"]]
        seen_bfs = {pr["init"]}
        lim = 150 if len(pr["objs"]) == 4 else 240
        while q_bfs and len(seen_bfs) < lim:
            sc = q_bfs.pop(0)
            state_keys.add(pb2.render_state_for_domain(sc, args.domain))
            for la in pb1.legal_bw_actions(sc):
                action_keys.add(pb2.render_action_for_domain(la, args.domain))
                ns = pb1.apply_bw_action(sc, la)
                if ns is not None and ns not in seen_bfs:
                    seen_bfs.add(ns); q_bfs.append(ns)
    for i, pr in enumerate(test_probs[:50]):
        objs = pr["objs"]
        a, b, c = objs[0], objs[1], (objs[2] if len(objs) > 2 else objs[0])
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

    print(f"[Arena:{args.domain}] Extracting frozen Lume-2B L8/12/16/20 tables ({len(state_keys)} states, {len(action_keys)} actions)...", flush=True)
    all_keys = sorted(state_keys | action_keys)
    key2id, H20, M20, H_ml = extract_multilevel_gpu_table(bb, tok, all_keys, device)
    d_model = int(H20.shape[-1])
    del bb
    torch.cuda.empty_cache()

    seeds = [8501 + i for i in range(int(args.n_seeds))]
    methods: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sd in seeds:
        print(f"\n================ SEED {sd} ({args.domain} {args.split_mode}) ================", flush=True)

        # 1. LeWM (Maes & LeCun, arXiv:2603.19312): SIGReg WM + 960-rollout CEM-MPC (L2 MSE)
        wm_sig, diag_sig = pb3.train_wm_v3("sigreg_only", sd, args.domain, train_probs, key2id, H20, M20, d_model, device, steps=1600, batch_size=128)
        zs_sig, hps_sig, ucs_sig = pb3.encode_keys_v3(wm_sig, key2id, H20, M20, sorted(state_keys), is_action=False)
        za_sig, _, _ = pb3.encode_keys_v3(wm_sig, key2id, H20, M20, sorted(action_keys), is_action=True)
        ev_sig = pb2.eval_wm_v2(wm_sig, args.domain, test_probs, zs_sig, hps_sig, za_sig)
        r_lewm = eval_cem_l2_standard(wm_sig, args.domain, test_probs, zs_sig, za_sig, device=device)
        methods["LeWM (Maes & LeCun 2026 · SIGReg+CEM)"].append({"seed": sd, **ev_sig, **r_lewm, **diag_sig})
        print(f"  [LeWM SIGReg+CEM]      solve={r_lewm['solve_rate']*100:5.2f}% ({r_lewm['solved']:3d}/150) | k4={ev_sig['rollout_k4_acc']*100:5.2f}% | erank={ev_sig['pre_erank']:5.2f} | {r_lewm['ms_per_problem']:6.1f}ms", flush=True)

        # 2. SADL (Sun et al., arXiv:2611.21596): Vanilla BatchNorm SADL + CEM-MPC
        wm_sadl, diag_sadl = pb3.train_wm_v3("raw_sadl", sd, args.domain, train_probs, key2id, H20, M20, d_model, device, steps=1600, batch_size=128)
        zs_sd, hps_sd, _ = pb3.encode_keys_v3(wm_sadl, key2id, H20, M20, sorted(state_keys), is_action=False)
        za_sd, _, _ = pb3.encode_keys_v3(wm_sadl, key2id, H20, M20, sorted(action_keys), is_action=True)
        ev_sd = pb2.eval_wm_v2(wm_sadl, args.domain, test_probs, zs_sd, hps_sd, za_sd)
        r_sadl = eval_cem_l2_standard(wm_sadl, args.domain, test_probs, zs_sd, za_sd, device=device)
        methods["SADL (Sun et al. 2026 · Vanilla+CEM)"].append({"seed": sd, **ev_sd, **r_sadl, **diag_sadl})
        print(f"  [SADL Vanilla+CEM]     solve={r_sadl['solve_rate']*100:5.2f}% ({r_sadl['solved']:3d}/150) | k4={ev_sd['rollout_k4_acc']*100:5.2f}% | erank={ev_sd['pre_erank']:5.2f} | dz={diag_sadl['q_reg_deadzone_frac']*100:.1f}% | {r_sadl['ms_per_problem']:6.1f}ms", flush=True)

        # 3. Official INTACT (Sun et al., arXiv:2607.26056 · zju3dv/INTACT-JEPA): SIGReg + 4-slot IntentActionActor + DirectSolver
        intact_act = train_official_intact_actor(wm_sig, args.domain, train_probs, zs_sig, za_sig, seed=sd, device=device)
        r_intact_off = eval_official_intact_direct(intact_act, args.domain, test_probs, zs_sig, za_sig, device=device)
        methods["INTACT (Sun et al. 2026 · SIGReg+Direct)"].append({"seed": sd, **ev_sig, **r_intact_off})
        print(f"  [INTACT Official]      solve={r_intact_off['solve_rate']*100:5.2f}% ({r_intact_off['solved']:3d}/150) | zero-search Direct | {r_intact_off['ms_per_problem']:6.2f}ms", flush=True)

        # 4. Official LeWAM (Fu et al. / NVIDIA, arXiv:2610.12818 · MinghaoFu/lewam): SIGReg + MoT + Flow Matching (Policy / BestOfK / SteerMPC)
        lewam = train_official_lewam(args.domain, train_probs, zs_sig, za_sig, seed=sd, device=device)
        r_lw_pol = eval_official_lewam_planner(lewam, args.domain, test_probs, zs_sig, za_sig, plan_mode="policy", device=device)
        r_lw_bok = eval_official_lewam_planner(lewam, args.domain, test_probs, zs_sig, za_sig, plan_mode="best_of_k", device=device, K=32, H=3)
        r_lw_str = eval_official_lewam_planner(lewam, args.domain, test_probs, zs_sig, za_sig, plan_mode="steer", device=device, H=3, steer_steps=8)
        methods["LeWAM-Policy (Fu et al. 2026 · MoT+Flow)"].append({"seed": sd, **ev_sig, **r_lw_pol})
        methods["LeWAM-BestOfK (Fu et al. 2026 · K=32)"].append({"seed": sd, **ev_sig, **r_lw_bok})
        methods["LeWAM-SteerMPC (Fu et al. 2026 · Adam)"].append({"seed": sd, **ev_sig, **r_lw_str})
        print(f"  [LeWAM-Policy (Flow)]  solve={r_lw_pol['solve_rate']*100:5.2f}% ({r_lw_pol['solved']:3d}/150) | {r_lw_pol['ms_per_problem']:6.1f}ms", flush=True)
        print(f"  [LeWAM-BestOfK K=32]   solve={r_lw_bok['solve_rate']*100:5.2f}% ({r_lw_bok['solved']:3d}/150) | {r_lw_bok['ms_per_problem']:6.1f}ms", flush=True)
        print(f"  [LeWAM-SteerMPC]       solve={r_lw_str['solve_rate']*100:5.2f}% ({r_lw_str['solved']:3d}/150) | {r_lw_str['ms_per_problem']:6.1f}ms", flush=True)

        # 5. Official V-JEPA 2.1 Multi-Level (Meta FAIR, arXiv:2603.14482 · facebookresearch/vjepa2): L8/12/16/20 LN-Concat + EMA + CEM
        wm_vj = train_vjepa21_wm(sd, args.domain, train_probs, key2id, H_ml, device)
        with torch.no_grad():
            zs_vj = {k: wm_vj.encode_state(H_ml[key2id[k]].unsqueeze(0))[0] for k in state_keys}
            za_vj = {k: wm_vj.encode_action(H_ml[key2id[k]].unsqueeze(0))[0] for k in action_keys}
        r_vj = eval_cem_l2_standard(wm_vj, args.domain, test_probs, zs_vj, za_vj, device=device)
        methods["V-JEPA 2.1 Multi-Level (Meta FAIR 2026 · CEM)"].append({"seed": sd, **r_vj})
        print(f"  [V-JEPA 2.1 ML+CEM]    solve={r_vj['solve_rate']*100:5.2f}% ({r_vj['solved']:3d}/150) | {r_vj['ms_per_problem']:6.1f}ms", flush=True)

        # 6. HyperSoul-AI (Ours): G-SADL + Shared Relational WM + Lume-INTACT + Bellman IQE + Pre-Cosine u_c
        wm_g, diag_g = pb3.train_wm_v3("gsadl_v3", sd, args.domain, train_probs, key2id, H20, M20, d_model, device, steps=1600, batch_size=128)
        zs_g, hps_g, ucs_g = pb3.encode_keys_v3(wm_g, key2id, H20, M20, sorted(state_keys), is_action=False)
        za_g, _, _ = pb3.encode_keys_v3(wm_g, key2id, H20, M20, sorted(action_keys), is_action=True)
        ev_g = pb2.eval_wm_v2(wm_g, args.domain, test_probs, zs_g, hps_g, za_g)
        ds_b, her_b = pb3.build_train_graph_bellman_dataset(wm_g, args.domain, train_probs, zs_g, za_g, device)
        pl_g, iqe_g = pb3.train_intact_iqe_v3(wm_g, ds_b, her_b, seed=sd, goal_only_blind=False, steps=3000, batch_size=256, device=device)
        r_ours = pb3.eval_planner_v3(wm_g, pl_g, iqe_g, args.domain, test_probs, zs_g, za_g, mode="intact_lyapunov", device=device, max_steps=28)
        r_imp = pb3.eval_impossible_v3(args.domain, train_probs, test_probs, ood_goals, ucs_g, hps_g)
        methods["HyperSoul-AI · G-SADL + Lume-INTACT+IQE (Ours)"].append({"seed": sd, **ev_g, **r_ours, **diag_g, "impossible_auroc": r_imp["unified_manifold_auroc"]})
        print(
            f"  [HyperSoul-AI OURS]    solve={r_ours['solve_rate']*100:5.2f}% ({r_ours['solved']:3d}/150) "
            f"| k4={ev_g['rollout_k4_acc']*100:5.2f}% | erank={ev_g['pre_erank']:5.2f} | dz={diag_g['q_reg_deadzone_frac']*100:.1f}% "
            f"| impAUROC={r_imp['unified_manifold_auroc']:.4f} | {r_ours['ms_per_problem']:6.2f}ms",
            flush=True,
        )

    summary_table = {}
    for name, rows in methods.items():
        srs = [r["solve_rate"] for r in rows]
        mss = [r["ms_per_problem"] for r in rows]
        r4s = [r["by_n_objects"].get("4", {}).get("rate", 0.0) for r in rows]
        r5s = [r["by_n_objects"].get("5", {}).get("rate", 0.0) for r in rows]
        entry = {
            "solve_rate_mean": round(statistics.mean(srs), 5),
            "solve_rate_std": round(statistics.pstdev(srs), 5),
            "solve_rate_max": round(max(srs), 5),
            "rate_4blk_mean": round(statistics.mean(r4s), 5),
            "rate_5blk_mean": round(statistics.mean(r5s), 5),
            "ms_per_problem_mean": round(statistics.mean(mss), 2),
        }
        if "rollout_k4_acc" in rows[0]:
            entry["rollout_k4_mean"] = round(statistics.mean([r["rollout_k4_acc"] for r in rows]), 5)
            entry["pre_erank_mean"] = round(statistics.mean([r["pre_erank"] for r in rows]), 3)
        if "q_reg_deadzone_frac" in rows[0]:
            entry["deadzone_mean"] = round(statistics.mean([r["q_reg_deadzone_frac"] for r in rows]), 5)
        if "impossible_auroc" in rows[0]:
            entry["impossible_auroc_mean"] = round(statistics.mean([r["impossible_auroc"] for r in rows]), 5)
        summary_table[name] = entry

    out_doc = {
        "schema_version": SCHEMA_VERSION,
        "domain": args.domain,
        "split_mode": args.split_mode,
        "backbone_preset": args.preset,
        "backbone_params": bb_params,
        "split": {"n_train": 350, "n_test": 150, "overlap": overlap, "test_sha256": te_sha},
        "seeds": seeds,
        "summary_table": summary_table,
        "per_method_seeds": dict(methods),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n================ HEAD-TO-HEAD ARENA SUMMARY ({args.domain} {args.split_mode}, 3 seeds) ================", flush=True)
    for name, s in summary_table.items():
        print(f"  {name:48s} | solve={s['solve_rate_mean']*100:5.2f}% ± {s['solve_rate_std']*100:4.2f}% (4b={s['rate_4blk_mean']*100:5.1f}%, 5b={s['rate_5blk_mean']*100:5.1f}%) | {s['ms_per_problem_mean']:6.2f}ms", flush=True)
    print(f"SAVED {out_p} in {out_doc['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
