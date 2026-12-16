#!/usr/bin/env python3
"""Lume Pillar 11.5 (`Lume-INTACT`): Zero-Search Amortized Continuous Latent Goal-Directed Planner.

Absorbs the verified core algorithmic principle of non-exploratory amortized latent planning
(INTACT, 2026) directly into Lume's frozen Pillar 11 v8 (`Dual-Cone + G-SADL + Δz Tangent-CKA`)
128D latent world model — strictly within HyperSoul-AI's Axiom-Zero `< 1.50%` native graft budget:
  - `LumeIntactPlanner`: ~116K params (`0.0062%` of 2B), keeping full 5-module unified
    `Lume-NorthStar-2B` (`P1 + P2 + P3 + P4 + P4.5`) at `1.4227% < 1.50%`.
  - Pure continuous latent interface: takes `(z_cur, z_goal)` in Pillar 11 v8's 128D G-SADL space
    and emits continuous action intent `a_hat ∈ R^{128}` directly consumable by frozen
    `Pillar 11 v8` `dynamics.forward_step(z_t, a_hat)` for token-free, zero-search multi-step
    latent imagination (`z_0 -> z_1 -> ... -> z_H`).
  - Zero base-LLM / world-model mutation (`bb_grad = 0.0`, `wm_grad = 0.0`, Step-0 delta = `0.0`).
  - First-principles FEP Goal-Feasibility Verification: uses frozen `f_WM`'s predicted terminal
    latent error + ensemble epistemic uncertainty to abstain on unreachable / Noisy-TV /
    Novel-Rule / Cross-Entity goals without training any eval-leaked binary classifier.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LumeIntactConfig:
    d_z: int = 128
    d_act: int = 128
    d_causal: int = 16
    d_hid: int = 160
    max_horizon: int = 3
    goal_only_blind: bool = False  # NC-I1: zero out z_cur to prove state-conditioned planning


def make_lume_intact_config(
    *,
    d_z: int = 128,
    d_act: int = 128,
    d_causal: int = 16,
    goal_only_blind: bool = False,
) -> LumeIntactConfig:
    d_hid = 64 if int(d_z) <= 32 else 160
    return LumeIntactConfig(
        d_z=int(d_z),
        d_act=int(d_act),
        d_causal=int(d_causal),
        d_hid=int(d_hid),
        max_horizon=3,
        goal_only_blind=bool(goal_only_blind),
    )


class LumeIntactPlanner(nn.Module):
    """Amortized continuous inverse-dynamics & multi-step goal-directed latent planner.

    Maps `(z_cur, z_goal) -> (a_hat ∈ R^{d_act}, p_stop ∈ [0, 1])` in a single forward pass
    with zero tree search and zero token generation.
    """

    def __init__(self, cfg: LumeIntactConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_z = int(cfg.d_z)
        self.d_act = int(cfg.d_act)
        self.d_causal = int(min(cfg.d_causal, cfg.d_z)) if int(cfg.d_causal) > 0 else 0
        self.d_hid = int(cfg.d_hid)
        self.goal_only_blind = bool(cfg.goal_only_blind)

        d_in = 3 * self.d_z + (3 * self.d_causal if self.d_causal > 0 else 0)
        self.norm_in = nn.RMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, self.d_hid, bias=True)
        self.norm_h = nn.RMSNorm(self.d_hid)
        self.fc2 = nn.Linear(self.d_hid, self.d_hid, bias=True)
        self.out_proj = nn.Linear(self.d_hid, self.d_act, bias=True)
        self.out_norm = nn.RMSNorm(self.d_act)
        self.stop_head = nn.Linear(self.d_hid, 1, bias=True)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(a_hat [B, d_act], stop_logit [B])` in FP32."""
        with torch.autocast(device_type=z_cur.device.type, enabled=False):
            zc = z_cur.float()
            zg = z_goal.float()
            if self.goal_only_blind:
                zc = torch.zeros_like(zc)
            dz = zg - zc
            feats = [zc, zg, dz]
            if self.d_causal > 0:
                zc_c = zc[..., : self.d_causal]
                zg_c = zg[..., : self.d_causal]
                feats.extend([zc_c, zg_c, zg_c - zc_c])
            x = self.norm_in(torch.cat(feats, dim=-1))
            h1 = F.silu(self.fc1(x))
            h2 = h1 + F.silu(self.fc2(self.norm_h(h1)))
            a_hat = self.out_norm(self.out_proj(h2))
            stop_logit = self.stop_head(h2).squeeze(-1)
        return a_hat, stop_logit

    def imagine_plan(
        self,
        wm_model: Any,
        z_0: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        uc_0: Optional[torch.Tensor] = None,
        uc_goal: Optional[torch.Tensor] = None,
        horizon: int = 3,
        stop_threshold: float = 0.5,
        open_loop_fixed_first: bool = False,
    ) -> dict[str, Any]:
        """Zero-search closed-loop continuous latent imagination through frozen `wm_model.dynamics`.

        Runs at most `horizon` single forward passes (`O(H)`) without any candidate-tree expansion.
        When `open_loop_fixed_first=True` (`NC-I3`), repeats the single `t=0` action without
        closed-loop latent state replanning.
        """
        with torch.autocast(device_type=z_0.device.type, enabled=False):
            z_cur = z_0.float()
            zg = z_goal.float()
            traj: list[torch.Tensor] = [z_cur]
            acts: list[torch.Tensor] = []
            stop_probs: list[torch.Tensor] = []
            epis: list[torch.Tensor] = []

            a_first: Optional[torch.Tensor] = None
            for step in range(int(horizon)):
                a_hat, stop_logit = self.forward(z_cur, zg)
                if step == 0:
                    a_first = a_hat
                if open_loop_fixed_first and a_first is not None:
                    a_use = a_first
                else:
                    a_use = a_hat
                p_stop = torch.sigmoid(stop_logit)
                acts.append(a_use)
                stop_probs.append(p_stop)
                _, z_next, epi_step = wm_model.dynamics.forward_step(z_cur, a_use)
                # Differentiable / hard stop masking is handled per caller; keep full trajectory.
                traj.append(z_next)
                epis.append(epi_step)
                z_cur = z_next

            # Feasibility / goal-match energy along the imagined trajectory (0..horizon)
            traj_stack = torch.stack(traj, dim=1)  # [B, H+1, d_z]
            d_c = int(wm_model.rollout_head.d_causal)
            if 0 < d_c < self.d_z:
                e_causal = (traj_stack[..., :d_c] - zg.unsqueeze(1)[..., :d_c]).pow(2).mean(dim=-1)
                e_ctx = (traj_stack[..., d_c:] - zg.unsqueeze(1)[..., d_c:]).pow(2).mean(dim=-1)
            else:
                e_causal = (traj_stack - zg.unsqueeze(1)).pow(2).mean(dim=-1)
                e_ctx = torch.zeros_like(e_causal)
            e_full = (traj_stack - zg.unsqueeze(1)).pow(2).mean(dim=-1)

            # Free-energy match score from frozen Pillar 11 v8 `match_proj` (single vectorized pass!)
            B = z_0.shape[0]
            if 0 < d_c < self.d_z:
                ts_m = torch.cat([traj_stack[..., :d_c], torch.zeros_like(traj_stack[..., d_c:])], dim=-1)
                zg_m = torch.cat([zg[..., :d_c], torch.zeros_like(zg[..., d_c:])], dim=-1)
            else:
                ts_m = traj_stack
                zg_m = zg
            ph = F.normalize(wm_model.rollout_head.match_proj(ts_m), dim=-1, eps=1e-6)  # [B, H+1, d_z]
            pg = F.normalize(wm_model.rollout_head.match_proj(zg_m), dim=-1, eps=1e-6).unsqueeze(1)  # [B, 1, d_z]
            e_match = (ph - pg).pow(2).sum(dim=-1)  # [B, H+1]

            best_t = torch.argmin(e_causal + 0.5 * e_ctx, dim=1)  # [B]
            idx_b = torch.arange(B, device=z_0.device)
            min_e_causal = e_causal[idx_b, best_t]
            min_e_ctx = e_ctx[idx_b, best_t]
            min_e_full = e_full[idx_b, best_t]
            min_e_match = e_match[idx_b, best_t]
            epi_stack = torch.stack(epis, dim=1)  # [B, H]
            mean_epi = epi_stack.mean(dim=1)

            # Zero-parameter pre-cosine context-conservation invariant from Pillar 11 v8's
            # `Dual-Cone` projector (`uc = F.normalize(proj_ctx(mean_p))`, avoiding 2*pi cosine aliasing):
            # entity-preserving actions conserve `uc` while transforming causal coordinates `z[:d_c]`.
            if uc_0 is not None and uc_goal is not None:
                e_ctx_inv = (1.0 - (F.normalize(uc_0.float(), dim=-1, eps=1e-6) * F.normalize(uc_goal.float(), dim=-1, eps=1e-6)).sum(dim=-1)).clamp_min(0.0)
                w_ctx = 3.0
            elif 0 < d_c < self.d_z:
                e_ctx_inv = (z_0.float()[..., d_c:] - zg[..., d_c:]).pow(2).mean(dim=-1)
                w_ctx = 1.5
            else:
                e_ctx_inv = min_e_ctx
                w_ctx = 1.0

            # Combined first-principles World-Model Feasibility Energy (lower = more feasible)
            feasibility_energy = min_e_match + 0.5 * min_e_causal + w_ctx * e_ctx_inv + 0.25 * mean_epi

        return {
            "trajectory": traj,
            "actions": acts,
            "stop_probs": stop_probs,
            "epistemics": epis,
            "best_t": best_t,
            "min_e_causal": min_e_causal,
            "min_e_ctx": min_e_ctx,
            "e_ctx_inv": e_ctx_inv,
            "min_e_full": min_e_full,
            "min_e_match": min_e_match,
            "mean_epi": mean_epi,
            "feasibility_energy": feasibility_energy,
        }


def compute_goal_feasibility_score(plan_out: dict[str, Any]) -> torch.Tensor:
    """Return higher-is-more-feasible score (`-feasibility_energy`) for AUROC / abstention."""
    return -plan_out["feasibility_energy"].float()


def exact_wm_tree_search_mpc(
    wm_model: Any,
    z_0: torch.Tensor,
    z_goal: torch.Tensor,
    action_bank: torch.Tensor,
    *,
    horizon: int = 3,
) -> tuple[list[int], float, int]:
    """Exhaustive breadth-first latent tree search (MPC upper bound) over `3^0 + 3^1 + ... + 3^H` paths.

    Args:
      z_0: `[1, d_z]`
      z_goal: `[1, d_z]`
      action_bank: `[n_actions, d_act]` (e.g. `[3, 128]` for `[MOVE, LATCH, HOLD]`)
    Returns:
      `(best_action_indices, best_energy, wm_steps_used)`
    """
    n_act = int(action_bank.shape[0])
    d_c = int(wm_model.rollout_head.d_causal)
    zg = z_goal.float()

    def _dist(z_cand: torch.Tensor) -> float:
        if 0 < d_c < z_cand.shape[-1]:
            return float((z_cand[..., :d_c] - zg[..., :d_c]).pow(2).mean().item())
        return float((z_cand - zg).pow(2).mean().item())

    best_seq: list[int] = []
    best_err = _dist(z_0.float())
    wm_steps = 0

    # Frontier of (z_state [1, d_z], action_seq)
    frontier: list[tuple[torch.Tensor, list[int]]] = [(z_0.float(), [])]
    for _depth in range(1, int(horizon) + 1):
        # Batch all frontier x n_act evaluations in one WM call per depth for fair GPU comparison
        z_rep = torch.cat([z_s.expand(n_act, -1) for z_s, _ in frontier], dim=0)
        a_rep = action_bank.float().repeat(len(frontier), 1)
        _, z_next_all, _ = wm_model.dynamics.forward_step(z_rep, a_rep)
        wm_steps += int(z_rep.shape[0])

        next_frontier: list[tuple[torch.Tensor, list[int]]] = []
        idx = 0
        for _, seq in frontier:
            for a_i in range(n_act):
                zn = z_next_all[idx : idx + 1]
                new_seq = seq + [a_i]
                err = _dist(zn)
                # Parsimony penalty breaks [HOLD, MOVE] vs [MOVE] ties in favor of shortest path
                score = err + 0.02 * len(new_seq)
                if score < best_err:
                    best_err = score
                    best_seq = new_seq
                next_frontier.append((zn, new_seq))
                idx += 1
        frontier = next_frontier

    return best_seq, best_err, wm_steps


def continuous_cem_mpc(
    wm_model: Any,
    z_0: torch.Tensor,
    z_goal: torch.Tensor,
    *,
    horizon: int = 3,
    n_iters: int = 5,
    pop_size: int = 64,
    elite_k: int = 12,
) -> tuple[torch.Tensor, float, int]:
    """Standard Continuous-Latent CEM-MPC planner in `R^{d_act}` (`n_iters x pop_size x horizon` WM steps).

    Represents the classic exploratory shooting planner that `Lume-INTACT` amortizes away.
    Returns `(best_action_seq [H, d_act], best_err, wm_steps_used)`.
    """
    dev = z_0.device
    d_act = int(wm_model.cfg.d_act)
    d_c = int(wm_model.rollout_head.d_causal)
    zg = z_goal.float()

    mean = torch.zeros((int(horizon), d_act), device=dev, dtype=torch.float32)
    std = torch.ones((int(horizon), d_act), device=dev, dtype=torch.float32)
    wm_steps = 0
    best_act = mean
    best_err = float("inf")

    for _ in range(int(n_iters)):
        eps = torch.randn((int(pop_size), int(horizon), d_act), device=dev, dtype=torch.float32)
        cand_a = mean.unsqueeze(0) + std.unsqueeze(0) * eps
        cand_a = F.rms_norm(cand_a, (d_act,), eps=1e-6)

        z_cur = z_0.float().expand(int(pop_size), -1)
        min_err = torch.full((int(pop_size),), float("inf"), device=dev, dtype=torch.float32)
        for t in range(int(horizon)):
            _, z_cur, _ = wm_model.dynamics.forward_step(z_cur, cand_a[:, t, :])
            wm_steps += int(pop_size)
            if 0 < d_c < z_cur.shape[-1]:
                err_t = (z_cur[..., :d_c] - zg[..., :d_c]).pow(2).mean(dim=-1)
            else:
                err_t = (z_cur - zg).pow(2).mean(dim=-1)
            min_err = torch.minimum(min_err, err_t)

        elite_vals, elite_idx = torch.topk(min_err, k=min(int(elite_k), int(pop_size)), largest=False)
        elites = cand_a[elite_idx]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp_min(0.1)
        if float(elite_vals[0].item()) < best_err:
            best_err = float(elite_vals[0].item())
            best_act = elites[0]

    return best_act, best_err, wm_steps
