#!/usr/bin/env python3
"""Generalized Supply-And-Demand Loss (`G-SADL`) for Multi-Stream Temporal JEPAs & Lume.

Primary-source grounded in `SADL: On the Demand-Supply Geometry of Representation Collapse`
(Sun et al., arXiv:2611.21596, Nov 2026) and extended to the three open directions identified
in Section 5 ("Limitations & Future Work"):
  1. `RMSNorm` / `L2Norm` Projector Supply-Demand (`SADL-Enc`):
     Detects both shared-cone collapse (`4.99` vs `5.01` -> low `Cov(H)/E[H^2]`) AND learned
     per-channel RMSNorm gain masking BEFORE post-norm `SIGReg` / `out_norm`, with ZERO extra
     trainable parameters.
  2. Cross-Stream / Multimodal Conditional Supply (`G-SADL-Cross`):
     For dual-stream world models (State `H_s -> Z_s` and Action/Intervention `H_a -> A`),
     monitors both per-stream supply AND conditional residual excitation `F_exc(H_{a | Z_s})`
     so the secondary stream cannot collapse into a redundant copy of shared scene/entity context.
  3. Temporally Structured Nonlinear Rollout Transmission (`G-SADL-Temp`):
     Monitors penultimate nonlinear dynamics activation `U_dyn -> Z_hat_1` transmission `F_tr`
     and multi-step rollout trajectory excitation `min_h F_exc(Z_hat_h)` against detached true
     next-state demand `F_exc(sg(Z_next))`, penalizing ONLY when temporal supply < demand.
  4. Online Collapse-Anticipation Diagnostic (`GSADLOnlineMonitor`):
     Tracks supply-demand margins (`k_exc - q`, `k_tr - q`, `k_cond`, `k_temp`) so emerging
     upstream collapse is caught BEFORE downstream task accuracy degrades.

All operations run strictly in FP32 (`torch.autocast(..., enabled=False)`) with Cholesky jitter
fallback and exact non-detached covariance scale in relative ridge (preventing false radial
norm inflation gradients). Zero external pip dependencies (stdlib + torch ONLY).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Numerical Core: Cholesky, Excitation `F_exc`, Canonical Transmission `F_tr`,
# and Conditional Cross-Stream Supply `F_cond`
# ---------------------------------------------------------------------------
def _safe_cholesky(mat: torch.Tensor, base_eps: float = 1e-6) -> torch.Tensor:
    """Symmetric PD Cholesky with escalating diagonal jitter for severely collapsed baselines."""
    m = 0.5 * (mat + mat.transpose(-1, -2))
    d = m.size(-1)
    eye = torch.eye(d, device=m.device, dtype=m.dtype)
    chol, info = torch.linalg.cholesky_ex(m)
    if int(info.item()) == 0:
        return chol
    scale = m.diagonal().abs().mean().clamp_min(base_eps)
    for mult in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        chol, info = torch.linalg.cholesky_ex(m + (mult * scale) * eye)
        if int(info.item()) == 0:
            return chol
    eigvals, eigvecs = torch.linalg.eigh(m)
    eigvals = eigvals.clamp_min(base_eps * scale)
    rebuilt = (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.transpose(-1, -2)
    return torch.linalg.cholesky(0.5 * (rebuilt + rebuilt.transpose(-1, -2)))


def _safe_psd_logdet(mat: torch.Tensor, base_eps: float = 1e-6) -> torch.Tensor:
    """Differentiable `logdet` for `I + snr * PSD` matrices with Cholesky fallback."""
    m = 0.5 * (mat + mat.transpose(-1, -2))
    sign, logdet = torch.linalg.slogdet(m)
    if bool((sign > 0).item()) and bool(torch.isfinite(logdet).item()):
        return logdet
    chol = _safe_cholesky(m, base_eps=base_eps)
    return 2.0 * torch.log(chol.diagonal().clamp_min(base_eps)).sum()


def _flatten_2d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim < 2:
        raise ValueError(f"Expected tensor with ndim >= 2, got shape {tuple(x.shape)}")
    return x.reshape(-1, x.size(-1)).float()


def relative_excitation_capacity(
    values: torch.Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact SADL Relative Excitation Function `F_exc(U) ∈ [0, 1]` (arXiv:2611.21596 §3.2).

    Computes `A = Cov(U) / E[U^2]` (uncentered total energy in denominator!).
    - Collapses -> `0` when all samples share a common mean/cone (`4.99` vs `5.01`).
    - Collapses -> `r/d` when sample variation loses rank (`r < d`).
    - Globally scale-invariant & orthogonally invariant away from numerical floor `eps`.
    """
    if snr <= 0.0 or eps <= 0.0:
        raise ValueError("snr and eps must be positive")
    with torch.autocast(device_type=values.device.type, enabled=False):
        flat = _flatten_2d(values)
        n, d = flat.shape
        if n < 2:
            z0 = flat.new_zeros(())
            return z0, z0
        centered = flat - flat.mean(dim=0, keepdim=True)
        cov = (centered.t() @ centered) / float(n)
        total_energy = flat.square().mean().clamp_min(eps)
        rel_cov = cov / total_energy
        eye = torch.eye(d, device=flat.device, dtype=torch.float32)
        logdet = _safe_psd_logdet(eye + float(snr) * rel_cov, base_eps=eps)
        max_cap = float(d) * math.log1p(float(snr))
        cap = (logdet / max_cap).clamp(0.0, 1.0)
        centered_frac = (cov.diagonal().mean() / total_energy).clamp(0.0, 1.0)
        return cap, centered_frac


def linear_cka_similarity(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Centered Linear CKA similarity in `[0, 1]` between `[N, D1]` and `[N, D2]` (0 params).

    Used to align predicted/action tangent vectors with physical state displacements
    `dz = z_{t+1} - z_t` invariant to static entity/background noun cones (inspired by
    tangent-space alignment, without any handcrafted lexical axis priors).
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = _flatten_2d(x)
        yf = _flatten_2d(y)
        if xf.size(0) < 2 or xf.size(0) != yf.size(0):
            return xf.new_zeros(())
        xc = xf - xf.mean(dim=0, keepdim=True)
        yc = yf - yf.mean(dim=0, keepdim=True)
        xty = xc.t() @ yc
        xtx = xc.t() @ xc
        yty = yc.t() @ yc
        hsic = (xty * xty).sum()
        nx = torch.sqrt((xtx * xtx).sum().clamp_min(eps))
        ny = torch.sqrt((yty * yty).sum().clamp_min(eps))
        return (hsic / (nx * ny + eps)).clamp(0.0, 1.0)


def marginal_shape_capacity(
    values: torch.Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Centered Marginal Rank/Shape Capacity `F_marg(U) ∈ [0, 1]`.

    Computes `Cov(U) / mean(diag(Cov(U)))`. Identical to `F_exc(U)` when `mean(U) == 0` (BN),
    while remaining immune to shared-cone attenuation on `RMSNorm` / `L2Norm` spheres so endpoint
    demand `q` accurately detects shared-cone collapse in `H_pre` even before `RMSNorm` centers!
    """
    if snr <= 0.0 or eps <= 0.0:
        raise ValueError("snr and eps must be positive")
    with torch.autocast(device_type=values.device.type, enabled=False):
        flat = _flatten_2d(values)
        n, d = flat.shape
        if n < 2:
            return flat.new_zeros(())
        centered = flat - flat.mean(dim=0, keepdim=True)
        cov = (centered.t() @ centered) / float(n)
        var_scale = cov.diagonal().mean().clamp_min(eps)
        norm_cov = cov / var_scale
        eye = torch.eye(d, device=flat.device, dtype=torch.float32)
        logdet = _safe_psd_logdet(eye + float(snr) * norm_cov, base_eps=eps)
        max_cap = float(d) * math.log1p(float(snr))
        return (logdet / max_cap).clamp(0.0, 1.0)


def canonical_transmission_capacity(
    h_pre: torch.Tensor,
    z_post: torch.Tensor,
    *,
    ridge: float = 1e-3,
    snr: float = 9.0,
    eps: float = 1e-6,
    detach_target: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact SADL Regularized Canonical Transmission `F_tr(H, sg(Z)) ∈ [0, 1]` (arXiv:2611.21596 §3.2).

    Notice `scale_h = diag(Cov(H)).mean()` is intentionally NOT detached so relative ridge
    participates in autograd and never introduces a spurious radial H-norm inflation gradient.
    """
    if not (0.0 < ridge < 1.0) or snr <= 0.0 or eps <= 0.0:
        raise ValueError("Invalid canonical transmission parameters")
    with torch.autocast(device_type=h_pre.device.type, enabled=False):
        h = _flatten_2d(h_pre)
        z_in = z_post.detach() if detach_target else z_post
        z = _flatten_2d(z_in)
        if h.size(0) != z.size(0):
            raise ValueError(f"Aligned samples required: h={h.size(0)} vs z={z.size(0)}")
        n = h.size(0)
        if n < 2:
            z0 = h.new_zeros(())
            return z0, z0, z0
        hc = h - h.mean(dim=0, keepdim=True)
        zc = z - z.mean(dim=0, keepdim=True)
        denom = float(n)
        cov_h = (hc.t() @ hc) / denom
        cov_z = (zc.t() @ zc) / denom
        cov_hz = (hc.t() @ zc) / denom

        scale_h = cov_h.diagonal().mean().clamp_min(eps)
        scale_z = cov_z.diagonal().mean().clamp_min(eps)
        eye_h = torch.eye(h.size(1), device=h.device, dtype=torch.float32)
        eye_z = torch.eye(z.size(1), device=z.device, dtype=torch.float32)

        chol_h = _safe_cholesky(cov_h + float(ridge) * scale_h * eye_h, base_eps=eps)
        chol_z = _safe_cholesky(cov_z + float(ridge) * scale_z * eye_z, base_eps=eps)

        left_w = torch.linalg.solve_triangular(chol_h, cov_hz, upper=False)
        canon = torch.linalg.solve_triangular(chol_z, left_w.t(), upper=False).t()
        gram = (canon @ canon.t()) if canon.size(0) <= canon.size(1) else (canon.t() @ canon)
        rank = gram.size(0)
        eye_r = torch.eye(rank, device=h.device, dtype=torch.float32)
        logdet = _safe_psd_logdet(eye_r + float(snr) * gram, base_eps=eps)
        max_cap = float(rank) * math.log1p(float(snr))
        cap = (logdet / max_cap).clamp(0.0, 1.0)

        with torch.no_grad():
            eigs = torch.linalg.eigvalsh(0.5 * (gram + gram.t())).clamp(0.0, 1.0)
            mean_power = eigs.mean()
            q_len = max(1, rank // 4)
            weak_q = eigs[:q_len].mean()
        return cap, mean_power, weak_q


def conditional_cross_stream_capacity(
    h_stream: torch.Tensor,
    z_context: torch.Tensor,
    *,
    ridge: float = 1e-2,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """G-SADL Cross-Stream Conditional Residual Excitation `F_exc(H_b | sg(Z_a)) ∈ [0, 1]`.

    Removes the linear best-predictor of stream `H_b` from detached sibling stream `Z_a`:
      `H_{b|a} = H_b - (H_b_c^T Z_a_c)(Z_a_c^T Z_a_c + ridge*scale*I)^{-1} Z_a_c`
    and measures the remaining unique excitation capacity relative to `H_b`'s total uncentered
    energy `E[H_b^2]`.
    - Drops -> `0` if stream `H_b` collapses into a redundant linear copy of `Z_a` (or onto a cone).
    - Stays high when `H_b` preserves genuine modality/stream-unique variation (e.g., action semantics
      independent of entity/scene boilerplate).
    Zero trainable parameters!
    """
    if not (0.0 < ridge < 1.0) or snr <= 0.0 or eps <= 0.0:
        raise ValueError("Invalid conditional cross-stream parameters")
    with torch.autocast(device_type=h_stream.device.type, enabled=False):
        h = _flatten_2d(h_stream)
        z = _flatten_2d(z_context.detach())
        if h.size(0) != z.size(0):
            raise ValueError(f"Aligned samples required: h={h.size(0)} vs z={z.size(0)}")
        n, d_h = h.shape
        if n < 2:
            z0 = h.new_zeros(())
            return z0, z0
        hc = h - h.mean(dim=0, keepdim=True)
        zc = z - z.mean(dim=0, keepdim=True)
        denom = float(n)
        cov_h = (hc.t() @ hc) / denom
        cov_z = (zc.t() @ zc) / denom
        cov_hz = (hc.t() @ zc) / denom

        scale_z = cov_z.diagonal().mean().clamp_min(eps)
        eye_z = torch.eye(z.size(1), device=h.device, dtype=torch.float32)
        chol_z = _safe_cholesky(cov_z + float(ridge) * scale_z * eye_z, base_eps=eps)
        # Explained covariance: `Sigma_{HZ} (Sigma_Z + rI)^{-1} Sigma_{ZH}`
        w_hz = torch.linalg.solve_triangular(chol_z, cov_hz.t(), upper=False)  # [d_z, d_h]
        explained = w_hz.t() @ w_hz  # [d_h, d_h]
        # Conditional residual covariance `Cov(H_b | Z_a)` = Schur complement (PSD guaranteed by ridge!)
        cov_cond = cov_h - explained
        cov_cond = 0.5 * (cov_cond + cov_cond.t())

        total_energy = h.square().mean().clamp_min(eps)
        rel_cond = cov_cond / total_energy
        eye_h = torch.eye(d_h, device=h.device, dtype=torch.float32)
        logdet = _safe_psd_logdet(eye_h + float(snr) * rel_cond, base_eps=eps)
        max_cap = float(d_h) * math.log1p(float(snr))
        cap = (logdet / max_cap).clamp(0.0, 1.0)
        unique_energy_frac = (cov_cond.diagonal().clamp_min(0.0).mean() / total_energy).clamp(0.0, 1.0)
        return cap, unique_energy_frac


# ---------------------------------------------------------------------------
# Exact SADL (`arXiv:2611.21596`) & Generalized Multi-Stream Temporal `G-SADL`
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GSADLConfig:
    mode: str = "gsadl_full"  # "none" | "sadl_enc" | "gsadl_full"
    snr: float = 9.0
    ridge: float = 1e-3
    cross_ridge: float = 1e-2
    demand_alpha: float = 0.5
    eps: float = 1e-6
    bridge_weight: float = 0.50
    action_bridge_weight: float = 0.25
    cross_stream_weight: float = 0.20
    cross_demand_ratio: float = 0.65
    temporal_weight: float = 0.25
    temporal_demand_ratio: float = 0.85


class SADLSupplyDemandLoss(nn.Module):
    """Exact single-stream one-sided SADL regularizer (`reference_excitation_free_energy`, 0 params).

    Demand `q = q_reg^(1-alpha) * q_exc^alpha` (strictly detached from endpoint `Z`),
    Supply `k = min(k_exc(H), k_tr(H, sg(Z)))`,
    Loss   `S = [log(q + eps) - log(k + eps)]_+^2` (EXACT `0.0` whenever `k >= q`!).
    """

    def __init__(
        self,
        *,
        snr: float = 9.0,
        ridge: float = 1e-3,
        demand_alpha: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.snr = float(snr)
        self.ridge = float(ridge)
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)

    def forward(
        self,
        h_pre: torch.Tensor,
        z_post: torch.Tensor,
        *,
        demand_loss: Optional[torch.Tensor] = None,
        collapse_ref_d0: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=h_pre.device.type, enabled=False):
            k_exc, h_centered_frac = relative_excitation_capacity(
                h_pre.float(), snr=self.snr, eps=self.eps
            )
            k_tr, canon_mean_p, canon_weak_q = canonical_transmission_capacity(
                h_pre.float(),
                z_post.detach().float(),
                ridge=self.ridge,
                snr=self.snr,
                eps=self.eps,
                detach_target=True,
            )
            k_supply = torch.minimum(k_exc, k_tr)

            with torch.no_grad():
                q_exc_raw, z_centered_frac = relative_excitation_capacity(
                    z_post.detach().float(), snr=self.snr, eps=self.eps
                )
                # RMSNorm/L2Norm generalization of SADL (`arXiv:2611.21596 §5`):
                # Under BN (`mean(Z)==0`), `F_marg(Z) == F_exc(Z)` identically.
                # Under RMSNorm (`mean(Z)!=0` on a shared cone), `F_marg(Z)` preserves the true
                # centered rank demand without sharing the encoder's cone-attenuation blind spot,
                # while `k_exc = F_exc(H_pre)` (uncentered energy) penalizes the cone directly!
                q_shape = marginal_shape_capacity(
                    z_post.detach().float(), snr=self.snr, eps=self.eps
                )
                q_exc = torch.maximum(q_exc_raw, q_shape)
                if demand_loss is not None:
                    d_ratio = (demand_loss.detach().float() / max(self.eps, float(collapse_ref_d0))).clamp_min(0.0)
                    q_reg = torch.exp(-d_ratio).clamp(0.0, 1.0)
                    q_demand = q_reg.pow(1.0 - self.demand_alpha) * q_exc.pow(self.demand_alpha)
                else:
                    q_reg = q_exc.new_ones(())
                    q_demand = q_exc

            log_gap = F.relu(torch.log(q_demand + self.eps) - torch.log(k_supply + self.eps))
            loss_s = log_gap.square()
            active = (k_supply.detach() < q_demand.detach()).to(torch.float32)

        return {
            "loss": loss_s,
            "log_gap": log_gap.detach(),
            "active": active,
            "q_demand": q_demand.detach(),
            "q_reg": q_reg.detach(),
            "q_exc": q_exc.detach(),
            "k_supply": k_supply.detach(),
            "k_exc": k_exc.detach(),
            "k_tr": k_tr.detach(),
            "supply_margin": (k_supply - q_demand).detach(),
            "h_centered_frac": h_centered_frac.detach(),
            "z_centered_frac": z_centered_frac.detach(),
            "canon_mean_power": canon_mean_p.detach(),
            "canon_weak_quartile": canon_weak_q.detach(),
        }


class GSADLWorldModelRegularizer(nn.Module):
    """Unified zero-parameter `G-SADL` coordinator across State, Action, Cross-Stream, and Temporal Rollout."""

    def __init__(self, cfg: Optional[GSADLConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else GSADLConfig()
        self.stream_sadl = SADLSupplyDemandLoss(
            snr=self.cfg.snr,
            ridge=self.cfg.ridge,
            demand_alpha=self.cfg.demand_alpha,
            eps=self.cfg.eps,
        )

    def forward(
        self,
        *,
        h_state_pre: torch.Tensor,
        z_state_post: torch.Tensor,
        sigreg_state_loss: torch.Tensor,
        collapse_ref_d0: float = 1.0,
        h_act_pre: Optional[torch.Tensor] = None,
        a_post: Optional[torch.Tensor] = None,
        sigreg_act_loss: Optional[torch.Tensor] = None,
        h_act_aligned_pre: Optional[torch.Tensor] = None,
        z_state_aligned_post: Optional[torch.Tensor] = None,
        u_dyn_penult: Optional[torch.Tensor] = None,
        z_hat_step1: Optional[torch.Tensor] = None,
        rollout_traj: Optional[Sequence[torch.Tensor]] = None,
        z_target_ref: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        mode = str(self.cfg.mode)
        zero = h_state_pre.new_zeros((), dtype=torch.float32)

        # Always compute read-only encoder diagnostics even in `mode == "none"` for honest monitoring!
        if mode == "none":
            with torch.no_grad():
                enc = self.stream_sadl(
                    h_state_pre, z_state_post, demand_loss=sigreg_state_loss, collapse_ref_d0=collapse_ref_d0
                )
            return {
                "loss_total": zero,
                "loss_enc": zero,
                "loss_act": zero,
                "loss_cross": zero,
                "loss_temp": zero,
                "metrics": {
                    "enc_q_demand": float(enc["q_demand"].item()),
                    "enc_k_supply": float(enc["k_supply"].item()),
                    "enc_k_exc": float(enc["k_exc"].item()),
                    "enc_k_tr": float(enc["k_tr"].item()),
                    "enc_margin": float(enc["supply_margin"].item()),
                    "enc_h_centered_frac": float(enc["h_centered_frac"].item()),
                    "enc_active": float(enc["active"].item()),
                    "act_k_supply": 0.0,
                    "cross_k_cond": 0.0,
                    "temp_k_supply": 0.0,
                },
            }

        # 1. Primary State Encoder Supply-Demand (`SADL-Enc`)
        enc = self.stream_sadl(
            h_state_pre, z_state_post, demand_loss=sigreg_state_loss, collapse_ref_d0=collapse_ref_d0
        )
        loss_enc = float(self.cfg.bridge_weight) * enc["loss"]
        loss_act = zero
        loss_cross = zero
        loss_temp = zero

        metrics: dict[str, float] = {
            "enc_q_demand": float(enc["q_demand"].item()),
            "enc_k_supply": float(enc["k_supply"].item()),
            "enc_k_exc": float(enc["k_exc"].item()),
            "enc_k_tr": float(enc["k_tr"].item()),
            "enc_margin": float(enc["supply_margin"].item()),
            "enc_h_centered_frac": float(enc["h_centered_frac"].item()),
            "enc_active": float(enc["active"].item()),
            "act_k_supply": 0.0,
            "act_margin": 0.0,
            "cross_k_cond": 0.0,
            "cross_unique_frac": 0.0,
            "temp_k_supply": 0.0,
            "temp_k_exc": 0.0,
            "temp_k_tr": 0.0,
            "temp_margin": 0.0,
        }

        if mode == "gsadl_full":
            # 2a. Secondary Stream (Action/Intervention) Supply-Demand (`SADL-Act`)
            if h_act_pre is not None and a_post is not None:
                act_res = self.stream_sadl(
                    h_act_pre, a_post, demand_loss=sigreg_act_loss, collapse_ref_d0=collapse_ref_d0
                )
                loss_act = float(self.cfg.action_bridge_weight) * act_res["loss"]
                metrics["act_k_supply"] = float(act_res["k_supply"].item())
                metrics["act_margin"] = float(act_res["supply_margin"].item())

            # 2b. Cross-Stream Conditional Non-Redundancy Supply (`H_a | sg(Z_s)`)
            if h_act_aligned_pre is not None and z_state_aligned_post is not None:
                k_cond, uniq_frac = conditional_cross_stream_capacity(
                    h_act_aligned_pre.float(),
                    z_state_aligned_post.detach().float(),
                    ridge=self.cfg.cross_ridge,
                    snr=self.cfg.snr,
                    eps=self.cfg.eps,
                )
                with torch.no_grad():
                    q_act_ref = marginal_shape_capacity(
                        (a_post if a_post is not None else h_act_aligned_pre).detach().float(),
                        snr=self.cfg.snr,
                        eps=self.cfg.eps,
                    )
                    q_cross = float(self.cfg.cross_demand_ratio) * q_act_ref
                gap_cross = F.relu(torch.log(q_cross + self.cfg.eps) - torch.log(k_cond + self.cfg.eps))
                loss_cross = float(self.cfg.cross_stream_weight) * gap_cross.square()
                metrics["cross_k_cond"] = float(k_cond.detach().item())
                metrics["cross_unique_frac"] = float(uniq_frac.detach().item())

            # 3. Temporally Structured Nonlinear Rollout Supply (`G-SADL-Temp`)
            if z_target_ref is not None and (rollout_traj is not None or (u_dyn_penult is not None and z_hat_step1 is not None)):
                with torch.no_grad():
                    q_ref = marginal_shape_capacity(
                        z_target_ref.detach().float(), snr=self.cfg.snr, eps=self.cfg.eps
                    )
                    q_temp = float(self.cfg.temporal_demand_ratio) * q_ref

                temp_caps: list[torch.Tensor] = []
                k_roll_min: Optional[torch.Tensor] = None
                if rollout_traj is not None and len(rollout_traj) > 1:
                    # Evaluate excitation on every predicted rollout horizon `h = 1..H`
                    step_caps = [
                        relative_excitation_capacity(zh.float(), snr=self.cfg.snr, eps=self.cfg.eps)[0]
                        for zh in rollout_traj[1:]
                    ]
                    k_roll_min = torch.stack(step_caps, dim=0).min()
                    temp_caps.append(k_roll_min)
                    metrics["temp_k_exc"] = float(k_roll_min.detach().item())

                k_dyn_tr: Optional[torch.Tensor] = None
                if u_dyn_penult is not None and z_hat_step1 is not None:
                    # Nonlinear penultimate dynamics activation `U_dyn -> sg(Z_hat_1)` transmission
                    k_dyn_tr, _, _ = canonical_transmission_capacity(
                        u_dyn_penult.float(),
                        z_hat_step1.detach().float(),
                        ridge=self.cfg.ridge,
                        snr=self.cfg.snr,
                        eps=self.cfg.eps,
                        detach_target=True,
                    )
                    temp_caps.append(k_dyn_tr)
                    metrics["temp_k_tr"] = float(k_dyn_tr.detach().item())

                if temp_caps:
                    k_temp = temp_caps[0] if len(temp_caps) == 1 else torch.minimum(temp_caps[0], temp_caps[1])
                    gap_temp = F.relu(torch.log(q_temp + self.cfg.eps) - torch.log(k_temp + self.cfg.eps))
                    loss_temp = float(self.cfg.temporal_weight) * gap_temp.square()
                    metrics["temp_k_supply"] = float(k_temp.detach().item())
                    metrics["temp_margin"] = float((k_temp - q_temp).detach().item())

        loss_total = loss_enc + loss_act + loss_cross + loss_temp
        return {
            "loss_total": loss_total,
            "loss_enc": loss_enc,
            "loss_act": loss_act,
            "loss_cross": loss_cross,
            "loss_temp": loss_temp,
            "metrics": metrics,
        }


class GSADLOnlineMonitor:
    """Zero-param online collapse-anticipation tracker across training steps."""

    def __init__(self, alert_margin: float = -0.10, alert_centered_frac: float = 0.05) -> None:
        self.alert_margin = float(alert_margin)
        self.alert_centered_frac = float(alert_centered_frac)
        self.history: list[dict[str, float]] = []

    def update(self, step: int, metrics: dict[str, float]) -> dict[str, Any]:
        margin = float(metrics.get("enc_margin", 0.0))
        c_frac = float(metrics.get("enc_h_centered_frac", 1.0))
        alert = (margin < self.alert_margin) or (c_frac < self.alert_centered_frac)
        rec = {"step": float(step), "alert": 1.0 if alert else 0.0, **metrics}
        self.history.append(rec)
        return {"step": int(step), "collapse_alert": bool(alert), "enc_margin": margin, "h_centered_frac": c_frac}

    def summary(self) -> dict[str, Any]:
        if not self.history:
            return {"n_logged": 0, "alert_steps": 0, "final_enc_k_supply": 0.0, "final_enc_margin": 0.0}
        last = self.history[-1]
        min_k = min(r.get("enc_k_supply", 1.0) for r in self.history)
        alerts = sum(1 for r in self.history if r.get("alert", 0.0) > 0.5)
        return {
            "n_logged": len(self.history),
            "alert_steps": int(alerts),
            "min_enc_k_supply": round(float(min_k), 6),
            "final_enc_q_demand": round(float(last.get("enc_q_demand", 0.0)), 6),
            "final_enc_k_supply": round(float(last.get("enc_k_supply", 0.0)), 6),
            "final_enc_k_exc": round(float(last.get("enc_k_exc", 0.0)), 6),
            "final_enc_k_tr": round(float(last.get("enc_k_tr", 0.0)), 6),
            "final_enc_margin": round(float(last.get("enc_margin", 0.0)), 6),
            "final_enc_h_centered_frac": round(float(last.get("enc_h_centered_frac", 0.0)), 6),
            "final_act_k_supply": round(float(last.get("act_k_supply", 0.0)), 6),
            "final_cross_k_cond": round(float(last.get("cross_k_cond", 0.0)), 6),
            "final_temp_k_supply": round(float(last.get("temp_k_supply", 0.0)), 6),
        }
