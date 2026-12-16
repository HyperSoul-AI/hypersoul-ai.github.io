#!/usr/bin/env python3
"""Public-Benchmark 10-Seed RMSNorm Anti-Collapse Evaluation: SIGReg vs Raw SADL vs G-SADL.

ZERO self-built synthetic data — 100% official HuggingFace public datasets:
  1. `mteb/banking77` (official 9,993 train / 3,076 test, 77 fine-grained intent classes)
  2. `sentence-transformers/stsb` (official 1,379 test pairs, zero-shot cosine Spearman rho)

Tests Theorem 1 (RMSNorm Demand Dead-Zone & Shared-Cone Masking of BatchNorm-SADL) on a
100% frozen 1.88B RMSNorm LLM (`Lume-2B` base weights, Layer-20 hidden sequences behind `.detach()`):
  - Self-supervised JEPA objective ONLY (ZERO labels touched during representation learning!):
    two stochastic masked token-span views `(H_1, H_2)` of each real `banking77/train` sentence,
    symmetric latent predictor `f_pred(z_1) -> sg(z_2)` on pure-linear `z = RMSNorm(W h)` (`d_z=128`).
  - Exact 0.000000% parameter-matched 4-arm comparison x 10 independent seeds across two regimes
    (`stress lambda=0.10` and `standard lambda=1.00`):
      (a) `jepa_only` (no regularizer -> collapse control)
      (b) `sigreg_only` (LeJEPA endpoint covariance isotropy)
      (c) `raw_sadl` (BatchNorm-SADL linear demand `clip(1 - D/D0, 0, 1)` + uncentered `F_exc`)
      (d) `gsadl` (Boltzmann RMSNorm demand `exp(-D/2)` + centered `F_marg` + cross-view transmission)
  - Downstream evaluation on 100% frozen learned `z` (zero backprop into projector):
      * Official `Banking77` 77-class linear probe accuracy (`3,076` official test set)
      * Official `STS-B` zero-shot cosine Spearman rho (`1,379` official test pairs)
      * Pre-norm & post-norm effective rank (`erank`, `erank_ratio`), condition number (`kappa_active`),
        and exact measured fraction of steps where `raw_sadl` clamps `q_reg == 0` (dead-zone!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import spearmanr

_HERE = pathlib.Path(__file__).resolve().parent
for _cand in (
    _HERE,
    _HERE.parent.parent,
    _HERE.parent.parent / "m5_graft",
    _HERE.parent.parent / "northstar_chat",
    _HERE.parent.parent / "northstar_v3",
    _HERE.parent / "pillar11_gsadl_world_model",
    _HERE.parent / "m5_graft",
    _HERE.parent / "northstar_chat",
    _HERE.parent / "northstar_v3",
    _HERE.parent / "lume_sleep_v1",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import gsadl_loss as gsadl  # type: ignore
import m5_qwen35_real as q35  # type: ignore
import run_lume_sleep_v1 as slp_run  # type: ignore

SCHEMA_VERSION = "PUBLIC_RMSNORM_GSADL_V1"


def _sha256_texts(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


@torch.no_grad()
def extract_frozen_l20_sequences(
    bb: nn.Module,
    tok: Any,
    texts: list[str],
    device: torch.device,
    *,
    read_layer: int = 20,
    max_len: int = 48,
    batch_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract real frozen 1.88B RMSNorm Layer-20 hidden tensors `[N, max_len, d_model]` (bf16 CPU) + mask."""
    bb.eval()
    n = len(texts)
    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
    # Infer d_model from first sample
    captured: list[torch.Tensor] = []

    def _hk(_m: nn.Module, inp: Any, _out: Any) -> None:
        t = inp[0] if isinstance(inp, tuple) else inp
        captured.append(t.detach())

    handle = bb.layers[int(read_layer)].post_attention_layernorm.register_forward_hook(_hk)
    h_chunks: list[torch.Tensor] = []
    m_chunks: list[torch.Tensor] = []
    try:
        for i in range(0, n, batch_size):
            batch_txts = texts[i : i + batch_size]
            id_rows: list[list[int]] = []
            for t in batch_txts:
                ids = tok.encode(t, allow_special=False)[:max_len]
                if not ids:
                    ids = [3]
                id_rows.append(ids)
            bsz = len(id_rows)
            max_t = max(len(r) for r in id_rows)
            id_t = torch.full((bsz, max_t), pad_id, dtype=torch.long, device=device)
            m_t = torch.zeros((bsz, max_t), dtype=torch.bool, device=device)
            for j, r in enumerate(id_rows):
                id_t[j, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
                m_t[j, : len(r)] = True
            captured.clear()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                bb(id_t, fast=True)
            h_b = captured[-1].detach().to(dtype=torch.bfloat16)  # [B, max_t, d_model]
            # Pad sequence axis to fixed max_len for fast GPU indexing
            if max_t < max_len:
                h_pad = torch.zeros((bsz, max_len, h_b.shape[-1]), dtype=torch.bfloat16, device="cpu")
                m_pad = torch.zeros((bsz, max_len), dtype=torch.bool, device="cpu")
                h_pad[:, :max_t, :] = h_b.cpu()
                m_pad[:, :max_t] = m_t.cpu()
            else:
                h_pad = h_b[:, :max_len, :].cpu()
                m_pad = m_t[:, :max_len].cpu()
            h_chunks.append(h_pad)
            m_chunks.append(m_pad)
    finally:
        handle.remove()
    return torch.cat(h_chunks, dim=0), torch.cat(m_chunks, dim=0)


def _sample_two_masked_views(
    h_seq: torch.Tensor,
    mask: torch.Tensor,
    *,
    drop_prob: float = 0.45,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create two genuinely distinct masked token-span views `(v1, v2)` from real Layer-20 sequences."""
    # h_seq: [B, T, D] float32, mask: [B, T] bool
    B, T, _ = h_seq.shape
    m_f = mask.float()
    keep1 = (torch.rand((B, T), device=h_seq.device) > drop_prob).float() * m_f
    keep2 = (torch.rand((B, T), device=h_seq.device) > drop_prob).float() * m_f
    # Fallback to full mask if any row dropped all tokens
    empty1 = keep1.sum(dim=1, keepdim=True) < 0.5
    empty2 = keep2.sum(dim=1, keepdim=True) < 0.5
    keep1 = torch.where(empty1, m_f, keep1)
    keep2 = torch.where(empty2, m_f, keep2)
    v1 = (h_seq * keep1.unsqueeze(-1)).sum(dim=1) / keep1.sum(dim=1, keepdim=True).clamp_min(1.0)
    v2 = (h_seq * keep2.unsqueeze(-1)).sum(dim=1) / keep2.sum(dim=1, keepdim=True).clamp_min(1.0)
    return v1, v2


def _mean_pool(h_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m_f = mask.float().unsqueeze(-1)
    return (h_seq.float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)


class PublicRMSNormJEPA(nn.Module):
    """Exact 0.000000% parameter-matched pure-linear RMSNorm projector + lightweight JEPA predictor."""

    def __init__(self, d_in: int = 2048, d_z: int = 128, d_pred: int = 256) -> None:
        super().__init__()
        self.norm_in = nn.RMSNorm(d_in)
        self.proj = nn.Linear(d_in, d_z, bias=True)
        self.out_norm = nn.RMSNorm(d_z)
        self.pred_fc1 = nn.Linear(d_z, d_pred)
        self.pred_fc2 = nn.Linear(d_pred, d_z)

    def encode_with_pre(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_pre = self.proj(self.norm_in(x.float()))
        z_post = self.out_norm(h_pre)
        return z_post, h_pre

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.pred_fc2(F.silu(self.pred_fc1(z)))


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    zf = z.float()
    n, d = zf.shape
    mu = zf.mean(dim=0, keepdim=True)
    zc = zf - mu
    cov = (zc.t() @ zc) / float(max(1, n - 1))
    eye = torch.eye(d, device=zf.device, dtype=torch.float32)
    return (cov - eye).pow(2).sum() / float(d) + mu.pow(2).mean()


@torch.no_grad()
def compute_spectrum(z: torch.Tensor) -> dict[str, float]:
    zf = z.detach().float().cpu()
    n, d = zf.shape
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.t() @ zc) / float(max(1, n - 1))
    eig = torch.flip(torch.linalg.eigvalsh(cov.double()).clamp_min(0.0), dims=[0])
    s = float(eig.sum().item())
    if s > 1e-12:
        p = (eig / s).clamp_min(1e-12)
        erank = float(math.exp(-float((p * p.log()).sum().item())))
    else:
        erank = 1.0
    active_r = max(2, min(d, n // 2))
    kappa_active = (float(eig[0].item()) + 1e-4) / (float(eig[active_r - 1].item()) + 1e-4)
    return {
        "erank": round(erank, 4),
        "erank_ratio": round(erank / float(min(n - 1, d)), 5),
        "kappa_active": round(kappa_active, 3),
    }


def eval_frozen_linear_probe(
    z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    z_te: torch.Tensor,
    y_te: torch.Tensor,
    n_classes: int,
    device: torch.device,
) -> float:
    """Deterministic L2-regularized multinomial linear probe on 100% frozen JEPA embeddings."""
    torch.manual_seed(0)
    z_tr_d = F.normalize(z_tr.detach().float(), dim=-1, eps=1e-6).to(device)
    z_te_d = F.normalize(z_te.detach().float(), dim=-1, eps=1e-6).to(device)
    y_tr_d = y_tr.to(device)
    y_te_d = y_te.to(device)
    clf = nn.Linear(z_tr_d.shape[-1], n_classes).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-2, weight_decay=1e-4)
    bs = 512
    n = z_tr_d.shape[0]
    g = torch.Generator(device=device).manual_seed(0)
    clf.train()
    for _epoch in range(40):
        perm = torch.randperm(n, generator=g, device=device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            logits = clf(z_tr_d[idx])
            loss = F.cross_entropy(logits, y_tr_d[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    clf.eval()
    with torch.no_grad():
        preds = clf(z_te_d).argmax(dim=-1)
        acc = float((preds == y_te_d).float().mean().item())
    return acc


def train_and_eval_one(
    arm: str,
    lam: float,
    seed: int,
    *,
    h_tr: torch.Tensor,
    m_tr: torch.Tensor,
    y_tr: torch.Tensor,
    h_te: torch.Tensor,
    m_te: torch.Tensor,
    y_te: torch.Tensor,
    h_s1: torch.Tensor,
    m_s1: torch.Tensor,
    h_s2: torch.Tensor,
    m_s2: torch.Tensor,
    stsb_scores: list[float],
    device: torch.device,
    steps: int = 600,
    batch_size: int = 256,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    d_in = int(h_tr.shape[-1])
    model = PublicRMSNormJEPA(d_in=d_in, d_z=128, d_pred=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    n_tr = h_tr.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed + 17)
    deadzone_hits = 0
    q_reg_vals: list[float] = []
    sadl_barrier_vals: list[float] = []

    model.train()
    for _step in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,), generator=g)
        hb = h_tr[idx].to(device, non_blocking=True).float()
        mb = m_tr[idx].to(device, non_blocking=True)
        v1, v2 = _sample_two_masked_views(hb, mb, drop_prob=0.45)

        z1, hp1 = model.encode_with_pre(v1)
        z2, hp2 = model.encode_with_pre(v2)
        p1 = model.predict(z1)
        p2 = model.predict(z2)
        jepa_loss = 0.5 * (
            F.mse_loss(p1, z2.detach()) + F.mse_loss(p2, z1.detach())
        )

        loss = jepa_loss
        if arm == "sigreg_only":
            d1 = sigreg_loss(z1)
            d2 = sigreg_loss(z2)
            loss = loss + lam * 0.5 * (d1 + d2)
        elif arm == "raw_sadl":
            # Exact BatchNorm-SADL (arXiv:2611.21596): linear demand q_reg = clip(1 - D/D0, 0, 1), uncentered F_exc
            d1 = sigreg_loss(z1)
            d2 = sigreg_loss(z2)
            d_mean = 0.5 * (d1 + d2)

            def _raw_sadl_one(hp: torch.Tensor, zp: torch.Tensor, dl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                ke, _ = gsadl.relative_excitation_capacity(hp.float(), snr=9.0, eps=1e-6)
                kt, _, _ = gsadl.canonical_transmission_capacity(
                    hp.float(), zp.detach().float(), ridge=1e-3, snr=9.0, eps=1e-6, detach_target=True
                )
                ks = torch.minimum(ke, kt)
                with torch.no_grad():
                    qe, _ = gsadl.relative_excitation_capacity(zp.detach().float(), snr=9.0, eps=1e-6)
                    qr = (1.0 - dl.detach().float() / 1.0).clamp(0.0, 1.0)
                    qd = qr.pow(0.5) * qe.pow(0.5)
                gap = F.relu(torch.log(qd + 1e-6) - torch.log(ks + 1e-6))
                return gap.square(), qr

            b1, q1 = _raw_sadl_one(hp1, z1, d1)
            b2, q2 = _raw_sadl_one(hp2, z2, d2)
            q_val = 0.5 * (float(q1.item()) + float(q2.item()))
            q_reg_vals.append(q_val)
            if q_val <= 1e-6:
                deadzone_hits += 1
            bar = 0.5 * (b1 + b2)
            sadl_barrier_vals.append(float(bar.item()))
            loss = loss + lam * d_mean + 0.5 * bar
        elif arm == "gsadl":
            # Zero-parameter G-SADL on RMSNorm hypersphere: Boltzmann demand exp(-D/2) + centered F_marg + cross-view transmission
            d1 = sigreg_loss(z1)
            d2 = sigreg_loss(z2)
            d_mean = 0.5 * (d1 + d2)
            sadl_mod = gsadl.SADLSupplyDemandLoss(snr=9.0, ridge=1e-3, demand_alpha=0.5, eps=1e-6)
            o1 = sadl_mod(hp1, z1, demand_loss=d1, collapse_ref_d0=2.0)
            o2 = sadl_mod(hp2, z2, demand_loss=d2, collapse_ref_d0=2.0)
            # Cross-view transmission supply: pre-norm view 1 must preserve predictive info for post-norm view 2
            kt12, _, _ = gsadl.canonical_transmission_capacity(
                hp1.float(), z2.detach().float(), ridge=1e-3, snr=9.0, eps=1e-6, detach_target=True
            )
            kt21, _, _ = gsadl.canonical_transmission_capacity(
                hp2.float(), z1.detach().float(), ridge=1e-3, snr=9.0, eps=1e-6, detach_target=True
            )
            b_cross = 0.5 * (
                F.relu(torch.log(o2["q_demand"] + 1e-6) - torch.log(kt12 + 1e-6)).square()
                + F.relu(torch.log(o1["q_demand"] + 1e-6) - torch.log(kt21 + 1e-6)).square()
            )
            q_val = 0.5 * (float(o1["q_reg"].item()) + float(o2["q_reg"].item()))
            q_reg_vals.append(q_val)
            if q_val <= 1e-6:
                deadzone_hits += 1
            bar = 0.5 * (o1["loss"] + o2["loss"]) + 0.25 * b_cross
            sadl_barrier_vals.append(float(bar.item()))
            loss = loss + lam * d_mean + 0.5 * bar

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        def _encode_all(h_all: torch.Tensor, m_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            zs, hps = [], []
            for i in range(0, h_all.shape[0], 512):
                x = _mean_pool(h_all[i : i + 512].to(device), m_all[i : i + 512].to(device))
                z_b, hp_b = model.encode_with_pre(x)
                zs.append(z_b.cpu())
                hps.append(hp_b.cpu())
            return torch.cat(zs, dim=0), torch.cat(hps, dim=0)

        z_tr, _ = _encode_all(h_tr, m_tr)
        z_te, hp_te = _encode_all(h_te, m_te)
        z_s1, _ = _encode_all(h_s1, m_s1)
        z_s2, _ = _encode_all(h_s2, m_s2)

        cos_stsb = (
            F.normalize(z_s1, dim=-1, eps=1e-6) * F.normalize(z_s2, dim=-1, eps=1e-6)
        ).sum(dim=-1).numpy()
        rho = float(spearmanr(cos_stsb, stsb_scores).statistic)
        if not math.isfinite(rho):
            rho = 0.0

    b77_acc = eval_frozen_linear_probe(z_tr, y_tr, z_te, y_te, n_classes=77, device=device)
    spec_pre = compute_spectrum(hp_te)
    spec_post = compute_spectrum(z_te)

    return {
        "arm": arm,
        "lambda": float(lam),
        "seed": int(seed),
        "banking77_linear_probe_acc": round(b77_acc, 5),
        "stsb_zeroshot_spearman": round(rho, 5),
        "pre_erank": spec_pre["erank"],
        "pre_erank_ratio": spec_pre["erank_ratio"],
        "pre_kappa_active": spec_pre["kappa_active"],
        "post_erank": spec_post["erank"],
        "post_erank_ratio": spec_post["erank_ratio"],
        "post_kappa_active": spec_post["kappa_active"],
        "q_reg_deadzone_frac": round(deadzone_hits / float(max(1, steps)), 5),
        "q_reg_mean": round(sum(q_reg_vals) / max(1, len(q_reg_vals)), 5) if q_reg_vals else 0.0,
        "barrier_mean": round(sum(sadl_barrier_vals) / max(1, len(sadl_barrier_vals)), 5) if sadl_barrier_vals else 0.0,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _ms(k: str) -> dict[str, float]:
        vals = [float(r[k]) for r in rows]
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return {"mean": round(m, 5), "std": round(s, 5)}

    return {
        "n_seeds": len(rows),
        "banking77_acc": _ms("banking77_linear_probe_acc"),
        "stsb_spearman": _ms("stsb_zeroshot_spearman"),
        "pre_erank": _ms("pre_erank"),
        "pre_kappa_active": _ms("pre_kappa_active"),
        "post_erank": _ms("post_erank"),
        "post_kappa_active": _ms("post_kappa_active"),
        "q_reg_deadzone_frac": _ms("q_reg_deadzone_frac"),
        "q_reg_mean": _ms("q_reg_mean"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-root", default="/root/hypersoul_td/m5_weights")
    ap.add_argument("--preset", default="Qwen3.5-2B")
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    q35.m5.ensure_fast_ops()

    print("[Public-RMSNorm-GSADL] Loading official HuggingFace datasets (mteb/banking77 & sentence-transformers/stsb)...", flush=True)
    b77 = load_dataset("mteb/banking77")
    stsb = load_dataset("sentence-transformers/stsb")

    tr_txts = [str(x["text"]) for x in b77["train"]]
    tr_y = torch.tensor([int(x["label"]) for x in b77["train"]], dtype=torch.long)
    te_txts = [str(x["text"]) for x in b77["test"]]
    te_y = torch.tensor([int(x["label"]) for x in b77["test"]], dtype=torch.long)

    s1_txts = [str(x["sentence1"]) for x in stsb["test"]]
    s2_txts = [str(x["sentence2"]) for x in stsb["test"]]
    stsb_scores = [float(x["score"]) for x in stsb["test"]]

    # Verify zero train/test leakage audit
    overlap_b77 = len(set(tr_txts) & set(te_txts))
    print(f"  Banking77 train={len(tr_txts)} test={len(te_txts)} exact_overlap={overlap_b77} | STS-B test={len(s1_txts)}", flush=True)

    wdir = str(pathlib.Path(args.weights_root) / args.preset)
    if not pathlib.Path(wdir).is_dir():
        wdir = str(args.weights_root)
    tok = slp_run.load_tokenizer_for_preset(args.preset, wdir)
    bb, _ = q35.load_hf_qwen35_into_backbone(wdir, args.preset, dtype=torch.bfloat16)
    bb = bb.to(device).eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    bb_params = sum(p.numel() for p in bb.parameters())

    print("[Public-RMSNorm-GSADL] Extracting frozen Layer-20 hidden sequences once (100% frozen 1.88B backbone)...", flush=True)
    h_tr, m_tr = extract_frozen_l20_sequences(bb, tok, tr_txts, device, read_layer=20, max_len=48, batch_size=128)
    h_te, m_te = extract_frozen_l20_sequences(bb, tok, te_txts, device, read_layer=20, max_len=48, batch_size=128)
    h_s1, m_s1 = extract_frozen_l20_sequences(bb, tok, s1_txts, device, read_layer=20, max_len=48, batch_size=128)
    h_s2, m_s2 = extract_frozen_l20_sequences(bb, tok, s2_txts, device, read_layer=20, max_len=48, batch_size=128)

    # Free backbone VRAM so 10-seed sweep runs at max speed
    del bb
    torch.cuda.empty_cache()

    # Raw frozen Layer-20 baseline (no projector at all)
    raw_tr = _mean_pool(h_tr.to(device), m_tr.to(device)).cpu()
    raw_te = _mean_pool(h_te.to(device), m_te.to(device)).cpu()
    raw_s1 = _mean_pool(h_s1.to(device), m_s1.to(device)).cpu()
    raw_s2 = _mean_pool(h_s2.to(device), m_s2.to(device)).cpu()
    raw_b77_acc = eval_frozen_linear_probe(raw_tr, tr_y, raw_te, te_y, n_classes=77, device=device)
    raw_cos = (F.normalize(raw_s1, dim=-1) * F.normalize(raw_s2, dim=-1)).sum(dim=-1).numpy()
    raw_stsb_rho = float(spearmanr(raw_cos, stsb_scores).statistic)
    raw_spec = compute_spectrum(raw_te)
    print(f"  [Frozen L20 Raw 2048D Reference] Banking77={raw_b77_acc*100:.2f}% | STS-B rho={raw_stsb_rho:.4f} | erank={raw_spec['erank']}", flush=True)

    seeds = [8001 + i for i in range(int(args.n_seeds))]
    regimes = [("stress_lam0.10", 0.10), ("std_lam1.00", 1.00)]
    arms = ["jepa_only", "sigreg_only", "raw_sadl", "gsadl"]

    results: dict[str, Any] = {}
    for rname, lam in regimes:
        results[rname] = {"lambda": lam, "arms": {}, "summary": {}}
        print(f"\n=== Regime: {rname} (lambda={lam}, {len(seeds)} seeds) ===", flush=True)
        for arm in arms:
            rows = []
            for sd in seeds:
                row = train_and_eval_one(
                    arm, lam, sd,
                    h_tr=h_tr, m_tr=m_tr, y_tr=tr_y,
                    h_te=h_te, m_te=m_te, y_te=te_y,
                    h_s1=h_s1, m_s1=m_s1, h_s2=h_s2, m_s2=m_s2,
                    stsb_scores=stsb_scores,
                    device=device, steps=int(args.steps), batch_size=256,
                )
                rows.append(row)
            summ = _summarize(rows)
            results[rname]["arms"][arm] = rows
            results[rname]["summary"][arm] = summ
            print(
                f"  {arm:12s} | B77={summ['banking77_acc']['mean']*100:5.2f}±{summ['banking77_acc']['std']*100:4.2f}% "
                f"| STSB={summ['stsb_spearman']['mean']:.4f}±{summ['stsb_spearman']['std']:.4f} "
                f"| pre_erank={summ['pre_erank']['mean']:5.2f} | pre_k={summ['pre_kappa_active']['mean']:6.1f} "
                f"| deadzone={summ['q_reg_deadzone_frac']['mean']*100:5.1f}%",
                flush=True,
            )

    out_doc = {
        "schema_version": SCHEMA_VERSION,
        "backbone_preset": args.preset,
        "backbone_params": bb_params,
        "projector_params": sum(p.numel() for p in PublicRMSNormJEPA(int(h_tr.shape[-1]), 128, 256).parameters()),
        "datasets": {
            "banking77_train_n": len(tr_txts),
            "banking77_test_n": len(te_txts),
            "banking77_test_sha256": _sha256_texts(te_txts),
            "banking77_exact_train_test_overlap": overlap_b77,
            "stsb_test_n": len(s1_txts),
            "stsb_test_sha256": _sha256_texts(s1_txts),
        },
        "frozen_l20_raw_2048d_ref": {
            "banking77_acc": round(raw_b77_acc, 5),
            "stsb_spearman": round(raw_stsb_rho, 5),
            **raw_spec,
        },
        "seeds": seeds,
        "steps_per_seed": int(args.steps),
        "regimes": results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Public-RMSNorm-GSADL] SAVED {out_p} in {out_doc['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
