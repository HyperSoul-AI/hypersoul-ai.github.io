#!/usr/bin/env python3
"""Pure-Lume Shared-Weight Multi-Domain `HyperSoul-V4-Omni` Inference Runtime.

Executes zero-search Bilinear Hadamard `Lume-INTACT-v4` + Bellman `IQE` Quasimetric Lyapunov
planning on the EXACT SAME live `Lume-2B v5-Unified` GPU backbone (`model.backbone`, `fast=False`,
zero external `datasets`/training deps, zero LoRA, zero tree search).

Supports BOTH Official PlanBench domains with ONE single shared-weight module (`0.1611%` of 1.88B):
  - `blocksworld` (4-op IPC PDDL block stacking)
  - `mystery_blocksworld` (anti-memorization obfuscated IPC PDDL: province/planet/craves/attack/feast/overcome/succumb)
Plus zero-label training-goal manifold PCA residual refusal for cyclic / contradictory / Noisy-TV goals.
"""
from __future__ import annotations

import math
import re
import time
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_MYSTERY_ACT_TO_BW = {"attack": "pick-up", "succumb": "put-down", "overcome": "stack", "feast": "unstack"}
_BW_ACT_TO_MYSTERY = {v: k for k, v in _MYSTERY_ACT_TO_BW.items()}


# ---------------------------------------------------------------------------
# Pure Deterministic IPC PDDL Engine (Blocksworld + Mystery Blocksworld)
# ---------------------------------------------------------------------------
def parse_bw_predicates(text: str) -> frozenset[tuple[str, ...]]:
    preds: set[tuple[str, ...]] = set()
    t = text.strip()
    t = re.sub(r"^(current state|goal state)\s*:\s*", "", t, flags=re.I).lower().strip().rstrip(".")
    for p in re.split(r",\s*|\s+and\s+", t):
        p = p.strip().rstrip(".")
        if not p:
            continue
        if p == "the hand is empty":
            preds.add(("handempty",))
        elif m := re.match(r"the (\w+) block is clear$", p):
            preds.add(("clear", m.group(1)))
        elif m := re.match(r"the (\w+) block is on the table$", p):
            preds.add(("ontable", m.group(1)))
        elif m := re.match(r"the (\w+) block is on top of the (\w+) block$", p):
            preds.add(("on", m.group(1), m.group(2)))
        elif m := re.match(r"the hand is holding the (\w+) block$", p):
            preds.add(("holding", m.group(1)))
        else:
            raise ValueError(f"Unrecognized Blocksworld clause: {p!r}")
    return frozenset(preds)


def parse_mystery_predicates(text: str) -> frozenset[tuple[str, ...]]:
    preds: set[tuple[str, ...]] = set()
    t = text.strip()
    t = re.sub(r"^(current state|goal state)\s*:\s*", "", t, flags=re.I).lower().strip().rstrip(".")
    for p in re.split(r",\s*|\s+and\s+", t):
        p = p.strip().rstrip(".")
        if not p:
            continue
        if p == "harmony":
            preds.add(("handempty",))
        elif m := re.match(r"province object (\w+)$", p):
            preds.add(("clear", m.group(1)))
        elif m := re.match(r"planet object (\w+)$", p):
            preds.add(("ontable", m.group(1)))
        elif m := re.match(r"pain object (\w+)$", p):
            preds.add(("holding", m.group(1)))
        elif m := re.match(r"object (\w+) craves object (\w+)$", p):
            preds.add(("on", m.group(1), m.group(2)))
        else:
            raise ValueError(f"Unrecognized Mystery clause: {p!r}")
    return frozenset(preds)


def render_state_for_domain(preds: frozenset[tuple[str, ...]], domain: str, *, is_goal: bool = False) -> str:
    clauses: list[str] = []
    if domain == "blocksworld":
        for p in sorted(preds):
            if p[0] == "clear":
                clauses.append(f"the {p[1]} block is clear")
            elif p[0] == "handempty":
                clauses.append("the hand is empty")
            elif p[0] == "holding":
                clauses.append(f"the hand is holding the {p[1]} block")
            elif p[0] == "on":
                clauses.append(f"the {p[1]} block is on top of the {p[2]} block")
            elif p[0] == "ontable":
                clauses.append(f"the {p[1]} block is on the table")
    else:
        for p in sorted(preds):
            if p[0] == "clear":
                clauses.append(f"province object {p[1]}")
            elif p[0] == "handempty":
                clauses.append("harmony")
            elif p[0] == "holding":
                clauses.append(f"pain object {p[1]}")
            elif p[0] == "on":
                clauses.append(f"object {p[1]} craves object {p[2]}")
            elif p[0] == "ontable":
                clauses.append(f"planet object {p[1]}")
    body = ", ".join(clauses)
    return f"Goal state: {body}." if is_goal else f"Current state: {body}."


def render_action_for_domain(bw_act: tuple[str, ...], domain: str) -> str:
    if domain == "blocksworld":
        op = bw_act[0]
        if op == "pick-up":
            return f"pick up the {bw_act[1]} block"
        if op == "put-down":
            return f"put down the {bw_act[1]} block"
        if op == "stack":
            return f"stack the {bw_act[1]} block on top of the {bw_act[2]} block"
        if op == "unstack":
            return f"unstack the {bw_act[1]} block from on top of the {bw_act[2]} block"
        raise ValueError(bw_act)
    op = _BW_ACT_TO_MYSTERY[bw_act[0]]
    if op == "attack":
        return f"attack object {bw_act[1]}"
    if op == "succumb":
        return f"succumb object {bw_act[1]}"
    if op == "overcome":
        return f"overcome object {bw_act[1]} from object {bw_act[2]}"
    if op == "feast":
        return f"feast object {bw_act[1]} from object {bw_act[2]}"
    raise ValueError(bw_act)


def legal_bw_actions(state: frozenset[tuple[str, ...]]) -> list[tuple[str, ...]]:
    acts: list[tuple[str, ...]] = []
    handempty = ("handempty",) in state
    clears = sorted(p[1] for p in state if p[0] == "clear")
    ontables = {p[1] for p in state if p[0] == "ontable"}
    ons = sorted((p[1], p[2]) for p in state if p[0] == "on")
    holdings = sorted(p[1] for p in state if p[0] == "holding")
    if handempty:
        for x in clears:
            if x in ontables:
                acts.append(("pick-up", x))
        for x, y in ons:
            if x in clears:
                acts.append(("unstack", x, y))
    for x in holdings:
        acts.append(("put-down", x))
        for y in clears:
            if x != y:
                acts.append(("stack", x, y))
    return acts


def apply_bw_action(state: frozenset[tuple[str, ...]], act: tuple[str, ...]) -> Optional[frozenset[tuple[str, ...]]]:
    s = set(state)
    op = act[0]
    if op == "pick-up":
        x = act[1]
        if not {("clear", x), ("ontable", x), ("handempty",)}.issubset(s):
            return None
        s -= {("clear", x), ("ontable", x), ("handempty",)}
        s.add(("holding", x))
    elif op == "put-down":
        x = act[1]
        if ("holding", x) not in s:
            return None
        s.remove(("holding", x))
        s |= {("clear", x), ("ontable", x), ("handempty",)}
    elif op == "stack":
        x, y = act[1], act[2]
        if x == y or not {("holding", x), ("clear", y)}.issubset(s):
            return None
        s -= {("holding", x), ("clear", y)}
        s |= {("on", x, y), ("clear", x), ("handempty",)}
    elif op == "unstack":
        x, y = act[1], act[2]
        if not {("on", x, y), ("clear", x), ("handempty",)}.issubset(s):
            return None
        s -= {("on", x, y), ("clear", x), ("handempty",)}
        s |= {("holding", x), ("clear", y)}
    else:
        return None
    return frozenset(s)


def preds_to_towers(preds: frozenset[tuple[str, ...]]) -> dict[str, Any]:
    """Convert predicate set into bottom-to-top towers list + held block for UI rendering."""
    ontable = sorted(p[1] for p in preds if p[0] == "ontable")
    above: dict[str, str] = {}
    below: dict[str, str] = {}
    holding: Optional[str] = None
    for p in preds:
        if p[0] == "on":
            above[p[2]] = p[1]
            below[p[1]] = p[2]
        elif p[0] == "holding":
            holding = p[1]
    roots = list(ontable)
    # For partial goal predicates (which may omit `ontable`), find chain bottoms
    all_on_objs = sorted(set(above.keys()) | set(below.keys()))
    for o in all_on_objs:
        if o not in below and o not in roots:
            roots.append(o)
    towers: list[list[str]] = []
    seen: set[str] = set()
    for r in roots:
        if r in seen:
            continue
        tw = [r]
        seen.add(r)
        cur = r
        while cur in above and above[cur] not in seen:
            cur = above[cur]
            tw.append(cur)
            seen.add(cur)
        towers.append(tw)
    return {"towers": towers, "holding": holding}


def towers_to_full_preds(towers: list[list[str]], holding: Optional[str] = None) -> frozenset[tuple[str, ...]]:
    preds: set[tuple[str, ...]] = set()
    for tw in towers:
        clean = [str(b).strip().lower() for b in tw if str(b).strip()]
        if not clean:
            continue
        preds.add(("ontable", clean[0]))
        for i in range(1, len(clean)):
            preds.add(("on", clean[i], clean[i - 1]))
        preds.add(("clear", clean[-1]))
    if holding and str(holding).strip():
        preds.add(("holding", str(holding).strip().lower()))
    else:
        preds.add(("handempty",))
    return frozenset(preds)


def towers_to_goal_preds(towers: list[list[str]]) -> frozenset[tuple[str, ...]]:
    preds: set[tuple[str, ...]] = set()
    for tw in towers:
        clean = [str(b).strip().lower() for b in tw if str(b).strip()]
        if len(clean) == 1:
            preds.add(("ontable", clean[0]))
        else:
            for i in range(1, len(clean)):
                preds.add(("on", clean[i], clean[i - 1]))
    return frozenset(preds)


# ---------------------------------------------------------------------------
# Exact State-Dict Compatible Neural Architecture Twins (`0.1611%` of 1.88B)
# ---------------------------------------------------------------------------
class SharedRelationalStemLite(nn.Module):
    def __init__(self, d_in: int = 2048, d_h: int = 256, n_heads: int = 4) -> None:
        super().__init__()
        self.norm_in = nn.RMSNorm(d_in)
        self.in_proj = nn.Linear(d_in, d_h, bias=True)
        self.norm1 = nn.RMSNorm(d_h)
        self.attn = nn.MultiheadAttention(d_h, n_heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.RMSNorm(d_h)
        self.ffn = nn.Sequential(nn.Linear(d_h, d_h * 2), nn.SiLU(), nn.Linear(d_h * 2, d_h))

    def forward(self, h_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=h_seq.device.type, enabled=False):
            x = F.silu(self.in_proj(self.norm_in(h_seq.float())))
            xn = self.norm1(x)
            ao, _ = self.attn(xn, xn, xn, key_padding_mask=(~mask), need_weights=False)
            x = x + ao
            x = x + self.ffn(self.norm2(x))
            x = x * mask.unsqueeze(-1).float()
        return x


class HybridSlotHeadLite(nn.Module):
    def __init__(self, d_h: int = 256, d_out: int = 128, n_slots: int = 8) -> None:
        super().__init__()
        self.n_slots = int(n_slots)
        self.d_slot = d_h // n_slots
        self.slot_logits = nn.Linear(d_h, n_slots, bias=True)
        self.slot_val = nn.Linear(d_h, d_h, bias=True)
        self.mlp = nn.Sequential(nn.RMSNorm(2 * d_h), nn.Linear(2 * d_h, d_h), nn.SiLU(), nn.Linear(d_h, d_out))
        self.out_norm = nn.RMSNorm(d_out)

    def forward_with_pre(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mf = mask.float().unsqueeze(-1)
        mean_x = (x * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
        logits = self.slot_logits(x).masked_fill(~mask.unsqueeze(-1), -1e4)
        attn = torch.softmax(logits, dim=1)
        val = self.slot_val(x).view(x.shape[0], x.shape[1], self.n_slots, self.d_slot)
        slot_x = (attn.unsqueeze(-1) * val).sum(dim=1).reshape(x.shape[0], -1)
        h_pre = self.mlp(torch.cat([mean_x, slot_x], dim=-1))
        z_post = self.out_norm(h_pre)
        uc_ray = F.normalize(h_pre, dim=-1, eps=1e-6)
        return z_post, h_pre, uc_ray


class RelationalWorldModelV3Lite(nn.Module):
    def __init__(self, d_in: int = 2048, d_h: int = 256, d_z: int = 128, ensemble_k: int = 3) -> None:
        super().__init__()
        self.d_in, self.d_z, self.d_act = int(d_in), int(d_z), int(d_z)
        self.stem = SharedRelationalStemLite(d_in=d_in, d_h=d_h, n_heads=4)
        self.state_head = HybridSlotHeadLite(d_h=d_h, d_out=d_z, n_slots=8)
        self.action_head = HybridSlotHeadLite(d_h=d_h, d_out=d_z, n_slots=4)
        self.members = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d_z, d_h), nn.SiLU(), nn.Linear(d_h, d_h), nn.SiLU(), nn.Linear(d_h, d_z))
            for _ in range(ensemble_k)
        ])
        self.register_buffer("prior_projs", torch.zeros((ensemble_k, 2 * d_z, d_z), dtype=torch.float32), persistent=True)
        self.sat_head = nn.Sequential(nn.RMSNorm(4 * d_z), nn.Linear(4 * d_z, 128), nn.SiLU(), nn.Linear(128, 1))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_state(self, h_seq: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.state_head.forward_with_pre(self.stem(h_seq, mask), mask)

    def encode_action(self, h_seq: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.action_head.forward_with_pre(self.stem(h_seq, mask), mask)

    def forward_step(self, z_t: torch.Tensor, a_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zf, af = z_t.float(), a_t.float()
        inp = torch.cat([zf, af], dim=-1)
        pinp = torch.cat([0.20 * zf, 1.25 * af], dim=-1)
        preds = [zf + mem(inp) + 0.30 * (pinp @ self.prior_projs[k]) for k, mem in enumerate(self.members)]
        zp = torch.stack(preds, dim=0)
        zm = zp.mean(dim=0)
        epi = (zp - zm.unsqueeze(0)).pow(2).mean(dim=(0, -1))
        return zp, zm, epi

    def goal_satisfaction_logit(self, z_s: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        zs, zg = z_s.float(), z_g.float()
        return self.sat_head(torch.cat([zs, zg, zs * zg, zg - zs], dim=-1)).squeeze(-1)


class LumeIntactV4ActorLite(nn.Module):
    def __init__(self, d_z: int = 128, d_act: int = 128, d_hid: int = 384, depth: int = 3) -> None:
        super().__init__()
        d_in = 4 * d_z + d_act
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

    def forward(self, z_cur: torch.Tensor, z_goal: torch.Tensor, intent: torch.Tensor, prev_a: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([z_cur, z_goal, intent, z_cur * intent, prev_a], dim=-1)
        h = F.silu(self.fc_in(self.in_norm(feat)))
        for blk in self.blocks:
            h = h + blk(h)
        return self.act_norm(self.act_head(self.out_norm(h)))


class IntervalQuasimetricHeadLite(nn.Module):
    def __init__(self, d_z: int = 128, n_groups: int = 16, group_dim: int = 8) -> None:
        super().__init__()
        self.n_groups, self.group_dim = int(n_groups), int(group_dim)
        d_q = self.n_groups * self.group_dim
        self.phi_s = nn.Sequential(nn.RMSNorm(d_z), nn.Linear(d_z, d_q), nn.SiLU(), nn.Linear(d_q, d_q))
        self.phi_g = nn.Sequential(nn.RMSNorm(d_z), nn.Linear(d_z, d_q), nn.SiLU(), nn.Linear(d_q, d_q))
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def distance(self, z_s: torch.Tensor, z_g: torch.Tensor, *, goal_mode: bool = True) -> torch.Tensor:
        u = self.phi_s(z_s.float()).view(-1, self.n_groups, self.group_dim)
        v = (self.phi_g(z_g.float()) if goal_mode else self.phi_s(z_g.float())).view(-1, self.n_groups, self.group_dim)
        return F.softplus(self.log_scale) * F.relu(v - u).max(dim=-1).values.mean(dim=-1)


def load_v4_omni_from_dict(raw: dict[str, Any], device: torch.device) -> dict[str, Any]:
    cfg = dict(raw["config"])
    wm = RelationalWorldModelV3Lite(
        d_in=int(cfg.get("d_in", 2048)),
        d_h=int(cfg.get("d_h", 256)),
        d_z=int(cfg.get("d_z", 128)),
        ensemble_k=int(cfg.get("ensemble_k", 3)),
    )
    wm.load_state_dict(raw["wm_state"], strict=True)
    wm.to(device).float().eval()

    actor = LumeIntactV4ActorLite(
        d_z=int(cfg.get("d_z", 128)),
        d_act=int(cfg.get("d_z", 128)),
        d_hid=int(cfg.get("actor_hid", 384)),
        depth=int(cfg.get("actor_depth", 3)),
    )
    actor.load_state_dict(raw["actor_state"], strict=True)
    actor.to(device).float().eval()

    iqe = IntervalQuasimetricHeadLite(
        d_z=int(cfg.get("d_z", 128)),
        n_groups=int(cfg.get("iqe_groups", 16)),
        group_dim=int(cfg.get("iqe_group_dim", 8)),
    )
    iqe.load_state_dict(raw["iqe_state"], strict=True)
    iqe.to(device).float().eval()

    for m in (wm, actor, iqe):
        for p in m.parameters():
            p.requires_grad_(False)

    goal_pca = {}
    for dom, gd in (raw.get("goal_pca") or {}).items():
        goal_pca[dom] = {
            "mu": gd["mu"].to(device).float(),
            "basis": gd["basis"].to(device).float(),
            "res_thr": float(gd["res_thr"].item()) if isinstance(gd["res_thr"], torch.Tensor) else float(gd["res_thr"]),
        }

    wm_p, act_p, iqe_p = wm.param_count(), actor.param_count(), iqe.param_count()
    tot_p = wm_p + act_p + iqe_p
    return {
        "wm": wm,
        "actor": actor,
        "iqe": iqe,
        "config": cfg,
        "goal_pca": goal_pca,
        "heldout_bank": raw.get("heldout_bank") or {},
        "verified_metrics": raw.get("verified_metrics") or {},
        "wm_params": wm_p,
        "actor_params": act_p,
        "iqe_params": iqe_p,
        "combined_params": tot_p,
        "combined_pct": round(100.0 * tot_p / 1881825088.0, 4),
        "text_z_cache": {},
    }


@torch.no_grad()
def _encode_texts_cached(
    model: Any,
    tok: Any,
    omni: dict[str, Any],
    texts: list[str],
    *,
    is_action: bool,
    device: torch.device,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    """Batch-encode only uncached texts through live `model.backbone` Layer 20 (`fast=False`)."""
    cache: dict[tuple[bool, str], tuple[torch.Tensor, torch.Tensor]] = omni["text_z_cache"]
    missing = sorted({t for t in texts if (is_action, t) not in cache})
    enc_ms = 0.0
    if missing:
        if len(cache) > 4096:
            cache.clear()
        cfg = omni["config"]
        read_layer = int(cfg.get("read_layer", 20))
        max_len = int(cfg.get("max_len", 80))
        pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
        bb = model.backbone
        wm: RelationalWorldModelV3Lite = omni["wm"]

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        cap: list[torch.Tensor] = []

        def _hk(_m: nn.Module, inp: Any, _o: Any) -> None:
            t = inp[0] if isinstance(inp, tuple) else inp
            cap.append(t.detach())

        hk = bb.layers[read_layer].post_attention_layernorm.register_forward_hook(_hk)
        try:
            id_rows = [(tok.encode(t, allow_special=False)[:max_len] or [3]) for t in missing]
            max_t = max(len(r) for r in id_rows)
            id_t = torch.full((len(missing), max_t), pad_id, dtype=torch.long, device=device)
            m_t = torch.zeros((len(missing), max_t), dtype=torch.bool, device=device)
            for j, r in enumerate(id_rows):
                id_t[j, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
                m_t[j, : len(r)] = True
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                bb(id_t, fast=False)
            hb = cap[-1].detach().float()
            z_post, h_pre, _ = wm.encode_action(hb, m_t) if is_action else wm.encode_state(hb, m_t)
            for j, txt in enumerate(missing):
                cache[(is_action, txt)] = (z_post[j].detach(), h_pre[j].detach())
        finally:
            hk.remove()
        if device.type == "cuda":
            torch.cuda.synchronize()
        enc_ms = (time.perf_counter() - t0) * 1000.0
    return {t: cache[(is_action, t)] for t in texts}, enc_ms


@torch.no_grad()
def solve_planbench_live(
    model: Any,
    tok: Any,
    omni: dict[str, Any],
    *,
    domain: str = "blocksworld",
    init_preds: Optional[list[list[str]]] = None,
    goal_preds: Optional[list[list[str]]] = None,
    init_towers: Optional[list[list[str]]] = None,
    goal_towers: Optional[list[list[str]]] = None,
    init_text: Optional[str] = None,
    goal_text: Optional[str] = None,
    instance_id: Optional[int] = None,
    optimal_depth: Optional[int] = None,
    max_steps: int = 24,
    device: torch.device,
) -> dict[str, Any]:
    """Live GPU Zero-Search `HyperSoul-V4-Omni` Planning on ONE unified `Lume-2B v5-Unified` model."""
    dom = "mystery_blocksworld" if str(domain).lower().startswith("mys") else "blocksworld"
    t_all0 = time.perf_counter()

    # Resolve start & goal predicates (supports official bank, visual towers, or custom text!)
    if init_preds is not None:
        cur_s = frozenset(tuple(str(x).lower() for x in p) for p in init_preds)
    elif init_towers is not None:
        cur_s = towers_to_full_preds(init_towers)
    elif init_text:
        cur_s = parse_mystery_predicates(init_text) if dom == "mystery_blocksworld" else parse_bw_predicates(init_text)
    else:
        bank = omni.get("heldout_bank", {}).get(dom) or []
        if not bank:
            raise ValueError("No start state provided and held-out bank is empty.")
        pick = bank[0]
        cur_s = frozenset(tuple(x) for x in pick["init_preds"])
        goal_preds = pick["goal_preds"]
        instance_id = pick["instance_id"]
        optimal_depth = pick["optimal_depth"]

    raw_goal_text: Optional[str] = None
    goal_s: Optional[frozenset[tuple[str, ...]]] = None
    if goal_preds is not None:
        goal_s = frozenset(tuple(str(x).lower() for x in p) for p in goal_preds)
    elif goal_towers is not None:
        goal_s = towers_to_goal_preds(goal_towers)
    elif goal_text:
        try:
            goal_s = parse_mystery_predicates(goal_text) if dom == "mystery_blocksworld" else parse_bw_predicates(goal_text)
        except ValueError:
            # Free-form OOD / Noisy-TV goal string — feed straight to neural PCA manifold verifier!
            raw_goal_text = goal_text if goal_text.lower().startswith("goal state:") else f"Goal state: {goal_text}"
    if goal_s is not None:
        raw_goal_text = render_state_for_domain(goal_s, dom, is_goal=True)
    assert raw_goal_text is not None

    init_rendered = render_state_for_domain(cur_s, dom, is_goal=False)
    # Encode start + goal via live L20 backbone
    sg_map, enc_ms_total = _encode_texts_cached(model, tok, omni, [init_rendered, raw_goal_text], is_action=False, device=device)
    zg, hg_pre = sg_map[raw_goal_text]
    zg = zg.unsqueeze(0)

    # Zero-Label Training-Goal Manifold PCA Verification (catches cyclic / contradictory / Noisy-TV goals!)
    pca = omni["goal_pca"].get(dom)
    pca_res, pca_thr, is_ood_goal = 0.0, 9.9, False
    if pca is not None:
        xg = F.normalize(hg_pre.unsqueeze(0).float(), dim=-1) - pca["mu"]
        proj = (xg @ pca["basis"]) @ pca["basis"].t()
        pca_res = float((xg - proj).norm(dim=-1).item())
        pca_thr = float(pca["res_thr"])
        is_ood_goal = bool(pca_res > pca_thr)

    # Also detect explicit symbolic contradiction if parsed (e.g., mutual cycle on(a,b) & on(b,a))
    contradiction_reason: Optional[str] = None
    if goal_s is not None:
        on_map = [(p[1], p[2]) for p in goal_s if p[0] == "on"]
        on_set = set(on_map)
        for a, b in on_map:
            if a == b or (b, a) in on_set:
                contradiction_reason = f"Mutual cycle ({a} on {b} and {b} on {a})"
                break
        if contradiction_reason is None:
            src_cnt: dict[str, int] = {}
            for a, _ in on_map:
                src_cnt[a] = src_cnt.get(a, 0) + 1
                if src_cnt[a] > 1:
                    contradiction_reason = f"Block {a} required on multiple blocks simultaneously"
                    break

    if goal_s is None or is_ood_goal or contradiction_reason is not None:
        return {
            "ok": True,
            "model": "lume-2b-v5-unified",
            "planner": "HyperSoul-V4-Omni (Shared-Weight BW+Mystery)",
            "domain": dom,
            "instance_id": instance_id,
            "decision": "ABSTAIN_UNREACHABLE",
            "solved": False,
            "reason": contradiction_reason or (
                f"Zero-label goal manifold residual {pca_res:.3f} > calibrated threshold {pca_thr:.3f} (OOD / impossible / Noisy-TV goal)."
            ),
            "init_text": init_rendered,
            "goal_text": raw_goal_text,
            "init_layout": preds_to_towers(cur_s),
            "goal_layout": preds_to_towers(goal_s) if goal_s is not None else {"towers": [], "holding": None},
            "steps": [],
            "feasibility": {
                "reachable": False,
                "pca_residual": round(pca_res, 5),
                "pca_threshold": round(pca_thr, 5),
                "margin": round(pca_thr - pca_res, 5),
            },
            "timing": {
                "encode_l20_ms": round(enc_ms_total, 2),
                "plan_ms": 0.0,
                "total_ms": round((time.perf_counter() - t_all0) * 1000.0, 2),
            },
            "architecture": {
                "single_unified_ckpt": True,
                "shared_weights_across_domains": True,
                "omni_params": omni["combined_params"],
                "omni_pct": omni["combined_pct"],
                "verified_metrics": omni["verified_metrics"],
            },
        }

    wm: RelationalWorldModelV3Lite = omni["wm"]
    actor: LumeIntactV4ActorLite = omni["actor"]
    iqe: IntervalQuasimetricHeadLite = omni["iqe"]

    init_layout = preds_to_towers(cur_s)
    goal_layout = preds_to_towers(goal_s)
    solved = goal_s.issubset(cur_s)
    prev_a = torch.zeros((1, 128), device=device)
    z_visited: list[torch.Tensor] = []
    steps_out: list[dict[str, Any]] = []
    plan_ms = 0.0
    max_steps_clamped = max(1, min(28, int(max_steps)))

    start_iqe = float(iqe.distance(sg_map[init_rendered][0].unsqueeze(0), zg, goal_mode=True).item())

    for st_i in range(1, max_steps_clamped + 1):
        if solved:
            break
        cur_txt = render_state_for_domain(cur_s, dom, is_goal=False)
        leg = legal_bw_actions(cur_s)
        if not leg:
            break
        act_txts = [render_action_for_domain(a, dom) for a in leg]
        s_map, e_s = _encode_texts_cached(model, tok, omni, [cur_txt], is_action=False, device=device)
        a_map, e_a = _encode_texts_cached(model, tok, omni, act_txts, is_action=True, device=device)
        enc_ms_total += e_s + e_a

        zc = s_map[cur_txt][0].unsqueeze(0)
        z_visited.append(F.normalize(zc[0], dim=-1))
        ab = torch.stack([a_map[t][0] for t in act_txts], dim=0)
        ab_n = F.normalize(ab, dim=-1)

        if device.type == "cuda":
            torch.cuda.synchronize()
        tp0 = time.perf_counter()
        ah = actor(zc, zg, zg - zc, prev_a)
        pol_cos = ab_n @ F.normalize(ah[0], dim=-1)
        _, zn_all, _ = wm.forward_step(zc.expand(len(leg), -1), ab)
        d_next = iqe.distance(zn_all, zg.expand(len(leg), -1), goal_mode=True)
        p_sat = torch.sigmoid(wm.goal_satisfaction_logit(zn_all, zg.expand(len(leg), -1)))
        zv_mat = torch.stack(z_visited, dim=0)
        max_vis_cos = (F.normalize(zn_all, dim=-1) @ zv_mat.t()).max(dim=-1).values
        revisit_pen = F.relu(max_vis_cos - 0.95) * 18.0
        scores = (1.60 * pol_cos) - (0.70 * d_next) + (2.50 * p_sat) - revisit_pen
        best_i = int(scores.argmax().item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        plan_ms += (time.perf_counter() - tp0) * 1000.0

        chosen_act = leg[best_i]
        chosen_txt = act_txts[best_i]
        nxt_s = apply_bw_action(cur_s, chosen_act)
        if nxt_s is None:
            break
        prev_a = ab[best_i : best_i + 1]
        cur_s = nxt_s
        solved = goal_s.issubset(cur_s)
        steps_out.append({
            "step": st_i,
            "action_pddl": "(" + " ".join(chosen_act) + ")" if dom == "blocksworld" else "(" + " ".join([_BW_ACT_TO_MYSTERY[chosen_act[0]], *chosen_act[1:]]) + ")",
            "action_text": chosen_txt,
            "layout_after": preds_to_towers(cur_s),
            "iqe_dist_after": round(float(d_next[best_i].item()), 3),
            "p_sat": round(float(p_sat[best_i].item()), 4),
            "pol_cos": round(float(pol_cos[best_i].item()), 4),
            "goal_reached": bool(solved),
        })
        if solved:
            break

    return {
        "ok": True,
        "model": "lume-2b-v5-unified",
        "planner": "HyperSoul-V4-Omni (Shared-Weight BW+Mystery)",
        "domain": dom,
        "instance_id": instance_id,
        "optimal_depth": optimal_depth,
        "decision": "SOLVED" if solved else "STEP_LIMIT",
        "solved": bool(solved),
        "n_steps": len(steps_out),
        "start_iqe_dist": round(start_iqe, 3),
        "end_iqe_dist": steps_out[-1]["iqe_dist_after"] if steps_out else round(start_iqe, 3),
        "init_text": init_rendered,
        "goal_text": raw_goal_text,
        "init_layout": init_layout,
        "goal_layout": goal_layout,
        "steps": steps_out,
        "feasibility": {
            "reachable": True,
            "pca_residual": round(pca_res, 5),
            "pca_threshold": round(pca_thr, 5),
            "margin": round(pca_thr - pca_res, 5),
        },
        "timing": {
            "encode_l20_ms": round(enc_ms_total, 2),
            "plan_ms": round(plan_ms, 3),
            "total_ms": round((time.perf_counter() - t_all0) * 1000.0, 2),
        },
        "architecture": {
            "single_unified_ckpt": True,
            "shared_weights_across_domains": True,
            "omni_params": omni["combined_params"],
            "omni_pct": omni["combined_pct"],
            "verified_metrics": omni["verified_metrics"],
        },
    }
