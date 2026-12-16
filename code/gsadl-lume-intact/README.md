# G-SADL & Lume-INTACT — Official 6-Repo 2026 JEPA Arena on Frozen LLMs

> **HyperSoul-AI (次元之灵)** · Technical Preprint (arXiv `submit/8534597`) · [Full Research Blog](https://hypersoul.ai/blog/gsadl-lume-intact.html) · [Live Virtual-Life Playground](https://hypersoul.ai/playground.html)

Open-source core modules, 6-repository head-to-head 2026 JEPA benchmark suite, pure-stdlib zero-dependency `MATCH []` recheckers, and verified JSON results for **G-SADL** (Spherical Generalized Supply-Demand Anti-Collapse Loss) and **Lume-INTACT + Bellman IQE** on frozen 1.88B `Lume-2B` representations.

## 1. Controlled 6-Repo 2026 JEPA Head-to-Head Arena (Official PlanBench IPC PDDL)

Identical frozen 1.88B `Lume-2B` hidden states, stratified 4+5-block splits (`350 train / 150 test`, `0` overlap, `test_sha=7548db27d85c939d`), 3 seeds (`8501–8503`), faithful LLM-latent adaptations of 6 major 2026 JEPA architectures:

| Architecture / Repo | Blocksworld (150) | Mystery BW Anti-Mem (150) | Latency / Prob | Key Finding |
|---|---:|---:|---:|---|
| Frozen 1.88B LLM (Text) | `0.00%` | `0.00%` | `5.6s / 9.3s` | `0/250` solved |
| `V-JEPA 2.1` (Meta FAIR · L8/12/16/20 + CEM) | `3.33% ± 0.00%` | `5.11% ± 0.31%` | `88.6 / 97.0 ms` | Euclidean CEM diverges |
| `LeWM` (Maes & LeCun · SIGReg + CEM) | `10.00% ± 1.89%` | `12.00% ± 0.55%` | `205 / 218 ms` | `erank=10.4` |
| `SADL` (Sun et al. · Vanilla BN-SADL + CEM) | `10.00% ± 1.89%` | `12.00% ± 0.55%` | `206 / 218 ms` | **`100.0%` RMSNorm dead-zone** |
| `LeWAM-SteerMPC` (Fu et al. / NVIDIA · MoT+Steer) | `32.22% ± 7.25%` | `34.44% ± 3.33%` | `22.0 / 24.4 s` | L2 search degrades asymmetric policy |
| `LeWAM-BestOfK` (Fu et al. / NVIDIA · K=32) | `33.78% ± 12.42%` | `43.55% ± 7.25%` | `1,116 / 1,119 ms` | 32× flow rollouts |
| `LeWAM-Policy` (Fu et al. / NVIDIA · 8-Step Flow) | `48.22% ± 12.14%` | `55.78% ± 11.55%` | `235 / 239 ms` | High variance |
| `INTACT` (Sun et al. · SIGReg + 4-Slot Direct) | `59.78% ± 14.04%` | `57.11% ± 3.33%` | `4.98 / 5.47 ms` | Seed 8502 crashed to `40.67%` |
| `HyperSoul-AI V3` (`G-SADL + INTACT-v3 + IQE`, `0.12%`) | `66.44% ± 2.79%` | `66.22% ± 2.51%` | `16.9 / 18.8 ms` | `0.0%` dead-zone, `erank=31.5` |
| **`HyperSoul-AI V4`** (`G-SADL + Hadamard INTACT-v4 + IQE`, `0.16%`) | **`87.78% ± 0.31%`** | **`86.89% ± 1.91%`** | **`12.82 / 12.98 ms`** | **`+28.0 / +29.8pp` vs #2, `45×` tighter std** |
| **`HyperSoul-V4-Omni`** (1 Shared-Weight Head, Within-Domain `G-SADL`, `0.16%`) | **`93.33%` (`140/150`)** | **`90.00%` (`135/150`)** | **`11.13 / 11.38 ms`** | **4-blk `100.0% / 96.2%`, 5-blk `41.2%` (`2.3×`), `erank 40.7 / 41.3`** |

## 2. One-Command Pure-Stdlib `MATCH []` Verification (No GPU Required)

Every published number can be independently audited with Python's standard library alone (`0` PyTorch / external deps):

```bash
python3 recheckers/public_rmsnorm_gsadl_recheck.py     results/PUBLIC_RMSNORM_GSADL_BANKING77_STSB_10SEED.json
python3 recheckers/public_planbench_arena_recheck.py   results/ARENA_PLANBENCH_BW_STRAT_3SEED.json
python3 recheckers/public_planbench_arena_recheck.py   results/ARENA_PLANBENCH_MYSTERY_STRAT_3SEED.json
python3 recheckers/public_planbench_v4_recheck.py      results/HYPERSOUL_V4_BW_STRAT_3SEED.json
python3 recheckers/public_planbench_v4_recheck.py      results/HYPERSOUL_V4_MYSTERY_STRAT_3SEED.json
python3 recheckers/public_planbench_v3_recheck.py      results/PUBLIC_PLANBENCH_V3_BLOCKSWORLD_3SEED.json
python3 recheckers/public_planbench_v3_recheck.py      results/PUBLIC_PLANBENCH_V3_MYSTERY_3SEED.json
python3 recheckers/public_planbench_logistics_recheck.py results/PUBLIC_PLANBENCH_LOGISTICS_3SEED.json
```

## 3. Repository Layout

- `core/gsadl_loss.py` — Zero-parameter Spherical `G-SADL`, `G-SADL-Cross`, `G-SADL-Temp`, and `Δz` Tangent-CKA.
- `core/lume_intact_modules.py` — Continuous `Lume-INTACT` planner & zero-label Pre-Cosine Dual-Cone conservation.
- `core/lume_v4_omni_runtime.py` — Standalone shared-weight `HyperSoul-V4-Omni` (`RelationalWorldModelV3 + Bilinear Hadamard Lume-INTACT-v4 + Bellman IQE`) and deterministic IPC PDDL Blocksworld / Mystery engine.
- `benchmarks/` — Full benchmark scripts for `mteb/banking77 + STS-B` (10 seeds), 6-Repo PlanBench Arena, `HyperSoul-AI V3/V4`, and `PlanBench Logistics`.
- `recheckers/` & `results/` — Independent pure-stdlib `MATCH []` verifiers and raw multi-seed result JSONs.

## Honest Scope (*No Silver Bullet*)

All JEPA baselines are evaluated as faithful frozen-LLM latent-space adaptations (not pixel/video multimodal JEPA). On depth-24–48 multi-package conjunctive `PlanBench Logistics`, monolithic 128D `Lume-INTACT` reaches `2.35%` full solve (`21.9%` per-step vs `0%` frozen LLM), motivating hierarchical subgoal factorization in future work.

## License

MIT License — Copyright (c) 2026 HyperSoul-AI.
