# Causal Tactical Substitutions, Fatigue Decay & MILP Squad Optimizer

![Tests](https://img.shields.io/badge/pytest-2%2F2%20passed-10B981)
![Data](https://img.shields.io/badge/StatsBomb-149%20Matches%20%7C%201%2C312%20Subs-10B981)
![Causal](https://img.shields.io/badge/Causal%20PSM--DiD-%2B6.88%25%20Field%20Tilt%20(p%3D0.002)-00E5FF)
![Optimization](https://img.shields.io/badge/SciPy%20HiGHS%20MILP-358%20Players%20%7C%203%20Formations-F59E0B)

> **Live Interactive MILP XI & Causal Dashboard:** https://mostafasaad91.github.io/football-causal-fatigue-squad-optimizer/

An end-to-end sports science, causal inference, and operations-research engine built on **149 official StatsBomb Open Data matches** (World Cup 2022, Euro 2024 & Invincible Bayer Leverkusen 2023/24 — `543,651` events, `4,289` player stints, `1,312` real substitutions, and `358` eligible outfield players).

---

## Executive Findings (100% Real Official StatsBomb Data)

| Pillar | Method | Verified Result |
|---|---|---|
| **Minute-by-Minute Fatigue Decay** | Natural Cubic Spline OLS (`1'–90'`) | Pressing intensity drops **-22.75%** (`3.35 → 2.59/min`) and on-ball actions drop **-18.63%** from `0–15'` to `75–90'` |
| **Fresh-Legs Effect (`60'–90'`)** | Within-Window Starter vs Fresh Sub (`n=984` vs `2,227`) | Fresh subs deliver **+63.1% more pressures/30m (`p = 2.26 × 10⁻³⁹`)**, **+56.9% more xG/30m**, and **+51.8% more shots/30m** |
| **Causal Early Substitutions (`46'–68'`)** | Propensity Score Matching + DiD + Doubly-Robust IPW (`n=231` pairs) | **+5.20 Pressures/30m** (`p < 0.001`), **+25.76 Final-Third Actions/30m** (`p < 0.001`), **+6.88% Field Tilt** (`p = 0.002`), **+0.11 xG Diff/30m** (`p = 0.058`) |
| **Exact 0-1 MILP Squad Optimizer** | `scipy.optimize.milp` (HiGHS) over 358 players | Optimal `4-2-3-1` (`Σ VAEP/90 = 5.86`, `Σ xT/90 = 3.38`), `4-3-3` (`5.61` / `3.38`), `3-4-2-1` (`5.45` / `3.25`) under max 2/team, ≥78% pass accuracy & ≥420 avg min constraints |

---

## 10 Studio-Grade AMOLED Visuals (`outputs/figures/`)

1. `01_minute_by_minute_fatigue_curves.png` — Continuous Natural Cubic Spline Fatigue Curves (`1'–90'`) with Half-Time Recovery
2. `02_fresh_subs_vs_fatigued_starters.png` — Fresh Substitutes vs Fatigued Starters (`+63.1%` Pressing Lift, `p = 2.3e-39`)
3. `03_positional_fatigue_decay_heatmap.png` — Position-Group Pressing Decay Heatmap (`CF`, `AM/W`, `CM`, `FB`, `CB`)
4. `04_psm_propensity_love_plot.png` — Propensity Score Overlap & Covariate Balance Love Plot
5. `05_causal_sub_did_att_forest.png` — Causal Early-Substitution ATT Forest Plot (`PSM-DiD` vs `IPW` vs `Naive` + Pre-Trend Placebo)
6. `06_score_state_tactical_elasticity.png` — Game-State Tactical Elasticity (`Trail -2+` to `Lead +2+`)
7. `07_sub_timing_window_impact.png` — First Second-Half Sub Timing Window vs Post-68' Performance Shift
8. `08_milp_optimal_xi_pitch_433_3421.png` — Side-by-Side HiGHS MILP Optimal Tactical Pitch Boards (`4-3-3` vs `3-4-2-1`)
9. `09_milp_pareto_frontier_attack_defense.png` — 18-Point Multi-Objective MILP Pareto Frontier (`Attack vs Defense`)
10. `10_super_sub_impact_leaderboard.png` — Real Super-Sub Leaderboard (`n=168` Eligible Subs)

---

## Reproduce & Test
```bash
pip install -r requirements.txt
python src/run_pipeline.py
pytest -v tests/test_pipeline.py
```

---
*Built by **Mostafa Saad** — Senior Data Analyst & Football Analytics Engineer (`mostafasaad0091@gmail.com` · [Portfolio](https://mostafasaad91.github.io/?track=football)).*
