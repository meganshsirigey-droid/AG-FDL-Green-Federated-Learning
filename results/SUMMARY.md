# AG-FDL: results summary

Test set, CIFAR-10 non-IID (Dirichlet 0.5), 20 clients, K = 5, 60 rounds, real 2020 carbon
traces. Mean of 3 seeds (0, 1, 2). Full table: `tables/summary.md`; per-run data: `tables/all_runs.csv`.

## Headline

**Fuzzy scheduling + compression (E9): −51% CO₂, −44% data sent, −1.1 accuracy points, no client excluded.**

| Configuration | Accuracy | Δ acc | CO₂ | Δ CO₂ | Δ data | Jain |
|---|---|---|---|---|---|---|
| E1 FedAvg | 67.7% | 0.0 | 11.4 g | 0% | 0% | 0.94 |
| E7 Fuzzy scheduling | 67.3% | −0.4 | 8.5 g | −25% | 0% | 0.77 |
| E2 Greedy scheduling | 66.8% | −0.9 | 7.6 g | −33% | 0% | 0.72 |
| E8 Energy-adaptive only | 67.1% | −0.6 | 10.6 g | −6% | 0% | 0.94 |
| E4 Compression only | 66.7% | −1.0 | 7.5 g | −34% | −44% | 0.94 |
| E3 Greedy + energy-adaptive | 65.3% | −2.4 | 7.2 g | −36% | 0% | 0.72 |
| E5 Full AG-FDL (greedy) | 65.0% | −2.7 | 4.6 g | −59% | −44% | 0.72 |
| E6 Full AG-FDL (fuzzy) | 65.6% | −2.1 | 5.1 g | −55% | −44% | 0.77 |
| **E9 Fuzzy + compression** | **66.6%** | **−1.1** | **5.6 g** | **−51%** | **−44%** | **0.77** |

## Key findings
1. **Scheduling works through *where/when*, not *how much*.** Energy is nearly unchanged.
   The mean carbon intensity of selected clients drops from 222 to 156–170 gCO₂/kWh.
2. **Communication dominates energy** (0.039 of 0.051 kWh for FedAvg), so compression also
   cuts CO₂ by about a third.
3. **Energy-adaptive aggregation doesn't pay off**: −6% CO₂ alone, and it nearly triples the accuracy loss
   when added to greedy scheduling (−0.9 → −2.4). This was confirmed on validation before testing.
4. **CO₂ to reach 50% accuracy:** 1.21 g (FedAvg) → 0.56 g (E9), −54%, with nearly the same
   number of rounds (7 → 8).
5. **Fairness:** Jain index 0.94 → 0.77 (fuzzy). Every client is selected at least 8 of 60 rounds (seed 0).
6. **Design lessons:** greedy without a cooldown starved clients (Jain 0.45, −4.2 points on
   validation), and so did a flat fuzzy rule base (Jain 0.36). The cooldown and the
   hierarchical, monotone rule base fixed both.

## Tuning (validation split, seeds 10–11)
Chosen: greedy cooldown 1 (max staleness 10), fuzzy staleness scale 1.0, energy-adaptive g_min 0.7.
See `tuning/tuning.csv` and `plots/tuning_tradeoff.png`.

## Figures (`plots/`)
`carbon_traces`, `accuracy`, `cum_co2`, `cum_mb`, `acc_vs_co2`, `ci_selected`, `ablation`,
`energy_breakdown`, `participation`, `fuzzy_membership`, `fuzzy_surface`, `tuning_tradeoff`
(each as .png and .pdf).
