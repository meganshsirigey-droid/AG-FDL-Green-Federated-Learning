## 5. Experimental setup

| Item | Setting |
|---|---|
| Data | CIFAR-10 (50,000 train / 10,000 test), non-IID Dirichlet(α = 0.5) split over 20 clients |
| Model | SmallCNN, 545,098 parameters (2.18 MB as float32) |
| Federated training | 60 rounds, K = 5 clients per round, 1 local epoch, SGD (lr 0.02, momentum 0.9, weight decay 5·10⁻⁴, batch 32) |
| Carbon | Real 2020 hourly traces for California, France, Great Britain and Germany. One round = one hour. Each seed starts at midnight UTC on a different day. |
| Seeds | 0, 1, 2 for every configuration (27 runs) |
| Metrics | Test accuracy (mean of the last 3 rounds), total kWh, CO₂ (g), MB transferred, mean carbon intensity of selected clients, Jain fairness over participation counts, rounds and CO₂ to reach 50% accuracy |

**Configurations.** E1 FedAvg (random selection, FedAvg aggregation, no compression); E2
greedy scheduling; E7 fuzzy scheduling; E8 energy-adaptive aggregation only; E4
compression only; E3 greedy + energy-adaptive; E5 full AG-FDL with greedy; E6 full AG-FDL
with fuzzy; E9 fuzzy + compression ("recommended", see §6.4).

### 5.1 Hyperparameter selection on a validation split

All tunable settings were chosen **before** the final runs, on a validation split that the
test set never touches. 4,000 training images were held out as a validation set, 40% of the
remaining training data was used, and the seeds (10, 11) differ from the reporting seeds.
`experiments/tune.py` evaluated 16 settings × 2 seeds:

| Setting | Values tried | CO₂ vs FedAvg | Val. accuracy vs FedAvg | Jain | Chosen |
|---|---|---|---|---|---|
| Greedy, cooldown (max staleness 10) | 0 / 1 / 2 / 3 | −46% / −32% / −18% / −4% | −4.2 / −1.1 / +0.6 / −0.8 | 0.45 / 0.71 / 0.89 / 0.99 | **1** |
| Greedy, max staleness 6 | cooldown 1 / 2 | −20% / −16% | +0.7 / −2.0 | 0.85 / 0.91 | – |
| Fuzzy, staleness scale | 2.0 / 1.5 / 1.0 / 0.75 | −48% / −39% / −27% / −23% | −4.5 / −1.7 / +0.3 / −2.2 | 0.42 / 0.53 / 0.73 / 0.80 | **1.0** |
| Energy-adaptive, g_min (b = 0.5) | 0.3 / 0.5 / 0.7 | −4% / −3% / −2% | −6.9 / −4.5 / −1.7 | 0.95 | **0.7** |
| Energy-adaptive, b = 0 (g_min 0.5) | – | −3% | −3.8 | 0.95 | – |

The selection rule was *the largest CO₂ saving whose validation accuracy is within about 1–2
points of FedAvg*. Figure `tuning_tradeoff.png` plots these settings. Two things stand out.
First, each fairness knob traces a smooth CO₂-versus-accuracy trade-off. Second, energy-adaptive
aggregation sits in the worst corner at every setting tried.

---

## 6. Results and discussion

### 6.1 Main results

Table 1 is the test set, mean ± standard deviation over 3 seeds; changes are relative to FedAvg
(source: `results/tables/summary.md`).

| Configuration | Accuracy (%) | Δ acc (pts) | Energy (kWh) | CO₂ (g) | Δ CO₂ | Comm. (MB) | Δ MB | Mean CI selected | Jain |
|---|---|---|---|---|---|---|---|---|---|
| E1 FedAvg | 67.72 ± 1.12 | 0.00 | 0.0511 | 11.4 ± 2.9 | 0% | 1308 | 0% | 222 | 0.94 |
| E2 Greedy scheduling | 66.82 ± 0.77 | −0.89 | 0.0493 | 7.6 ± 1.8 | −33.0% | 1308 | 0% | 156 | 0.72 |
| E7 Fuzzy scheduling | 67.31 ± 0.78 | −0.40 | 0.0493 | 8.5 ± 1.8 | −25.3% | 1308 | 0% | 170 | 0.77 |
| E8 Energy-adaptive only | 67.12 ± 1.42 | −0.59 | 0.0482 | 10.6 ± 2.7 | −6.3% | 1308 | 0% | 222 | 0.94 |
| E4 Compression only | 66.69 ± 0.93 | −1.02 | 0.0339 | 7.5 ± 1.9 | −33.6% | 736 | −43.7% | 222 | 0.94 |
| E3 Greedy + energy-adaptive | 65.32 ± 0.29 | −2.39 | 0.0470 | 7.2 ± 1.8 | −36.4% | 1308 | 0% | 156 | 0.72 |
| E5 Full AG-FDL (greedy) | 64.98 ± 1.87 | −2.74 | 0.0298 | 4.6 ± 1.1 | −59.3% | 736 | −43.7% | 158 | 0.72 |
| E6 Full AG-FDL (fuzzy) | 65.61 ± 1.61 | −2.10 | 0.0298 | 5.1 ± 1.1 | −55.3% | 736 | −43.7% | 170 | 0.77 |
| **E9 Fuzzy + compression** | **66.62 ± 0.71** | **−1.10** | **0.0321** | **5.6 ± 1.2** | **−51.1%** | **736** | **−43.7%** | **170** | **0.77** |

**Carbon-aware scheduling** lowers the average carbon intensity of the electricity used for
training from 222 to 156 (greedy) or 170 (fuzzy) gCO₂/kWh. Energy barely changes, so
the saving comes entirely from *where and when* the work happens. Fuzzy scheduling costs 0.4
accuracy points, well within one seed standard deviation. Greedy saves more CO₂ but costs
twice the accuracy and some fairness.

**Compression** cuts transferred data by 43.7%. Only uploads are compressed (8× smaller); the
2.18 MB download per client stays dense. Communication dominates energy in this setting
(0.039 of 0.051 kWh for FedAvg), so compression also cuts CO₂ by a third.

**Combining** scheduling and compression multiplies the savings: −51% CO₂ for fuzzy +
compression, −55% when energy-adaptive aggregation is added too.

### 6.2 Learning per gram of CO₂

Figure `acc_vs_co2.png` plots accuracy against *cumulative* CO₂. The carbon-aware curves
dominate FedAvg: they reach every accuracy level with fewer grams. FedAvg needs 1.21 g of CO₂ to
reach 50% test accuracy. Fuzzy scheduling needs 0.76 g, and fuzzy + compression needs 0.56 g
(−54%). The *number of rounds* to reach 50% barely changes (7 vs 8): training is not slower,
each round is just cheaper in carbon.

### 6.3 Fairness

Carbon-aware selection necessarily favors clean grids, so participation becomes less even.
The Jain index falls from 0.94 (random) to 0.77 (fuzzy) and 0.72 (greedy). However, **no
client was ever excluded in any run** (`clients_never_selected` = 0 everywhere). With fuzzy
scheduling (seed 0), the least-selected client still trained in 8 of 60 rounds (FedAvg: 7). The
most-selected trained in 30, i.e. at most every other round, which is the effect of the
"fresh → lower priority" rules. Without the fairness mechanisms, the picture is very
different (§6.5).

### 6.4 Ablation: what each component contributes

Figure `ablation.png` separates the mechanisms.

- **Scheduling** gives −25 to −33% CO₂ for ≤ 0.9 points.
- **Compression** gives −34% CO₂ and −44% communication for 1.0 point.
- **Energy-adaptive aggregation** gives only −6% CO₂ alone. Added to greedy scheduling, it
  saves 3 more percentage points of CO₂ (−33% → −36%) but nearly triples the accuracy loss
  (−0.9 → −2.4).

Energy-adaptive aggregation fails here because its lever is *compute* energy (dirty clients do a fraction
of an epoch). Compute is only 23% of total energy in this setting, so the saving is small,
while the shortened local training weakens exactly the updates from clients whose data
the model sees least often. This was already visible during validation tuning (§5.1). We
therefore report **E9 = fuzzy scheduling + compression** as the recommended configuration:
it keeps 92% of the full system's CO₂ reduction (−51% vs −55%) at half its accuracy cost
(−1.1 vs −2.1 points), and its accuracy loss is within the seed-to-seed standard deviation. *Transparency note:* E9 was not in the original experiment plan. It was added after the main sweep, motivated by the validation result in §5.1, and it uses exactly the validation-chosen settings, with nothing tuned on the test set.

### 6.5 Why the fairness mechanisms matter (design iterations)

Two failures during development shaped the final design (validation numbers, §5.1).

1. **Greedy without cooldown** selected the four clients on France's nuclear grid in 44 of
   60 rounds (Jain 0.45). Because the data are non-IID, the model over-fitted those clients'
   label mix and lost 4.2 points. A one-round cooldown restored rotation (Jain 0.71, −1.1 points)
   and kept two-thirds of the CO₂ saving.
2. **The first, flat fuzzy system** (one rule base over carbon, energy and staleness) had a
   non-monotone region: a client's priority *dropped* as it waited 0→3 rounds, a centroid
   artifact of overlapping consequents. Three clients were selected in every round (Jain 0.36).
   The **hierarchical** redesign (§4.4) is monotone in staleness by construction, which is
   checked by a unit test. This is a concrete example of why rule-base structure matters
   in fuzzy control, not just the individual rules.

### 6.6 Interpretability

Every fuzzy decision can be explained by the rules that fired. For example, a California
client at solar noon (60 g/kWh) with an efficient device has greenness 0.84. Right after
training, its priority is 0.50 (rule: *greenness high ∧ fresh → medium*). After three rounds of
waiting, its priority is 0.66. A German client at 450 g/kWh on a power-hungry device has
greenness 0.16 and priority 0.07 when fresh, but 0.75 after nine rounds (*greenness low ∧
stale → high*), so it outranks the fresh green client. The dashboard's *Fuzzy* tab shows these
firing strengths live.

### 6.7 Threats to validity

- **Seed variance.** Standard deviations are about 1–2 accuracy points and 1–3 g CO₂, mostly
  because each seed starts on a different day with different grid conditions. Differences
  under about 1 point (e.g. E7 vs E1) should be read as "no measurable accuracy loss",
  not as a ranking.
- **Shared seeds.** Configurations share partitions, device assignments and start hours per
  seed, so comparisons are paired. With 3 seeds we report effect sizes, not significance tests.
- **The energy model** (§4.2, §7) applies to all methods alike. Changing the network
  energy intensity would shift the compute/communication split, and with it the relative value of compression.
