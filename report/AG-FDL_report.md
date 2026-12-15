# Adaptive Green Federated Deep Learning (AG-FDL): A Carbon-Aware Framework for Sustainable AI at the Edge

**Meghansh Siregey** · CSC 8930 Final MS Project · Georgia State University · Advisor: [name] · [date]

## Abstract

Federated learning (FL) trains a shared model on many devices without moving their data,
but those devices draw electricity from grids whose carbon intensity differs several-fold
across regions and hours. We present **AG-FDL**, a carbon-aware FL framework that combines
(i) carbon-aware client scheduling with fairness constraints, (ii) a **hierarchical two-stage
Mamdani fuzzy scheduler** (18 interpretable rules over grid carbon intensity, device energy
and client waiting time), (iii) energy-adaptive aggregation and (iv) top-k/int8 update
compression with error feedback. In a simulation driven by **real 2020 hourly
carbon-intensity traces** for four grids (CIFAR-10, 20 non-IID clients, 3 seeds), fuzzy
scheduling with compression reduced CO₂ emissions by **51%** and communication by **44%**
versus FedAvg, at a cost of **1.1 accuracy points**, and no client was ever excluded. An
ablation shows that the savings come from scheduling and compression. Energy-adaptive
aggregation saved little (−6% CO₂) and cost accuracy, because communication rather than computation
dominates energy in this setting. All hyperparameters were tuned on a held-out validation
split. Code, configurations, logged results and an interactive dashboard are provided.

---

## 1. Introduction

Training deep learning models consumes a lot of electricity, and the carbon footprint of
that electricity depends on **where** and **when** it is drawn. In 2020, an hour of
computing in nuclear-powered France emitted about 56 gCO₂/kWh on average. The same hour on
Germany's coal-heavy grid emitted about 313 gCO₂/kWh, and California's grid swung from
about 54 g at solar noon to over 400 g at night. Federated learning (FL) trains a shared
model across many devices that keep their data local. Because those devices sit on
different grids, FL has an unusual degree of freedom: **the server chooses which devices
train in each round.** Standard FL (FedAvg) makes that choice at random, so it ignores carbon entirely.

This project builds and evaluates **AG-FDL (Adaptive Green Federated Deep Learning)**, a
carbon-aware FL framework that combines four mechanisms:

1. **Carbon-aware client scheduling**: prefer clients whose grid is cleanest right now, with fairness constraints.
2. **A hierarchical fuzzy-logic scheduler**: a two-stage Mamdani system that turns grid
   carbon intensity, device energy and waiting time into an interpretable selection priority.
3. **Energy-adaptive aggregation**: per-client green scores scale local workload and aggregation weights.
4. **Lightweight update compression**: top-k sparsification with 8-bit values and error feedback.

**Research question.** How much can CO₂ emissions, energy and communication in FL be
reduced by carbon-aware scheduling, adaptive aggregation and compression, and what does
it cost in accuracy and fairness?

**Contributions.**
- An open, reproducible simulation framework with an explicit energy and carbon model,
  driven by **real hourly 2020 carbon-intensity traces** for four grids.
- A **hierarchical fuzzy scheduler** (18 rules) whose decisions are explainable and which
  provably never lowers a client's priority as it waits (verified by unit tests).
- A systematic **ablation study** (9 configurations × 3 seeds), plus a **sensitivity
  study** of the fairness knobs carried out on a validation split.

---

## 2. Background

**Federated learning and FedAvg.** In each round the server sends the global model to
*K* selected clients. Each client runs a few steps of SGD on its private data and sends
back its update Δᵢ. The server averages the updates, weighted by data size:
w ← w + Σᵢ (nᵢ/Σⱼnⱼ) Δᵢ (McMahan et al., 2017).

**Non-IID data.** Real clients hold different label distributions. We simulate this with
a Dirichlet(α = 0.5) label split (Hsu et al., 2019). Non-IID data is what makes client
selection consequential: if the same clients are always chosen, the model is biased toward their classes.

**Carbon intensity.** Carbon intensity is the grams of CO₂ emitted per kWh consumed. It
depends on the generation mix, so it varies across regions (spatial) and across hours
(temporal). Shifting work in space or time to cleaner periods reduces emissions
(Wiesner et al., 2021).

**Fuzzy logic.** Fuzzy sets (Zadeh, 1965) let a value belong partially to linguistic
terms such as LOW or MEDIUM. A Mamdani system (Mamdani & Assilian, 1975) evaluates
IF–THEN rules with min/max operators and defuzzifies the result (here by centroid).
Hierarchical fuzzy systems chain small rule bases to avoid the exponential growth of rules
with the number of inputs (Raju, Zhou & Kisner, 1991).

---

## 3. Related work

- **Carbon footprint of FL.** Qiu et al. (JMLR 2023) give a first quantification of FL's
  carbon footprint and show that communication can dominate. Yousefpour et al. (2023)
  study "Green FL" trade-offs at production scale.
- **Carbon-aware FL scheduling.** *FedZero* (Wiesner et al., ACM e-Energy 2024) trains
  only on renewable excess energy and spare capacity, using forecasts to select clients.
  *CEFL* (Mehboob et al., 2023) makes utility-based client selection cost-aware, with
  carbon as the cost. Recent work schedules both clients and time slots with carbon-aware
  deferral (Arputharaj et al., 2025).
- **Client selection.** FedCS (Nishio & Yonetani, 2019) selects by resource constraints. Oort (Lai et al., 2021) uses utility-guided selection.
- **Fuzzy client selection.** Fuzzy logic has been used to select FL clients by data,
  compute, throughput and freshness in vehicular networks (Cha et al., 2022).
- **Compression.** Sparsification with error feedback / memory (Seide et al., 2014; Stich
  et al., 2018; Karimireddy et al., 2019) and quantization reduce communication with little accuracy loss.

**Positioning.** AG-FDL does not claim to be the first carbon-aware FL system. Its focus
is (i) combining scheduling, aggregation and compression in one framework and measuring
each component's contribution with ablations, and (ii) a **hierarchical fuzzy scheduler**
that brings interpretable, rule-based reasoning (a computational-intelligence approach)
to the carbon/fairness trade-off, where prior carbon-aware selection uses optimization or utility heuristics.

---

## 4. Method

### 4.1 System model
- 20 clients, each with a data partition, a **grid region** (California, France, Great
  Britain or Germany; 5 clients each), and a **device type** (Raspberry Pi, smartphone,
  laptop, Jetson-class edge GPU, GPU server; 4 each). Region and device are assigned independently.
- Each FL round is **one simulated hour**. Each client sees its region's carbon intensity
  for that hour (real 2020 data). Each seed starts at midnight UTC on a different day.

### 4.2 Energy and carbon accounting
For client *i* in round *t*:

    compute_kWhᵢ = Pᵢ · (samplesᵢ · s_ref · speedᵢ) / 3.6·10⁶
    comm_kWhᵢ    = MBᵢ · e_net,          MBᵢ = 2.18 MB (download) + upload size
    CO₂ᵢ(t)      = (compute_kWhᵢ + comm_kWhᵢ) · CIᵣₑ₉ᵢₒₙ₍ᵢ₎(t)

with s_ref = 0.002 s/sample on the reference laptop and e_net = 0.03 kWh/GB (between
Aslan et al.'s 0.06 kWh/GB for 2015 and lower recent estimates). Compute time is
*modeled from work done* rather than measured, because in simulation every client runs on
the same machine. This keeps results reproducible and independent of the machine.

### 4.3 Carbon-aware greedy scheduler
Each round, (1) force-select clients idle for ≥ `max_staleness` rounds; (2) exclude
clients selected within the last `cooldown` rounds; (3) fill the remaining slots with
the lowest expected CO₂ per update, CIᵢ(t) · E[kWhᵢ].

### 4.4 Hierarchical fuzzy scheduler
- **Stage 1** (9 rules): (carbon intensity, normalized device energy) → *greenness*.
- **Stage 2** (9 rules): (greenness, staleness) → *priority*.

The rule table for stage 2 is monotone by construction:

| greenness \ staleness | fresh | waiting | stale |
|---|---|---|---|
| high | medium | high | very high |
| medium | low | medium | high |
| low | very low | low | high |

A stale client on a dirty grid ("high") therefore outranks a green client that has just
trained ("medium"). Green clients rotate often, and no client is starved. Inference uses
min (AND / implication), max (aggregation) and centroid defuzzification. The engine is
written from scratch (~100 lines) and unit-tested against hand-computed cases.

### 4.5 Energy-adaptive aggregation
Green score gᵢ = clip(minⱼ cⱼ / cᵢ, g_min, 1), where cᵢ is the expected CO₂ of client *i*'s
update this round. A client trains on a fraction gᵢ of its local epoch, so dirty clients
use less energy. Aggregation weights are pᵢ ∝ samples_processedᵢ · gᵢᵇ, clipped to
[0.25, 4]× the FedAvg weight. With b = 0 this reduces exactly to FedAvg (unit-tested).

### 4.6 Compression
Each upload keeps the top 10% of update coordinates by magnitude. Values are sent in int8
(one scale per message) with int32 indices: 5 bytes per kept value, about 8× smaller
than dense float32. Error feedback keeps the untransmitted remainder locally and adds it
to the next update. The download stays dense.

---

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

**Figures** (in `results/plots/`):

![Carbon traces](../results/plots/carbon_traces.png)
*Figure 1. Real 2020 hourly carbon intensity of the four grids.*

![Tuning trade-off](../results/plots/tuning_tradeoff.png)
*Figure 2. Validation tuning: CO₂ saved vs accuracy given up for each setting; chosen defaults circled.*

![Accuracy vs CO2](../results/plots/acc_vs_co2.png)
*Figure 3. Test accuracy vs cumulative CO₂ (mean of 3 seeds).*

![Ablation](../results/plots/ablation.png)
*Figure 4. Ablation: CO₂, communication and accuracy change vs FedAvg.*

![Fuzzy surface](../results/plots/fuzzy_surface.png)
*Figure 5. Fuzzy control surface: priority vs carbon intensity and staleness.*

---

## 7. Limitations

- **Simulated, not measured, energy.** All clients run on one machine, so per-client energy is
  *modeled* from the work done (samples × time-per-sample × device power) plus a network
  energy intensity. Absolute grams of CO₂ depend on these assumptions (e.g. 0.03 kWh/GB, which
  varies by an order of magnitude across studies). *Relative* comparisons between methods are
  far less sensitive, because every method uses the same model.
- **Perfect carbon knowledge.** The schedulers see the *current* hour's carbon intensity
  exactly. Real systems use forecasts or live grid APIs (e.g. Electricity Maps, WattTime)
  with some error and delay.
- **Scale.** 20 clients, 5 per round, 60 rounds and a 545K-parameter CNN on CIFAR-10. Larger
  models raise the share of energy spent on computation and communication, and thousands of
  clients change the selection problem. Neither was tested.
- **Four grids, one year.** The traces are real but from 2020 (a pandemic year) and four
  regions. Grids with smaller spatial differences would leave less to gain.
- **Static devices.** Clients never drop out, go offline or change battery state. Device
  power figures are representative values, not measurements.
- **Fairness is measured by participation.** The Jain index counts how often each client is
  selected. It does not measure per-client accuracy, which would matter if some data are
  under-served.
- **Limited tuning budget.** 16 configurations × 2 seeds on a reduced validation setting.
  Seed-to-seed variation (±2–3 points) is comparable to some of the differences we report,
  which is why the main results use 3 seeds and report standard deviations.

## 8. Future work

1. **Forecast-aware scheduling.** Feed day-ahead carbon forecasts into the fuzzy system as a
   fourth input ("will this grid be cleaner in 3 hours?") so training can be deferred in time, not just shifted across clients.
2. **Learning the fuzzy system.** Keep the readable rule structure but tune membership
   functions with a genetic algorithm or as an ANFIS-style neuro-fuzzy network, with the
   accuracy–carbon trade-off as a multi-objective fitness (NSGA-II).
3. **Real hardware.** Measure energy on a Raspberry Pi and a Jetson with a USB power meter
   to calibrate the device profiles.
4. **Compressing the download too**, for example with model-delta quantization, which would
   roughly double the communication saving.
5. **Per-client fairness.** Measure accuracy on each client's own label distribution, and add
   it as a fuzzy input so under-served clients gain priority.

## 9. Conclusion

AG-FDL shows that the server's choice of **who trains when** is a powerful lever for
the carbon footprint of federated learning. On real 2020 grid traces, a hierarchical fuzzy
scheduler combined with update compression cut CO₂ by **51%** and communication by **44%**,
at a cost of **1.1 accuracy points**. That cost is within seed-to-seed variation, and no client was ever excluded.
The fuzzy scheduler makes these decisions with 18 readable rules, and its monotone rule
structure fixed the starvation that a flat rule base and a pure greedy policy both showed.
Energy-adaptive aggregation, by contrast, saved little and cost accuracy, because compute
is a small share of energy here. Scheduling and compression, not reweighting, are
where the carbon savings are.

---

## References

- Arputharaj, D. R., Rodriguez, C., Rodio, A., & Neglia, G. (2025). Green federated learning via carbon-aware client and time slot scheduling. *arXiv:2509.08980*.
- Cha, N., Du, Z., Wu, C., Yoshinaga, T., Zhong, L., Ma, J., Liu, F., & Ji, Y. (2022). Fuzzy logic based client selection for federated learning in vehicular networks. *IEEE Open Journal of the Computer Society*, 3, 39–50.
- Hsu, T.-M. H., Qi, H., & Brown, M. (2019). Measuring the effects of non-identical data distribution for federated visual classification. *arXiv:1909.06335*.
- Jain, R., Chiu, D.-M., & Hawe, W. (1984). A quantitative measure of fairness and discrimination for resource allocation in shared computer systems. *DEC Research Report TR-301*.
- Karimireddy, S. P., Rebjock, Q., Stich, S., & Jaggi, M. (2019). Error feedback fixes SignSGD and other gradient compression schemes. *ICML*.
- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. *Technical report, University of Toronto*.
- Lai, F., Zhu, X., Madhyastha, H. V., & Chowdhury, M. (2021). Oort: Efficient federated learning via guided participant selection. *USENIX OSDI*.
- Mamdani, E. H., & Assilian, S. (1975). An experiment in linguistic synthesis with a fuzzy logic controller. *International Journal of Man-Machine Studies*, 7(1), 1–13.
- McMahan, B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). Communication-efficient learning of deep networks from decentralized data. *AISTATS*.
- Mehboob, T., Bashir, N., Iglesias, J. O., Zink, M., & Irwin, D. (2023). CEFL: Carbon-efficient federated learning. *arXiv:2310.17972*.
- Nishio, T., & Yonetani, R. (2019). Client selection for federated learning with heterogeneous resources in mobile edge. *IEEE ICC*.
- Qiu, X., Parcollet, T., Fernandez-Marques, J., Gusmão, P. P. B., Gao, Y., Beutel, D. J., Topal, T., Mathur, A., & Lane, N. D. (2023). A first look into the carbon footprint of federated learning. *Journal of Machine Learning Research*, 24(129), 1–23.
- Raju, G. V. S., Zhou, J., & Kisner, R. A. (1991). Hierarchical fuzzy control. *International Journal of Control*, 54(5), 1201–1216.
- Seide, F., Fu, H., Droppo, J., Li, G., & Yu, D. (2014). 1-bit stochastic gradient descent and its application to data-parallel distributed training of speech DNNs. *Interspeech*.
- Stich, S. U., Cordonnier, J.-B., & Jaggi, M. (2018). Sparsified SGD with memory. *NeurIPS*.
- Wiesner, P., Behnke, I., Scheinert, D., Gontarska, K., & Thamsen, L. (2021). Let's wait awhile: How temporal workload shifting can reduce carbon emissions in the cloud. *ACM/IFIP Middleware*.
- Wiesner, P., Khalili, R., Grinwald, D., Agrawal, P., Thamsen, L., & Kao, O. (2024). FedZero: Leveraging renewable excess energy in federated learning. *ACM e-Energy*.
- Yousefpour, A., Guo, S., Shenoy, A., Ghosh, S., Stock, P., Maeng, K., Krüger, S.-W., Rabbat, M., Wu, C.-J., & Mironov, I. (2023). Green federated learning. *arXiv:2303.14604*.
- Zadeh, L. A. (1965). Fuzzy sets. *Information and Control*, 8(3), 338–353.

---

## Acknowledgement of AI assistance

This project was developed with the help of an AI assistant (Anthropic's Claude), used
for code drafting, debugging, experiment scripting, and editing of this report. All design
decisions, experiments and results were reviewed by the author, who can explain every part of
the code. The experiments were run by the project's own scripts, and every number in this
report is produced by those scripts from the logged results (`results/`).
