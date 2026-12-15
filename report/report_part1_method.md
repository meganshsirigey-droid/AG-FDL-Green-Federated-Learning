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
