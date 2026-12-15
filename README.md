# AG-FDL: Adaptive Green Federated Deep Learning
### A Carbon-Aware Framework for Sustainable AI at the Edge

MS Project (CSC 8930), Georgia State University. Meghansh Siregey.

AG-FDL is a simulated federated-learning (FL) framework that trains a CIFAR-10 model across
20 heterogeneous edge clients located on four real electricity grids. It reduces CO₂
emissions, energy, and communication compared with standard **FedAvg**, while keeping accuracy close. It combines:

| # | Component | What it does | Code |
|---|---|---|---|
| 1 | **Carbon-aware scheduling** | Each round, prefer clients whose grid is cleanest *right now* (greedy), with fairness rules (staleness forcing + 1-round cooldown) | `scheduling/greedy.py` |
| 2 | **Fuzzy-logic scheduler** ⭐ | Two-stage (hierarchical) Mamdani fuzzy inference: carbon × device energy → greenness, then greenness × staleness → priority (18 readable rules). This is the computational-intelligence contribution | `scheduling/fuzzy.py` |
| 3 | **Energy-adaptive aggregation** | Green score per client, so dirty clients do less local work and green updates get more weight | `aggregation.py` |
| 4 | **Lightweight compression** | Top-10% sparsification + int8 values + error feedback on uploads | `compression.py` |
| 5 | **GA-tuned fuzzy sets** (extension) | A genetic algorithm tunes the fuzzy membership functions (6 genes) on a validation split; the rules stay fixed and readable | `experiments/ga_tune.py` |

Two datasets: **CIFAR-10** (20 clients, cross-silo) and **FEMNIST** (3,597 real writers,
100 online and 10 selected per round, cross-device). Paper: `report/ieee/paper.pdf` (IEEE 2-column).

Results: see [`results/SUMMARY.md`](results/SUMMARY.md) and [`results/tables/summary.md`](results/tables/summary.md).

---

## Quick start (macOS / Linux)

```bash
cd AG-FDL-Green-Federated-Learning
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q tests                      # 30 unit tests (energy math, fuzzy, compression, ...)
streamlit run dashboard/app.py                 # the demo dashboard
```

CIFAR-10 is read from `data/cifar/` (either `cifar-10-python.tar.gz` or the extracted
`cifar-10-batches-py/`). If neither is there, torchvision downloads it.

### Run experiments
```bash
# one experiment, demo size (~1 min)
python experiments/run.py --exp configs/experiments/E6_full_fuzzy.yaml --quick

# one experiment, full size (~7 min on a laptop CPU)
python experiments/run.py --exp configs/experiments/E1_fedavg.yaml --seed 0

# hyperparameter tuning on a held-out VALIDATION split (seeds 10, 11; ~1.5 h)
python experiments/tune.py

# all 11 experiments x 3 seeds (resumable; skips finished runs)
python experiments/run_all.py
python experiments/make_tables.py && python experiments/make_plots.py

# GA tuning of the fuzzy membership functions (validation split; ~4 h, resumable)
python experiments/ga_tune.py

# FEMNIST: put the LEAF parquet files in data/femnist/ (Hugging Face flwrlabs/femnist), then
python experiments/prepare_femnist.py
python experiments/run_all.py --dataset femnist          # ~6 min per run
python experiments/make_tables.py --dataset femnist && python experiments/make_plots.py --dataset femnist

# IEEE paper tables, then compile
python experiments/make_latex_tables.py
cd report/ieee && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```
Override any setting from the command line: `--set fl.rounds=20 train.lr=0.01`.

---

## Headline results (test set, 3 seeds)

| Configuration | CO₂ vs FedAvg | Data sent | Accuracy vs FedAvg |
|---|---|---|---|
| Fuzzy scheduling only (E7) | −25% | ±0% | −0.4 pts |
| Compression only (E4) | −34% | −44% | −1.0 pts |
| Full AG-FDL, fuzzy (E6) | −55% | −44% | −2.1 pts |
| **Recommended: fuzzy + compression (E9)** | **−51%** | **−44%** | **−1.1 pts** |
| GA-tuned fuzzy only (E10) | −36% | ±0% | −0.7 pts |
| GA-tuned fuzzy + compression (E11) | −58% | −44% | −1.7 pts |

CIFAR-10 above. FEMNIST (3,597 writers, same settings, no re-tuning):

| Configuration | CO₂ vs FedAvg | Data sent | Accuracy vs FedAvg |
|---|---|---|---|
| Fuzzy scheduling only (E7) | −63% | ±0% | −0.0 pts |
| **Recommended: fuzzy + compression (E9)** | **−79%** | **−44%** | **−0.2 pts** |
| GA-tuned fuzzy only (E10) | −38% | ±0% | +0.1 pts |

The GA-tuned thresholds do not transfer to FEMNIST (see the paper, §V-C).
Full table: `results/tables_femnist/summary.md`.

Full table: `results/tables/summary.md` · summary: `results/SUMMARY.md`.

## Experiments (ablation)

| ID | Scheduler | Aggregation | Compression | Purpose |
|---|---|---|---|---|
| E1 | random | FedAvg | none | **baseline** (standard FedAvg) |
| E2 | greedy | FedAvg | none | effect of carbon-aware scheduling |
| E7 | fuzzy | FedAvg | none | fuzzy vs greedy scheduling |
| E8 | random | energy-adaptive | none | effect of energy-adaptive aggregation |
| E4 | random | FedAvg | top-k + int8 | effect of compression |
| E3 | greedy | energy-adaptive | none | scheduling + aggregation |
| E5 | greedy | energy-adaptive | top-k + int8 | **full AG-FDL (greedy)** |
| E6 | fuzzy | energy-adaptive | top-k + int8 | **full AG-FDL (fuzzy)** |
| E9 | fuzzy | FedAvg | top-k + int8 | **recommended**: fuzzy + compression |
| E10 | GA-tuned fuzzy | FedAvg | none | extension: GA-tuned membership functions |
| E11 | GA-tuned fuzzy | FedAvg | top-k + int8 | GA-tuned fuzzy + compression |

Setup: 20 clients, 5 per round, 60 rounds (1 round = 1 simulated hour), 1 local epoch,
SGD (lr 0.02, momentum 0.9), batch 32, non-IID Dirichlet(α = 0.5), small CNN (545K
params, 2.18 MB). Seeds 0, 1, 2. All methods with the same seed share the data split,
client profiles, model initialization, and simulated start time.

---

## Energy and carbon model (all assumptions explicit)

```
compute_kWh = P_device × (samples × 0.002 s × speed_factor) / 3.6e6
comm_kWh    = MB_transferred × 0.03 kWh/GB        (download full model + upload update)
CO₂ (g)     = (compute_kWh + comm_kWh) × carbon_intensity(region, hour)
```

| Device | Power (W) | Speed factor (× reference laptop time) |
|---|---|---|
| Raspberry Pi | 6 | 8.0 |
| Smartphone | 4 | 3.0 |
| Laptop (reference) | 40 | 1.0 |
| Jetson-class edge GPU | 15 | 0.5 |
| GPU server | 250 | 0.1 |

**Carbon data:** real hourly 2020 traces from Wiesner et al., *"Let's Wait Awhile: How
Temporal Workload Shifting Can Reduce Carbon Emissions in the Cloud"*, ACM Middleware 2021
([repo](https://github.com/dos-group/lets-wait-awhile)). They are based on ENTSO-E (France,
Great Britain, Germany) and CAISO (California) generation data, converted to hourly UTC by
`experiments/prepare_carbon.py`.

| Region | Mean gCO₂/kWh | Range | Character |
|---|---|---|---|
| France | 56 | 20–116 | nuclear, flat |
| Great Britain | 213 | 65–384 | wind + gas, variable |
| California | 280 | 54–424 | solar: clean midday, dirty night |
| Germany | 313 | 102–593 | coal + renewables |

Why model compute time instead of measuring it: all clients run on one machine during
simulation, so measured time cannot represent a Pi versus a GPU server. Work-based
modeling is reproducible and machine-independent. See `DECISIONS.md` for every design choice.

---

## Repository layout

```
configs/            base.yaml (full), quick.yaml (demo size), experiments/E*.yaml
data/carbon/        hourly UTC traces (+ raw/ originals)
src/agfdl/
  simulation.py     the FL server loop (select → train → compress → account → aggregate → evaluate)
  client.py         local SGD training + evaluation
  data.py           CIFAR-10 loading, IID / Dirichlet partitions
  model.py          small CNN
  carbon.py         carbon traces + lookup by simulated hour
  energy.py         device profiles, energy/CO₂ model
  scheduling/       random, greedy (carbon-aware + fairness), fuzzy (hierarchical Mamdani)
  aggregation.py    FedAvg + energy-adaptive weights/green scores
  compression.py    int8, top-k, top-k+int8, error feedback
  metrics.py        Jain fairness, rounds-to-target
experiments/        run.py, run_all.py, make_tables.py, make_plots.py, prepare_carbon.py
dashboard/app.py    Streamlit demo (results, live run, fuzzy explainer, grid data)
tests/              unit tests
results/            per-run logs, tables, plots
report/  slides/    write-up, presentation, Q&A prep
DECISIONS.md        design decisions with alternatives and reasons
```

## Acknowledgement of AI assistance
Parts of the implementation and documentation were developed with the help of an AI
assistant (Claude, Anthropic). All design choices, results and claims were reviewed by the author.
