# Design decisions

Each entry gives what we chose, the alternatives considered, and why. These are the
answers to "why did you do it that way?" in the Q&A.

---

### D1. A custom FL simulation loop instead of the Flower framework
- **Chosen:** a ~250-line, single-process FL loop (`src/agfdl/simulation.py`).
- **Alternatives:** Flower (`flwr`) simulation, FedML, TensorFlow Federated.
- **Why:** Flower's simulation engine runs on Ray, which is heavy on a laptop and makes
  runs harder to reproduce exactly. Our contribution is in *scheduling, aggregation and
  accounting*, all of which happen inside the server loop, so a transparent loop makes
  every step visible and testable. The algorithm is exactly FedAvg (McMahan et al. 2017),
  and porting to Flower is listed as future work.

### D2. Dataset and model: CIFAR-10 with a small CNN (545K params, 2.18 MB)
- **Alternatives:** MNIST (too easy, so differences vanish), FEMNIST (heavier pipeline), ResNet (too slow on CPU).
- **Why:** CIFAR-10 is the standard FL benchmark, hard enough that client selection
  matters. A ~0.5M-param CNN is realistic for edge devices and lets us run 24 full experiments on a laptop.

### D3. Non-IID data via Dirichlet(α = 0.5)
- **Why:** Real federated data is not identically distributed. Dirichlet label skew
  (Hsu et al. 2019) is the standard way to simulate it, and α = 0.5 is moderate skew.
  It is also what makes carbon-aware selection *risky*: always picking the same clients
  biases the model toward their classes, which is why we need fairness.

### D4. Real carbon-intensity traces (not synthetic)
- **Chosen:** hourly 2020 traces for California, France, Great Britain and Germany from
  Wiesner et al., *Let's Wait Awhile* (ACM Middleware 2021), derived from ENTSO-E and
  CAISO generation data with IPCC emission factors.
- **Processing:** resampled to hourly; California converted from Pacific time to UTC
  (its daily minimum sits at 11:00 local, when solar peaks), so all regions share one clock.
- **Why these four:** very different profiles. France is nuclear (~56 g/kWh, flat).
  California is solar (clean at midday, dirty at night). GB is wind and gas (variable).
  Germany is coal plus renewables (~313 g/kWh, the dirtiest). This gives both
  **spatial** and **temporal** variation to exploit.
- **1 round = 1 simulated hour:** a realistic FL round cadence (cross-device FL rounds
  take minutes to hours), and it makes grid conditions change during training.
  Each seed starts at midnight on a different (seeded) day of 2020. All methods with the same seed see the same hours.

### D5. Energy model based on work done, not measured wall time
- `compute_kWh = P_device × (samples × sec_per_sample_ref × speed_factor) / 3.6e6`
- `comm_kWh = MB × 0.03 kWh/GB`;  `CO₂ = kWh × carbon_intensity(region, hour)`
- **Alternatives:** measure real wall time / CodeCarbon on the simulating machine.
- **Why:** In a simulation every client runs on the *same* laptop, so measured time says
  nothing about a Raspberry Pi versus a GPU server. Modeling time from the work done
  (samples processed) makes results reproducible on any machine. It is also linear in
  the work, which is what matters for comparing methods.
- **Assumptions (stated openly):** device powers and speeds are representative
  catalogue-level values. The network intensity of 0.03 kWh/GB sits between older
  estimates (~0.06 kWh/GB for 2015, Aslan et al. 2018) and lower recent ones. Server-side
  energy is identical across methods, so it is excluded.

### D6. Greedy scheduler with staleness forcing and a cooldown
- **Rule:** (1) any client idle for ≥ `max_staleness` = 10 rounds is force-selected;
  (2) clients selected in the last `cooldown` = 1 round are skipped; (3) the remaining
  slots go to the lowest expected CO₂ per update (carbon intensity × device energy).
- **Why the cooldown:** without it, the four clients on France's nuclear grid were
  chosen in 44 of 60 rounds (Jain fairness 0.45). The model over-fitted their label mix
  and lost 4 accuracy points. A 1-round cooldown forces rotation among the green clients
  (Jain 0.71) and recovers most of the accuracy, while still cutting CO₂ by about 32% (validation tuning).
- **Alternatives:** probabilistic (softmax) selection or a long-term participation quota.
  The cooldown was chosen because it is one integer and easy to explain.

### D7. Hierarchical fuzzy-logic scheduler (two-stage Mamdani)
- **Stage 1** (9 rules): carbon intensity × normalized device energy → *greenness*.
  **Stage 2** (9 rules): greenness × staleness → *priority* (5 terms). That is 18 rules in total,
  min–max inference, centroid defuzzification.
- **Why hierarchical:** a flat 3-input system needs up to 27 rules, and our first flat
  rule base had a gap. Priority *dropped* as staleness rose from 0 to 3 (a centroid
  artifact), which starved some clients (Jain 0.36). The two-stage rule table is monotone by
  construction ("a stale client on a dirty grid outranks a fresh green one"), and a unit
  test checks that priority never falls as staleness grows.
- **`staleness_scale` = 1.0**, chosen on the validation split from {0.75, 1, 1.5, 2}. Larger
  values save more CO₂ but cost fairness and accuracy. 1.0 gave −27% CO₂ with no accuracy loss.
- **Alternatives:** weighted-sum scoring (needs hand-tuned weights), reinforcement
  learning (needs many training episodes and is a black box), genetic algorithms (offline optimization).
- **Why fuzzy:** the criteria are vague and conflict ("fairly clean grid but a hungry
  device"). Rules encode expert knowledge directly, need no training data, and every
  decision is explainable by the rules that fired.
- **Hand-written engine** (no scikit-fuzzy), unit-tested against a hand-computed centroid.

### D8. Energy-adaptive aggregation = green score + adaptive workload + weights
- `g_i = clip(min_j c_j / c_i, g_min, 1)` with `g_min = 0.7` (tuned; see D11) where `c_i` is the expected CO₂ of client i's update.
- A dirty client does only a fraction `g_i` of its local epoch, so it uses less energy.
- Aggregation weight ∝ samples_processed × g_i^0.5, clipped to [0.25×, 4×] the FedAvg weight.
- **Why:** reweighting alone saves no energy. Coupling it to local workload makes the
  *aggregation* stage actually reduce emissions, while weighting by work done keeps the
  average unbiased in the FedAvg sense. With b = 0 it reduces exactly to FedAvg
  (unit-tested).

### D9. Compression: top-10% sparsification + int8 values + error feedback
- Upload shrinks from 2.18 MB to ~0.27 MB (5 bytes per kept value: an int8 value plus an int32 index).
- **Error feedback** keeps what was not sent and adds it next time, so information is
  delayed, not lost (unit-tested: sent + residual = everything).
- **Only the upload is compressed:** the server broadcasts the full model. This is
  conservative and honest about the total communication saving (~43%, not ~88%).

### D10. Evaluation protocol
- 3 seeds (0, 1, 2), with the same data split, client profiles, start hour and model initialization across methods.
- Accuracy is reported as the mean of the last 3 rounds (less noisy than the final round).
- We report mean ± std, never cherry-picked seeds.

### D11. Hyperparameters tuned on a validation split, never the test set
- `configs/tuning.yaml` holds out 4,000 training images as a validation set, uses 40% of the
  remaining training data, and runs seeds 10 and 11 (different from the reporting seeds 0–2).
- `experiments/tune.py` sweeps the greedy cooldown and max staleness, the fuzzy
  staleness scale, and the aggregation `g_min`, `b` and adaptive workload (16 configs × 2 seeds).
- **Selection rule:** the largest CO₂ saving whose validation accuracy is within ~1–2
  points of FedAvg. Chosen: greedy cooldown 1, fuzzy scale 1.0, `g_min` 0.7.
- **Honest negative finding:** energy-adaptive aggregation saves only 2–4% CO₂ in every
  setting and always costs accuracy (−1.7 to −6.9 points). Scheduling *who* trains is far
  more effective than shrinking *how much* dirty clients train. Figure: `results/plots/tuning_tradeoff.png`.

### D12. Recommended configuration E9 = fuzzy scheduling + compression (no energy-adaptive aggregation)
- Added after the main sweep. The pre-planned "full" configurations (E5, E6) include
  energy-adaptive aggregation, but both validation tuning (D11) and the test ablation show it
  costs accuracy for very little CO₂ (compute is only ~23% of energy here).
- E9 uses only validation-chosen settings. Result: −51% CO₂, −44% communication, −1.1 points.
- Reported transparently as a post-hoc addition in the report (§6.4).


### D13. Second, larger dataset: FEMNIST (professor: "may try a bigger data set")
- LEAF FEMNIST: 814,277 handwritten characters, 62 classes, 3,597 writers. Each writer is
  one client (natural non-IID), and 10% of each writer's samples form the test set (seed 0).
- **Cross-device setting:** 100 random clients are online each round and K=10 are selected,
  for 200 rounds. The availability sequence uses its own RNG, so every method sees the same
  online clients (paired comparison).
- Model: the same CNN shape for 1×28×28 inputs (428K params). Compute time per sample is
  scaled by the MAC ratio (0.0014 s vs 0.002 s).
- **Staleness generalized:** it counts rounds a client was *online but not chosen*. With
  every client always online (CIFAR) this equals the old definition, and CIFAR results are
  bit-identical. Because selection probability is 0.10 instead of 0.25, the fuzzy staleness
  scale is 0.4.
- No retuning on FEMNIST: all other settings come from the CIFAR validation tuning, which
  tests whether they transfer.

### D14. Extension: GA-tuned fuzzy membership functions (computational intelligence)
- Each input (carbon, energy, staleness) gets 2 breakpoints that define a 3-term Ruspini
  partition, for 6 genes. Rules and output sets are fixed, so the system stays readable.
- Fitness = CO₂ saving % − 10·max(0, accuracy drop − 1), measured on the CIFAR **validation**
  split (seed 10, common random numbers). Settings: population 8, 5 generations, tournament,
  BLX-0.3, Gaussian mutation, 2 elites, hand-designed system in the initial population.
- **Top-3 re-checked on a second seed (11).** The single-seed winner overfit (3.3-point
  drop) and was rejected. The selected genome is carbon [195, 303], energy [0.5, 0.9],
  staleness [3.0, 12.0].
- Test-set result (CIFAR, 3 seeds): −35.5% CO₂ / −0.72 points, vs −25.3% / −0.40 for
  the hand-designed scheduler. Trade-off: Jain index 0.77 → 0.68.
