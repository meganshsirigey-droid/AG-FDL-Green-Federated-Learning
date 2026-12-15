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
