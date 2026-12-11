# TFRS: Trust-Feasible Relay Selection for Dense NR Sidelink IoT Networks

This repository contains the MATLAB simulation code, the configuration, the analysis and figure scripts, and all result files for the paper:

> S. O. Ekwe and J. B. Mwangama, "Trust-Feasible Relay Selection: Trust as an Admission Condition for UE-to-Network Relaying in Dense NR Sidelink IoT Networks," *Telecom* (MDPI), 2026.

Release v1.0.0 holds the code and results of the final, peer-reviewed version of the paper. All results were produced with MATLAB R2023a.

TFRS is a closed-loop relay selection scheme for layer-2 UE-to-network relaying (3GPP Release 17). In every decision epoch, the gNB (or its edge server) runs five stages:

1. It estimates a trust score for every directed device–relay pair. The score starts from a ridge-regression prior on behavioural features and is updated with a discounted Beta model from the PDCP delivery outcomes, with pooling of each relay's record across devices.
2. It admits only pairs whose admission score reaches the threshold Γ, whose devices are within range, and whose relay is capable.
3. It forms small communities and selects relay heads and transmit powers with MOEA/D, for service utility, energy efficiency and 90th-percentile latency, under a soft QoS and relay-lifetime budget. Every candidate solution applies the relay-or-direct rule: the "save resources, do no harm" test and the self-interest test.
4. It deploys the feasible solution closest to the ideal point or, when no solution is feasible, the one with the smallest violation.
5. It updates the trust scores from the delivery outcomes of the relays used.

## Repository structure

```
TFRS/
├── README.md                       this file
├── LICENSE                         MIT licence
├── CITATION.cff                    citation metadata
├── code/
│   ├── TFRS_SIMULATION.m           complete simulator (all experiments of the paper)
│   ├── TFRS_PAPER_FIGURES.m        draws Figs. 4-14 from the result files
│   └── TFRS_PAIRWISE_FIGURE.m      draws Fig. 15 from the result files
├── analysis/
│   ├── adaptation_metrics.py       adaptation table (Table 10) and its paired tests
│   └── appendix_b_tests.py         multiplicity checks (Table A1) and epoch-7 tests (Table A2)
└── results/                        CSV files behind every table and figure of the paper
```

## Requirements

- MATLAB R2021b or later, with the Statistics and Machine Learning Toolbox (`TreeBagger`, `signrank`, `tiedrank`). The paper results were produced with MATLAB R2023a.
- Python 3.9 or later with `pandas`, `numpy` and `scipy`, for the two scripts in `analysis/` only.
- Optional: the UNSW-IoTraffic dataset, for the real-data test of the behavioural prior (see below).

## Drawing the paper figures

The figure scripts read the CSV files in `results/`, so no simulation is needed.

1. Open `code/TFRS_PAPER_FIGURES.m` in MATLAB and run it. It draws Figs. 4 to 14.
2. Run `code/TFRS_PAIRWISE_FIGURE.m`. It draws Fig. 15.

The figures are written to `results/paper_figures/` as PDF (vector) and PNG (600 dpi). Every curve shows the mean over the scenarios, with the 95% confidence interval of the mean as error bars or shaded bands. To draw the figures of your own run, set `resultsDir` at the top of each script to its `TFRS_Results_<timestamp>` folder.

Figs. 1 to 3 (system model, signalling and flowchart) are diagrams and are not drawn from data.

## Running the simulation

1. Open `code/TFRS_SIMULATION.m` in MATLAB.
2. For a short test run, set `p.quick_debug = true` in `init_params`, then run the script. The results are written to a new folder `TFRS_Results_<timestamp>` in the current folder.
3. To reproduce the paper, keep `p.quick_debug = false`, which is the default. A full run takes several hours, so try the quick test first.

`p.run_mode` in `init_params` selects the experiments:

- `'revision'` (default) runs the main comparison versus density (including TFRS with trust used only as a weight), the component analysis with its per-epoch results, the sweep of ACK losses not caused by the relay, and the paired statistics.
- `'full'` also runs the admission-threshold sweep, the malicious-device sweep, the ridge versus Random-Forest prior comparison, the solver benchmark and the scaling test.

The result files in `results/` come from two runs with the same code base and settings. The threshold sweep, the malicious-device sweep, the prior comparison, the solver benchmark and the scaling test come from a full run. All other files come from a revision run, which added the new metrics and experiments requested in peer review. The revision run reproduces every value of the earlier run for TFRS, Cao-Social and Militano-Coalition exactly (run times aside), because the added method and metrics use their own random seeds and are never used by the optimiser.

Without the Statistics and Machine Learning Toolbox, the Random-Forest prior comparison is skipped, and the paired tests fall back to a sign test instead of the Wilcoxon signed-rank test, so the p-values then differ from the paper.

### Paper configuration

The results in the paper were produced with the default settings of `init_params`, including:

| Parameter | Value |
|---|---|
| `p.random_seed` | 17 |
| `p.quick_debug` | `false` |
| `p.network_sizes` | `[100 150 200 250 300]` |
| `p.fb_MC` (scenarios per density) | 20 |
| `p.fb_pop`, `p.fb_gen` (MOEA/D) | 60, 60 |
| `p.methods` | TFRS, Cao-Social, Militano-Coalition |
| `p.extra_methods` | TFRS with trust used only as a weight |
| `p.ablation_network_size`, `p.ablation_MC` | 150, 20 |
| `p.sweep_network_size`, `p.sweep_MC` | 150, 15 |
| `p.ack_loss_values` (mean ACK loss not caused by the relay) | `[0 0.05 0.10 0.20]` |
| `p.solver_network_size`, `p.solver_MC`, `p.solver_gen` | 150, 20, 120 |
| `p.scalability_sizes`, `p.scalability_MC` | `[100 200 400 800]`, 10 |
| `p.feature_noise_scale` | 3 |
| `p.tfrs_threshold` (admission threshold Γ) | 0.7 |
| `p.ridge_alpha` (ridge penalty λ) | 1 |
| `p.feasibility_tolerance` (violation budget τ) | 0.15 |
| `p.Lreq_h` (T_req) | 10 |

All random draws are seeded from `p.random_seed`, so a run with the same settings reproduces the result files.

### Names in the code and in the paper

| Code | Paper |
|---|---|
| honest device | altruistic device |
| latent reliability (`lat`) | forwarding probability ℓ |
| `qEst` | trust score q̂ |
| `beta_kappa`, `beta_gamma` | prior strength κ, ACK discount ω |
| `pool_lambda` | pooling cap ζ_max |
| `feasibility_tolerance` | violation budget τ |
| drift | behaviour change (altruistic to compromised) |
| ablation | component analysis |
| `TFRS_TRUST_WEIGHT` | TFRS with trust used only as a weight |
| `UuLoadRetx` | gNB RB load with retransmissions |
| `EffOutageFraction` | QoS outage with forwarding losses |
| `AckExtraLoss` | mean ACK loss not caused by the relay |

### Real-data test (optional)

The real-data test of the behavioural prior uses the UNSW-IoTraffic dataset (Wannigama et al., *IEEE Data Descriptions*, 2025, doi:10.1109/ieeedata.2025.3602010). The dataset is not redistributed here. Download its flow files and set `p.unsw_dataset_root` to the folder that contains them. If the folder is not found, this test is skipped and every other experiment still runs.

## Where each result of the paper comes from

| Paper item | Result file(s) |
|---|---|
| Simulation parameters (Tables 3 and 5) | `simulation_parameters.csv`, `qos_service_requirements.csv` |
| Ridge versus Random-Forest prior (Table 7) | `prior_comparison_synthetic.csv`, `prior_comparison_real.csv`, `prior_comparison_closed_loop_summary.csv` |
| Results versus density (Figs. 4, 5, 7) and paired tests (Table 8, Table A1) | `framework_raw_results.csv`, `framework_summary_results.csv`, `paired_statistical_tests_allN.csv` |
| Holm correction across 16 and 80 tests (Appendix B) and epoch-7 tests (Table A2) | `paired_statistical_tests_allN.csv`, `framework_epoch_trajectories.csv`, then `python analysis/appendix_b_tests.py` |
| RB load with retransmissions and outage with forwarding losses (Fig. 6) | `framework_raw_results.csv` (columns `UuLoadRetx`, `EffOutageFraction`) |
| Results by service class (Table 9) | `qos_by_service_summary.csv` |
| Epoch trajectories (Figs. 8 and 9) | `framework_epoch_trajectories.csv` |
| Adaptation after the behaviour change (Table 10) | `framework_epoch_trajectories.csv`, then `python analysis/adaptation_metrics.py` |
| TFRS against trust used only as a weight (Fig. 10) | `framework_raw_results.csv` (Method `TFRS_TRUST_WEIGHT`), `paired_tests_trust_weight_allN.csv` |
| Component analysis (Table 11) and its per-epoch results (Fig. 11) | `ablation_raw_results.csv`, `ablation_summary_results.csv`, `ablation_epoch_trajectories.csv` |
| Admission-threshold sensitivity (Fig. 12) | `threshold_raw_results.csv`, `threshold_summary_results.csv` |
| Malicious-device sweep (Fig. 13) | `robustness_raw_results.csv`, `robustness_summary_results.csv` |
| ACK losses not caused by the relay (Fig. 14) | `ack_loss_raw_results.csv`, `ack_loss_summary_results.csv` |
| Front structure (Table 12) and pairwise trade-offs (Fig. 15) | `tfrs_front_pool_N*.csv`, `tfrs_front_envelope_N*.csv` |
| Solver comparison (Table 13) | `solver_raw_results.csv`, `solver_summary_results.csv` |
| Scaling (Table 14) | `scalability_raw_results.csv`, `scalability_summary_results.csv` |

## Key implementation details

- **Behavioural features and forwarding probability:** `sample_behaviour_features`, `features_from_latent`.
- **Delivery (ACK) outcomes:** `run_closed_loop`. For every relayed pair and epoch, the number of delivered monitored packets is drawn from Binomial(M = 20, ℓ). In the ACK-loss sweep, a monitored packet can also be lost although the relay forwarded it.
- **Trust score:** `epoch_estimate`. This covers the pooled prior and the Beta posterior mean.
- **Constrained exploration:** `explore_admission`.
- **Relay-or-direct rule:** `evaluate_with_rule`. It is applied inside the evaluation of every candidate solution, after which the resource allocation, the objectives and the violation V(z) are recomputed.
- **Fallback:** if MOEA/D finds no feasible solution, the solution with the smallest V(z) is deployed (`solve_moead`).
- **Hypervolume:** `approximate_hypervolume`. Per scenario and epoch, the feasible solutions of TFRS, Cao-Social and Militano-Coalition are pooled. The reference point lies 5% of the observed range below the worst value of each objective, and the volume is estimated with 40,000 Monte Carlo samples.
- **Paired tests:** Wilcoxon signed-rank test over the paired scenarios, with Holm correction across the baselines per density and metric, bootstrap 95% confidence intervals of the median difference, and the matched-pairs rank-biserial correlation (Kerby, 2014) as effect size (`run_paired_statistics`).

## Licence

This code is released under the MIT licence; see `LICENSE`.

## Citation

If you use this code, please cite the paper above (see `CITATION.cff`).

## Contact

Stephen O. Ekwe, Department of Electrical Engineering, University of Cape Town (ekwste001@myuct.ac.za).
