# Lex-PhyGT-3C

Source code, network data, experimental results and pretrained models for coordinated active/reactive power control of photovoltaic generation, battery storage and electric-vehicle charging in reconfigurable distribution networks.

## Versions

| Setting | v5 | v6 | v7 |
|---|---|---|---|
| Episodes per training run | 18 | 24 | 24 |
| Training steps per main run | 3,456 | 4,608 | 4,608 |
| Actor switch-ID inputs | Included | Omitted by default | Omitted by default |
| Boundary Volt–Var prior | Absent | Enabled | Disabled by default |
| Learning-rate schedule | Constant | Cosine annealing | Cosine annealing |
| Validation checkpoint candidates | 6, 12, 18 | 12, 18, 24 | 12, 18, 24 |
| Fixed final checkpoint | 18 | 24 | 24 |
| Main and targeted runs | 75 + 25 | 75 + 25 | 75 + 25 |
| Additional training runs | — | — | 40 |
| Archived checkpoints | 130 | 144 | 189 |

v6 revises topology sampling and checkpoint selection relative to v5. v7 removes the actor boundary prior and adds controlled single-factor experiments and empirical generation/load evaluations. Multiple settings change between versions, so isolated effects should be assessed using controlled experiments.

## Start here

Clone this repository, select a version and follow its instructions.

```sh
git clone https://github.com/lintongxue2333/LexPhyGT.git
cd LexPhyGT
```

- [v5 environment, evaluation and training](v5/README.md)
- [v6 environment, evaluation and training](v6/README.md)
- [v7 environment, evaluation, training and extended experiments](v7/README.md)

## Directory structure

Each version contains Env.py, MAT network cases, NPY input profiles, requirements.txt, scripts/ and experiments/pv_bess_ev_lex_phygt/. The experiment directory contains lex_phygt_core.py, the main and targeted training scripts, figures/ and runs_*/ result directories. v7 additionally contains gene_pu.npy, load_pu.npy and run_v7_extended_suite.py.

Within each result directory, scenario/checkpoints/method_seedN/train_summary.json records per-run settings, validation history and evaluations. Checkpoints are named ckpt_epN.pt. Aggregate JSON files retain per-seed values. Archived results correspond to the supplied version-specific checkpoints.

## Main evaluation protocol

The main suite uses IEEE 33, 69 and 118 networks, five methods and seeds 0–4, totaling 75 runs. The targeted IEEE 118 suite contains two methods with vm_zero observations and three with vm_prev, totaling 25 runs.

Known topologies 0–2 are used for training. Topology 3 is held out for evaluation. Validation uses days 245–248. Test blocks cover days 290–293 and 325–328, with 96 time steps per day. Each four-day block starts with an environment reset and carries storage state within the block.

vm_zero supplies the current zero-control reference voltage. vm_prev supplies the preceding time step's post-action voltage. best_val selects the validation checkpoint. final_ep uses the fixed training endpoint. Both scheduled switching and held-out topology results are recorded. Extended v7 experiments define additional profiles and evaluation conditions in their script and outputs.

## Metrics

| Field | Meaning |
|---|---|
| viol_step_pct | Percentage of time steps with a bus voltage violation |
| bus_viol_pct | Mean percentage of violating buses across time steps |
| daily_ploss_mwh | Daily active-energy loss, MWh |
| daily_raw_tou_usd | Daily grid-import expenditure, USD |
| daily_inv_adj_tou_usd | Daily expenditure adjusted for storage inventory change at 78 USD/MWh |
| terminal_soc_mean | Mean storage state of charge at evaluation block endpoints |
| peak_import_mw | Peak grid-import power, MW |

Standard deviations use the population convention, ddof=0, across the five seeds. Per-seed values remain available in the result JSON files.
