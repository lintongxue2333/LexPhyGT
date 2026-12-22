# Lex-PhyGT-3C v7

Experimental implementation for coordinated active and reactive power control in reconfigurable distribution networks.

## Configuration

The main suite contains 75 runs across IEEE 33, 69 and 118 with five methods and five seeds. The targeted IEEE 118 suite contains 25 runs under vm_zero and vm_prev observations. Training uses 24 episodes. The v7 local policy omits switch-ID inputs and removes the boundary Volt–Var prior used in v6.

The extended suite adds single-factor ablations, empirical solar/load experiments and frozen-model evaluation under additional perturbations and topology conditions. The archive contains 140 train_summary.json files and 189 checkpoint files in total.

## Environment and evaluation

Use Python 3.11 and install PyTorch plus the listed dependencies. Run these commands from v7/.

```sh
python -m pip install torch
python -m pip install -r requirements.txt
python scripts/verify_environment.py
python scripts/print_results.py
python scripts/generate_figures.py
python scripts/re_eval_checkpoints_bills_soc.py
```

Tables are printed to the terminal. Figures are written under experiments/pv_bess_ev_lex_phygt/figures/. The replay utility evaluates the main-suite checkpoints.

## Independent training

Create a working copy and archive its existing runs_v7_clean, runs_ieee118_v7_targeted and runs_v7_followup directories outside the experiment directory. Existing train_summary.json files cause completed runs to be reused.

```sh
python experiments/pv_bess_ev_lex_phygt/run_lex_phygt_benchmark.py --gpus 0 --max-workers 1
python experiments/pv_bess_ev_lex_phygt/run_ieee118_targeted_ablations.py --gpus 0 --max-workers 1
```

The extended experimental entry point is experiments/pv_bess_ev_lex_phygt/run_v7_extended_suite.py. Inspect its command-line options with --help before selecting its experiments.

## Data and outputs

- Root MAT files contain network cases. NPY files contain load and generation profiles, including gene_pu.npy and load_pu.npy for the extended suite.
- experiments/pv_bess_ev_lex_phygt/lex_phygt_core.py defines the environment, policies and critics.
- runs_v7_clean and runs_ieee118_v7_targeted contain main and targeted results.
- runs_v7_followup contains extended experimental outputs.
- Per-run train_summary.json files record settings, validation history and evaluations. ckpt_ep*.pt files store model states.

Archived results retain their original numeric values. Main comparisons use paired seeds 0–4. Population standard deviations use ddof=0.
