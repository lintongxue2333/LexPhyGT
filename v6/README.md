# Lex-PhyGT-3C v6

[Version comparison and metric definitions](../README.md)

## Install the environment

Run from LexPhyGT/v6. Python 3.11 is recommended. The dependency file specifies minimum versions. Install PyTorch separately, using a CUDA-enabled build compatible with the machine for GPU execution.

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux/macOS, then run:

```sh
python -m pip install torch
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Evaluate supplied results and models

```sh
python scripts/verify_environment.py
python scripts/print_results.py
python scripts/generate_figures.py
python scripts/re_eval_checkpoints_bills_soc.py
```

The verification script checks environment and model consistency and prints ALL CHECKS PASSED. Tables are printed to the terminal. Figures are written to experiments/pv_bess_ev_lex_phygt/figures/. Existing images at the same paths are regenerated.

The replay command loads validation-selected models for the 75 main experiments and evaluates scheduled switching. It prints 15 method/network summaries and checks inventory-adjusted bills against per-run summaries. The targeted and held-out-topology evaluations are produced by the training scripts and recorded in the result JSON files.

## Train the 100 main and targeted runs from initialization

Make a working copy of this version. In that copy, move both existing result directories to an archive location outside the experiment directory:

- experiments/pv_bess_ev_lex_phygt/runs_v6_upgraded
- experiments/pv_bess_ev_lex_phygt/runs_ieee118_v6_targeted

The training scripts recreate these directories. Existing train_summary.json files cause completed runs to be reused. Keep the input arrays in the version root.

From the working copy root, run:

```sh
python experiments/pv_bess_ev_lex_phygt/run_lex_phygt_benchmark.py --gpus 0 --max-workers 1
python experiments/pv_bess_ev_lex_phygt/run_ieee118_targeted_ablations.py --gpus 0 --max-workers 1
```

These commands use one worker on GPU 0 and train 75 main runs followed by 25 targeted runs. The default training length is 24 episodes. Main scripts use CPU when CUDA is unavailable. Restarting a batch reuses complete summaries and retrains unfinished runs from initialization.

After both commands finish, rerun the evaluation commands above to inspect the new results.

## Locate outputs

Paths below are relative to experiments/pv_bess_ev_lex_phygt/.

- runs_v6_upgraded/lex_phygt_3feeder_results.json contains main-suite aggregates.
- runs_ieee118_v6_targeted/ieee118_targeted_ablation_results.json contains targeted-suite aggregates.
- runs_*/logs/ contains logs from local batch execution.
- runs_*/scenario/checkpoints/method_seedN/train_summary.json contains validation history and evaluations.
- ckpt_ep*.pt files in each run directory contain model states. Read best_val_episode to select the validation checkpoint, or use ckpt_ep24.pt for the fixed endpoint.
