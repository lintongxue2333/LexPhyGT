# Lex-PhyGT-3C v6

Research implementation for coordinated active and reactive power control in reconfigurable distribution networks.

Use Python 3.11 and install PyTorch separately with `python -m pip install torch`. For GPU execution, use a CUDA-enabled PyTorch build compatible with the machine. The dependency file specifies minimum versions. Run commands from this directory.

```sh
python -m pip install -r requirements.txt
python scripts/verify_environment.py
python scripts/print_results.py
python scripts/generate_figures.py
python scripts/re_eval_checkpoints_bills_soc.py
```

Experiments and checkpoints are stored under experiments/pv_bess_ev_lex_phygt.
Training scripts reuse existing train_summary.json files. Use a separate output directory for independent training.

## Independent training

Create a working copy of this version outside the repository. In the copy, move the existing `experiments/pv_bess_ev_lex_phygt/runs_v6_upgraded` and `experiments/pv_bess_ev_lex_phygt/runs_ieee118_v6_targeted` directories to an archive location. This gives training empty output locations while retaining the supplied datasets. Existing train_summary.json files cause runs to be skipped.

From the working copy root, run the two commands below. They select GPU 0 and a single worker. Each experiment trains for 24 episodes. Scripts use CPU when CUDA is unavailable.

```sh
python experiments/pv_bess_ev_lex_phygt/run_lex_phygt_benchmark.py --gpus 0 --max-workers 1
python experiments/pv_bess_ev_lex_phygt/run_ieee118_targeted_ablations.py --gpus 0 --max-workers 1
```

The commands execute 75 main runs and 25 targeted runs. Completed runs are reused on restart. Interrupted runs without a summary restart training. After both suites finish, run the verification, table, figure and replay commands above.

## Outputs

Paths are relative to experiments/pv_bess_ev_lex_phygt.

- `runs_v6_upgraded/lex_phygt_3feeder_results.json` contains the main aggregate results.
- `runs_ieee118_v6_targeted/ieee118_targeted_ablation_results.json` contains the targeted aggregate results.
- Each scenario's `checkpoints/<method>_seed<N>/train_summary.json` stores validation history and test metrics.
- The same directory holds `ckpt_ep*.pt` files. Read best_val_episode to select the validation checkpoint. Use ckpt_ep24.pt for the fixed endpoint.
- Batch execution creates logs under each result directory's logs folder.
- Verification prints ALL CHECKS PASSED. Result tables are printed to the terminal. Figures are written to figures/. Replay prints 15 method/network summaries covering 75 runs.

[Version comparison, protocol and metric definitions](../README.md)
