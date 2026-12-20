# Lex-PhyGT-3C v6

Research implementation for coordinated active and reactive power control in reconfigurable distribution networks.

Install PyTorch and the dependencies in requirements.txt. Run commands from this directory.

```sh
python -m pip install -r requirements.txt
python scripts/verify_environment.py
python scripts/print_results.py
python scripts/generate_figures.py
python scripts/re_eval_checkpoints_bills_soc.py
```

Experiments and checkpoints are stored under experiments/pv_bess_ev_lex_phygt.
Training scripts reuse existing train_summary.json files. Use a separate output directory for independent training.
