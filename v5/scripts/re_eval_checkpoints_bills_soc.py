"""
Portable Checkpoint Billing & Terminal-SoC Re-Evaluator (`scripts/re_eval_checkpoints_bills_soc.py`)
===================================================================================================
Re-evaluates saved PyTorch Actor checkpoints (requires Full Package with `.pt` weights)
across IEEE 33, 69, and 118 on the locked 8-day continuous test windows to verify:
  - Raw Grid-Import TOU Bill ($/d)
  - Inventory-Adjusted TOU Bill ($/d, settled at $78/MWh)
  - Terminal Mean SoC (initial SoC = 0.500)
Usage:
    python scripts/re_eval_checkpoints_bills_soc.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

PKG_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = PKG_ROOT / "experiments" / "pv_bess_ev_lex_phygt"
sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(EXP_DIR))

import numpy as np
import torch

from lex_phygt_core import (
    DecentralizedZonalPVBESSActorGroup,
    MultiScaleSmartGridEnv,
    PhysicalZeroPolicy,
    RuleDroopTOUPolicy,
)

OUT_ROOT = EXP_DIR / "runs_v5_clean"
TEST_BLOCKS = [(290, 4), (325, 4)]
ALGORITHMS = ["myopic_mlp_3c", "full_td_mlp_3c", "lex_mlp_3c", "naivesum_phygt_3c", "lex_phygt_3c"]


def eval_detailed(policy, env, blocks, device, topo_mode="scheduled", fixed_topo_id=0):
    policy.eval()
    tot_ploss_mwh = tot_step_viol = tot_bus_viol_pct = tot_raw_tou = tot_inv_tou = tot_obj = 0.0
    max_peak_mw = -1e9
    end_socs = []
    total_days = sum(nd for _, nd in blocks)
    total_steps = total_days * 96
    with torch.no_grad():
        for start_day, n_days in blocks:
            obs = env.reset(day_idx=start_day, topo_mode=topo_mode, fixed_topo_id=fixed_topo_id)
            for _ in range(n_days * 96):
                act = policy(torch.as_tensor(obs, dtype=torch.float32, device=device)).cpu().numpy()
                obs, rew_vec, _, info, _, _ = env.step(act)
                tot_ploss_mwh += info["p_loss_mw"] * 0.25
                tot_step_viol += info["step_viol"]
                tot_bus_viol_pct += info["bus_viol_pct"]
                tot_inv_tou += info["tou_cost_dollars"]
                tot_raw_tou += info["raw_tou_dollars"]
                tot_obj += float(rew_vec[0] + rew_vec[1] + rew_vec[2])
                max_peak_mw = max(max_peak_mw, info["grid_import_mw"])
            end_socs.append(float(np.mean(env.soc)))
    n_d = float(total_days)
    return {
        "daily_total_obj": tot_obj / n_d,
        "viol_step_pct": 100.0 * tot_step_viol / total_steps,
        "bus_viol_pct": tot_bus_viol_pct / total_steps,
        "daily_ploss_mwh": tot_ploss_mwh / n_d,
        "daily_raw_tou_usd": tot_raw_tou / n_d,
        "daily_inv_adj_tou_usd": tot_inv_tou / n_d,
        "terminal_soc_mean": float(np.mean(end_socs)),
        "peak_import_mw": max_peak_mw,
    }


def main() -> None:
    sample_ckpt = OUT_ROOT / "ieee118_reconfig" / "checkpoints" / "lex_phygt_3c_seed0" / "ckpt_ep18.pt"
    if not sample_ckpt.is_file():
        print("[Note] `.pt` checkpoints are not included in the lightweight Core zip.")
        print("       Use `LexPhyGT_SmartGrid_Full_With_Checkpoints.zip` to re-run checkpoint power-flow rollouts,")
        print("       or run `python scripts/print_results.py` to inspect all locked JSON summaries.")
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for feeder in [33, 69, 118]:
        scen_tag = f"ieee{feeder}_reconfig"
        env = MultiScaleSmartGridEnv(env_name=feeder, enable_reconfig=True, seed=1000)
        for alg in ALGORITHMS:
            vals = []
            for s in range(5):
                run_dir = OUT_ROOT / scen_tag / "checkpoints" / f"{alg}_seed{s}"
                ts = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
                best_ep = int(ts["best_val_episode"])
                actor = DecentralizedZonalPVBESSActorGroup(env, hidden_dim=192).to(device)
                ck = torch.load(run_dir / f"ckpt_ep{best_ep}.pt", map_location=device, weights_only=False)
                actor.load_state_dict(ck["actor_state_dict"], strict=True)
                r = eval_detailed(actor, env, TEST_BLOCKS, device, "scheduled")
                orig = ts["test_eval"]["best_val"]["scheduled_smartgrid"]
                assert abs(r["daily_inv_adj_tou_usd"] - orig["daily_tou_bill_usd"]) < 1e-2
                vals.append(r)
            print(
                f"[Verified IEEE {feeder:3d} | {alg:18s}] Viol={np.mean([x['viol_step_pct'] for x in vals]):5.2f}% | "
                f"Ploss={np.mean([x['daily_ploss_mwh'] for x in vals]):.3f} | "
                f"InvAdjTOU=${np.mean([x['daily_inv_adj_tou_usd'] for x in vals]):.1f} | "
                f"RawTOU=${np.mean([x['daily_raw_tou_usd'] for x in vals]):.1f} | "
                f"TermSoC={np.mean([x['terminal_soc_mean'] for x in vals]):.3f}"
            )


if __name__ == "__main__":
    main()
