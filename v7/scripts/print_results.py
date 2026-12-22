"""
Print All Experimental Results & Paired-Seed Win Counts
Directly from Locked `v7` JSON Results (`scripts/print_results.py`)
==============================================================================
Usage:
    python scripts/print_results.py
"""
from __future__ import annotations

import json
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = PKG_ROOT / "experiments" / "pv_bess_ev_lex_phygt"


def paired_wins(a_vals, b_vals, lower_better=True):
    wins = 0
    for av, bv in zip(a_vals, b_vals):
        if lower_better:
            if av < bv - 1e-9 or (abs(av) < 1e-9 and abs(bv) < 1e-9):
                wins += 1
        else:
            if av > bv + 1e-9:
                wins += 1
    return wins


def main() -> None:
    v6 = json.loads((EXP_DIR / "runs_v7_clean" / "lex_phygt_3feeder_results.json").read_text(encoding="utf-8"))
    targ = json.loads((EXP_DIR / "runs_ieee118_v7_targeted" / "ieee118_targeted_ablation_results.json").read_text(encoding="utf-8"))

    print("=" * 120)
    print("TABLES I & II: 3-FEEDER BENCHMARK (v7 Clean, vm_zero Protocol, 5 Paired Seeds 0..4, Shared Test Windows Day 290-293 & 325-328)")
    print("=" * 120)
    for feeder in [118, 33, 69]:
        skey = f"ieee{feeder}_reconfig"
        f_v6 = v6[skey]
        print(f"\n### Feeder: IEEE {feeder}-Bus ###")
        for mode in ["scheduled_smartgrid", "unseen_contingency_topo"]:
            print(f"  [{mode}]")
            for rkey in ["physical_zero", "rule_droop_tou"]:
                rv = f_v6["references"][rkey][mode]
                print(
                    f"    {rkey:18s} | StepViol={rv['viol_step_pct']:6.2f}% | BusViol={rv['bus_viol_pct']:5.3f}% | "
                    f"Ploss={rv['daily_ploss_mwh']:6.3f} MWh | "
                    f"InvAdjTOU=${rv['daily_inv_adj_tou_usd']:7.1f} (Raw=${rv['daily_raw_tou_usd']:7.1f}, SoC={rv['terminal_soc_mean']:.3f}) | "
                    f"Peak={rv['peak_import_mw']:5.2f} MW | Obj={rv['daily_total_obj']:7.2f}"
                )
            for akey in ["myopic_mlp_3c", "full_td_mlp_3c", "lex_mlp_3c", "naivesum_phygt_3c", "lex_phygt_3c"]:
                av = f_v6["algorithms"][akey]["aggregate"]["best_val"][mode]
                print(
                    f"    {akey:18s} | StepViol={av['viol_step_pct']['mean']:5.2f}±{av['viol_step_pct']['std']:4.2f}% | "
                    f"BusViol={av['bus_viol_pct']['mean']:5.3f}% | "
                    f"Ploss={av['daily_ploss_mwh']['mean']:5.3f}±{av['daily_ploss_mwh']['std']:5.3f} | "
                    f"InvAdjTOU=${av['daily_inv_adj_tou_usd']['mean']:7.1f}±{av['daily_inv_adj_tou_usd']['std']:5.1f} "
                    f"(Raw=${av['daily_raw_tou_usd']['mean']:7.1f}, SoC={av['terminal_soc_mean']['mean']:.3f}) | "
                    f"Peak={av['peak_import_mw']['mean']:5.2f}±{av['peak_import_mw']['std']:4.2f} | "
                    f"Obj={av['daily_total_obj']['mean']:7.2f}±{av['daily_total_obj']['std']:5.2f}"
                )
            g_d = f_v6["algorithms"]["lex_phygt_3c"]["aggregate"]["best_val"][mode]
            b_d = f_v6["algorithms"]["lex_mlp_3c"]["aggregate"]["best_val"][mode]
            wv_le = paired_wins(g_d["viol_step_pct"]["per_seed"], b_d["viol_step_pct"]["per_seed"], True)
            wv_lt = sum(a < b - 1e-9 for a, b in zip(g_d["viol_step_pct"]["per_seed"], b_d["viol_step_pct"]["per_seed"]))
            wp = paired_wins(g_d["daily_ploss_mwh"]["per_seed"], b_d["daily_ploss_mwh"]["per_seed"], True)
            wt = paired_wins(g_d["daily_inv_adj_tou_usd"]["per_seed"], b_d["daily_inv_adj_tou_usd"]["per_seed"], True)
            wo = paired_wins(g_d["daily_total_obj"]["per_seed"], b_d["daily_total_obj"]["per_seed"], False)
            print(f"      -> Paired Seed Wins (lex_phygt_3c vs lex_mlp_3c): Viol<={wv_le}/5 (strict<{wv_lt}/5) | Ploss<{wp}/5 | InvAdjTOU<{wt}/5 | Obj>{wo}/5")

    print("\n" + "=" * 120)
    print("TABLE III: IEEE 118 EQUAL-SUPERVISION ABLATION & FIELD-MEASUREMENT (`vm_prev`) VERIFICATION (5 Paired Seeds 0..4)")
    print("=" * 120)
    tz = targ["vm_zero_ablation_and_surrogate"]["algorithms"]
    tp = targ["vm_prev_field_measurement_3ladder"]["algorithms"]
    tp_refs = targ["vm_prev_field_measurement_3ladder"]["references"]

    print("\n  [Protocol 1: vm_zero — Equal-Supervision & Held-Out 384-Sample AC Power-Flow Bank]")
    for mode in ["scheduled_smartgrid", "unseen_contingency_topo"]:
        print(f"    >> {mode}")
        for akey in ["lex_dualsup_mlp_3c", "lex_phygt_3c"]:
            d = tz[akey]["aggregate"]["best_val"][mode]
            ac_p = tz[akey]["ac_critic_params"]
            print(
                f"      {akey:20s} [AC={ac_p:7,d}] | StepViol={d['viol_step_pct']['mean']:5.2f}±{d['viol_step_pct']['std']:4.2f}% | "
                f"Ploss={d['daily_ploss_mwh']['mean']:.3f}±{d['daily_ploss_mwh']['std']:.3f} | "
                f"InvAdjTOU=${d['daily_inv_adj_tou_usd']['mean']:.1f} (Raw=${d['daily_raw_tou_usd']['mean']:.1f}, SoC={d['terminal_soc_mean']['mean']:.3f}) | "
                f"Peak={d['peak_import_mw']['mean']:.2f}±{d['peak_import_mw']['std']:.2f} | BankV_RMSE={d['bank_v_rmse_milli_pu']['mean']:.2f}±{d['bank_v_rmse_milli_pu']['std']:.2f} m-pu | "
                f"BankPl_MAE={d['bank_pl_total_mae_kw']['mean']:.1f}±{d['bank_pl_total_mae_kw']['std']:.1f} kW"
            )

    print("\n  [Protocol 2: vm_prev = V_{t-1}^{post} — Pure Field-Measurement Local Execution (No Online Power-Flow Solver)]")
    for mode in ["scheduled_smartgrid", "unseen_contingency_topo"]:
        print(f"    >> {mode}")
        for rkey in ["physical_zero", "rule_droop_tou"]:
            rv = tp_refs[rkey][mode]
            print(
                f"      {rkey:20s} [Reference ] | StepViol={rv['viol_step_pct']:5.2f}%      | "
                f"Ploss={rv['daily_ploss_mwh']:.3f}       | "
                f"InvAdjTOU=${rv['daily_inv_adj_tou_usd']:.1f} (Raw=${rv['daily_raw_tou_usd']:.1f}, SoC={rv['terminal_soc_mean']:.3f}) | "
                f"Peak={rv['peak_import_mw']:.2f} | Obj={rv['daily_total_obj']:.2f}"
            )
        for akey in ["lex_mlp_3c", "lex_dualsup_mlp_3c", "lex_phygt_3c"]:
            d = tp[akey]["aggregate"]["best_val"][mode]
            ac_p = tp[akey]["ac_critic_params"]
            surr_str = (
                f" | BankV_RMSE={d['bank_v_rmse_milli_pu']['mean']:.2f}±{d['bank_v_rmse_milli_pu']['std']:.2f} m-pu"
                f" | BankPl_MAE={d['bank_pl_total_mae_kw']['mean']:.1f}±{d['bank_pl_total_mae_kw']['std']:.1f} kW"
                if d.get("bank_v_rmse_milli_pu") is not None else ""
            )
            print(
                f"      {akey:20s} [AC={ac_p:7,d}] | StepViol={d['viol_step_pct']['mean']:5.2f}±{d['viol_step_pct']['std']:4.2f}% | "
                f"Ploss={d['daily_ploss_mwh']['mean']:.3f}±{d['daily_ploss_mwh']['std']:.3f} | "
                f"InvAdjTOU=${d['daily_inv_adj_tou_usd']['mean']:.1f} (Raw=${d['daily_raw_tou_usd']['mean']:.1f}, SoC={d['terminal_soc_mean']['mean']:.3f}) | "
                f"Peak={d['peak_import_mw']['mean']:.2f}±{d['peak_import_mw']['std']:.2f} | Obj={d['daily_total_obj']['mean']:.2f}" + surr_str
            )
        g_d = tp["lex_phygt_3c"]["aggregate"]["best_val"][mode]
        for bkey in ["lex_mlp_3c", "lex_dualsup_mlp_3c"]:
            b_d = tp[bkey]["aggregate"]["best_val"][mode]
            wv = sum(a < b - 1e-9 for a, b in zip(g_d["viol_step_pct"]["per_seed"], b_d["viol_step_pct"]["per_seed"]))
            wp = paired_wins(g_d["daily_ploss_mwh"]["per_seed"], b_d["daily_ploss_mwh"]["per_seed"], True)
            wt = paired_wins(g_d["daily_inv_adj_tou_usd"]["per_seed"], b_d["daily_inv_adj_tou_usd"]["per_seed"], True)
            wo = paired_wins(g_d["daily_total_obj"]["per_seed"], b_d["daily_total_obj"]["per_seed"], False)
            print(f"        -> Paired Seed Wins (lex_phygt_3c vs {bkey:18s}): StrictViol<{wv}/5 | Ploss<{wp}/5 | InvAdjTOU<{wt}/5 | Obj>{wo}/5")


if __name__ == "__main__":
    main()
