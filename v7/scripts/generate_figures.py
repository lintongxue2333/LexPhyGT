"""
Portable Relative-Path Figure Generator (`scripts/generate_figures.py`)
=============================================================================
Regenerates both publication figures directly from the locked `v7` JSON files into:
    experiments/pv_bess_ev_lex_phygt/figures/
Usage:
    python scripts/generate_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = PKG_ROOT / "experiments" / "pv_bess_ev_lex_phygt"
FIG_DIR = EXP_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

V7_PATH = EXP_DIR / "runs_v7_clean" / "lex_phygt_3feeder_results.json"
TG_PATH = EXP_DIR / "runs_ieee118_v7_targeted" / "ieee118_targeted_ablation_results.json"


def make_3feeder_6panel(res_path: Path, out_png: Path) -> Path:
    data = json.loads(res_path.read_text(encoding="utf-8"))
    scens = ["ieee33_reconfig", "ieee69_reconfig", "ieee118_reconfig"]
    feeder_labels = {
        "ieee33_reconfig": "IEEE 33-Bus\n(4 Zones, 8 Act)",
        "ieee69_reconfig": "IEEE 69-Bus\n(4 Zones, 9 Act)",
        "ieee118_reconfig": "IEEE 118-Bus\n(3 Zones, 18 Act)",
    }
    methods = [
        ("physical_zero", "Physical\nZero", "#95a5a6", True),
        ("rule_droop_tou", "Rule-Droop\n+TOU", "#7f8c8d", True),
        ("myopic_mlp_3c", "Myopic\nMLP-3C", "#e67e22", False),
        ("full_td_mlp_3c", "FullTD\nMLP-3C", "#8e44ad", False),
        ("lex_mlp_3c", "Lex-MLP-3C\n(No Graph)", "#2980b9", False),
        ("naivesum_phygt_3c", "NaiveSum\nPhyGT-3C", "#d35400", False),
        ("lex_phygt_3c", "Lex-PhyGT-3C\n(Proposed)", "#0F766E", False),
    ]

    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 9.4, "axes.titlesize": 10.6, "axes.labelsize": 9.4})
    fig, axes = plt.subplots(2, 3, figsize=(17.6, 10.3), dpi=200)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Multi-Timescale PV-SVG-BESS-EVCS Smart Grid Benchmark (IEEE 33 · 69 · 118 Bus, 5 Paired Seeds, Pure Critic-Driven v7)",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )

    def _get(scen_key, mkey, mode_key, metric_key):
        fobj = data[scen_key]
        if mkey in fobj["references"]:
            return fobj["references"][mkey][mode_key][metric_key], 0.0
        agg = fobj["algorithms"][mkey]["aggregate"]["best_val"][mode_key][metric_key]
        return agg["mean"], agg["std"]

    xf = np.arange(len(scens))
    w = 0.115

    # (a) Scheduled StepViol%
    ax = axes[0, 0]
    for mi, (mk, mlabel, col, _) in enumerate(methods):
        vals, stds = zip(*[_get(sc, mk, "scheduled_smartgrid", "viol_step_pct") for sc in scens])
        pos = xf + (mi - 3.0) * w
        ax.bar(pos, vals, yerr=stds, capsize=2, width=w * 0.92, color=col, alpha=0.90, label=mlabel.replace("\n", " "))
        if mk == "lex_phygt_3c":
            for i, v in enumerate(vals):
                ax.text(pos[i], v + stds[i] + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F766E")
    ax.set_xticks(xf)
    ax.set_xticklabels([feeder_labels[s] for s in scens])
    ax.set_ylabel("Step Voltage Violation Rate (%, ↓)")
    ax.set_title("(a) Voltage Violation Rate (Scheduled Reconfiguration)")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="upper right", fontsize=6.9, ncol=2, framealpha=0.92)

    # (b) Active Line Loss (% of Physical Zero)
    ax = axes[0, 1]
    for mi, (mk, mlabel, col, _) in enumerate(methods):
        if mk == "physical_zero":
            continue
        norm_v, norm_s, raw_v = [], [], []
        for sc in scens:
            z0, _ = _get(sc, "physical_zero", "scheduled_smartgrid", "daily_ploss_mwh")
            v, s = _get(sc, mk, "scheduled_smartgrid", "daily_ploss_mwh")
            norm_v.append(100.0 * v / z0)
            norm_s.append(100.0 * s / z0)
            raw_v.append(v)
        pos = xf + (mi - 3.5) * (w * 1.06)
        ax.bar(pos, norm_v, yerr=norm_s, capsize=2, width=w, color=col, alpha=0.90)
        if mk in ("lex_mlp_3c", "lex_phygt_3c"):
            for i, (nv, rv, ns) in enumerate(zip(norm_v, raw_v, norm_s)):
                ax.text(pos[i], nv + ns + 1.6, f"{nv:.1f}%\n({rv:.2f})", ha="center", va="bottom", fontsize=6.7,
                        fontweight="bold" if mk == "lex_phygt_3c" else "normal",
                        color="#0F766E" if mk == "lex_phygt_3c" else "#1b4f72")
    ax.axhline(100.0, color="#7f8c8d", linestyle="--", linewidth=1.2)
    ax.set_xticks(xf)
    ax.set_xticklabels([feeder_labels[s] for s in scens])
    ax.set_ylabel("Daily Active Line Loss (% of Physical Zero, ↓)")
    ax.set_title("(b) Active Ohmic Line Loss (MWh/day & % of Zero)")
    ax.grid(axis="y", alpha=0.28)
    ax.set_ylim(0, 165)

    # (c) Inventory-Adjusted TOU Cost (% of Physical Zero)
    ax = axes[0, 2]
    for mi, (mk, mlabel, col, _) in enumerate(methods):
        if mk == "physical_zero":
            continue
        norm_v, norm_s = [], []
        for sc in scens:
            z0, _ = _get(sc, "physical_zero", "scheduled_smartgrid", "daily_tou_bill_usd")
            v, s = _get(sc, mk, "scheduled_smartgrid", "daily_tou_bill_usd")
            norm_v.append(100.0 * v / z0)
            norm_s.append(100.0 * s / z0)
        pos = xf + (mi - 3.5) * (w * 1.06)
        ax.bar(pos, norm_v, yerr=norm_s, capsize=2, width=w, color=col, alpha=0.90)
        if mk == "lex_phygt_3c":
            for i, (nv, ns) in enumerate(zip(norm_v, norm_s)):
                ax.text(pos[i], nv + ns + 1.2, f"{nv:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0F766E")
    ax.axhline(100.0, color="#7f8c8d", linestyle="--", linewidth=1.2)
    ax.set_xticks(xf)
    ax.set_xticklabels([feeder_labels[s] for s in scens])
    ax.set_ylabel("Inventory-Adjusted TOU Cost (% of Zero, ↓)")
    ax.set_title("(c) Inventory-Adjusted Daily TOU Cost ($78/MWh ΔE)")
    ax.grid(axis="y", alpha=0.28)
    ax.set_ylim(50, 110)

    # (d) Window-Max Substation Peak Import
    ax = axes[1, 0]
    for mi, (mk, mlabel, col, _) in enumerate(methods):
        if mk == "physical_zero":
            continue
        norm_v, norm_s, raw_v = [], [], []
        for sc in scens:
            z0, _ = _get(sc, "physical_zero", "scheduled_smartgrid", "peak_import_mw")
            v, s = _get(sc, mk, "scheduled_smartgrid", "peak_import_mw")
            norm_v.append(100.0 * v / z0)
            norm_s.append(100.0 * s / z0)
            raw_v.append(v)
        pos = xf + (mi - 3.5) * (w * 1.06)
        ax.bar(pos, norm_v, yerr=norm_s, capsize=2, width=w, color=col, alpha=0.90)
        if mk == "lex_phygt_3c":
            for i, (nv, rv, ns) in enumerate(zip(norm_v, raw_v, norm_s)):
                ax.text(pos[i] + 0.03, nv + ns + 1.4, f"{nv:.1f}%\n({rv:.2f}MW)", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#0F766E")
    ax.axhline(100.0, color="#7f8c8d", linestyle="--", linewidth=1.2)
    ax.set_xticks(xf)
    ax.set_xticklabels([feeder_labels[s] for s in scens])
    ax.set_ylabel("Window-Max Substation Import (% of Zero, ↓)")
    ax.set_title("(d) Window-Max Substation Peak Import")
    ax.grid(axis="y", alpha=0.28)
    ax.set_ylim(55, 115)

    # (e) Zero-Shot Held-Out Topology StepViol%
    ax = axes[1, 1]
    for mi, (mk, mlabel, col, _) in enumerate(methods):
        vals, stds = zip(*[_get(sc, mk, "unseen_contingency_topo", "viol_step_pct") for sc in scens])
        pos = xf + (mi - 3.0) * w
        ax.bar(pos, vals, yerr=stds, capsize=2, width=w * 0.92, color=col, alpha=0.90)
        if mk in ("lex_mlp_3c", "lex_phygt_3c"):
            for i, v in enumerate(vals):
                x_off = 0.035 if mk == "lex_phygt_3c" else 0.0
                y_off = 1.0 if mk == "lex_phygt_3c" else 1.3
                ax.text(pos[i] + x_off, v + stds[i] + y_off, f"{v:.2f}%", ha="center", va="bottom", fontsize=6.9,
                        fontweight="bold" if mk == "lex_phygt_3c" else "normal",
                        color="#0F766E" if mk == "lex_phygt_3c" else "#1b4f72")
    ax.set_xticks(xf)
    ax.set_xticklabels([feeder_labels[s] for s in scens])
    ax.set_ylabel("Zero-Shot Held-Out Topology Violation (%, ↓)")
    ax.set_title("(e) Zero-Shot Unseen Contingency Topology Safety")
    ax.grid(axis="y", alpha=0.28)
    ax.set_ylim(0, 50)

    # (f) Daily Composite Objective Gain over Myopic (paired seed difference mean ± paired SD)
    ax = axes[1, 2]
    rl_methods = [m for m in methods if not m[3]]
    for mi, (mk, mlabel, col, _) in enumerate(rl_methods):
        d_vals, d_stds = [], []
        for sc in scens:
            alg_ps = data[sc]["algorithms"][mk]["aggregate"]["best_val"]["scheduled_smartgrid"]["daily_total_obj"]["per_seed"]
            myo_ps = data[sc]["algorithms"]["myopic_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["daily_total_obj"]["per_seed"]
            diffs = [float(a - b) for a, b in zip(alg_ps, myo_ps)]
            d_vals.append(float(np.mean(diffs)))
            d_stds.append(float(np.std(diffs)))
        pos = xf + (mi - 2.0) * 0.15
        ax.bar(pos, d_vals, yerr=d_stds, capsize=2.5, width=0.135, color=col, alpha=0.90, label=mlabel.replace("\n", " "))
        if mk in ("lex_mlp_3c", "lex_phygt_3c"):
            for i, (dv, ds) in enumerate(zip(d_vals, d_stds)):
                y_pos = (dv + ds + 1.5) if dv >= 0 else (dv - ds - 6.5)
                lbl = f"{dv:+.2f}" if abs(dv) < 0.1 else f"{dv:+.1f}"
                ax.text(pos[i], y_pos, lbl, ha="center", va="bottom", fontsize=7.3,
                        fontweight="bold" if mk == "lex_phygt_3c" else "normal",
                        color="#0F766E" if mk == "lex_phygt_3c" else "#1b4f72")
    ax.axhline(0.0, color="#2c3e50", linewidth=1.0)
    ax.set_xticks(xf)
    ax.set_xticklabels([feeder_labels[s] for s in scens])
    ax.set_ylabel("Paired Composite Objective Gain ΔObj vs Myopic (↑)")
    ax.set_title("(f) Paired Objective Gain over Myopic (Scheduled)")
    ax.grid(axis="y", alpha=0.28)
    ax.set_ylim(-100, 24)
    ax.legend(loc="lower left", fontsize=7.4, framealpha=0.93)

    fig.text(
        0.5, 0.01,
        "Note: Each feeder uses 5 independent paired training seeds (0..4) sharing two continuous 4-day test windows (Day 290–293 & Day 325–328, 768 steps). Error bars show ±1 SD (paired ΔObj SD in (f)).",
        ha="center", fontsize=8.8, color="#334155"
    )
    plt.tight_layout(rect=[0, 0.028, 1, 0.955])
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def make_ieee118_4panel(res_path: Path, targ_path: Path, out_png: Path) -> Path:
    v7 = json.loads(res_path.read_text(encoding="utf-8"))
    targ = json.loads(targ_path.read_text(encoding="utf-8"))

    v7_118 = v7["ieee118_reconfig"]["algorithms"]
    tz = targ["vm_zero_ablation_and_surrogate"]["algorithms"]
    tp = targ["vm_prev_field_measurement_3ladder"]["algorithms"]

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2), dpi=220)
    fig.patch.set_facecolor("white")

    C_SCALAR = "#64748B"
    C_DUALSUP = "#D97706"
    C_PHYGT = "#0F766E"

    # Panel (a)
    ax = axes[0, 0]
    x_groups = [0, 1, 3, 4]
    mlp_sched_pl = v7_118["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["daily_ploss_mwh"]["per_seed"]
    phy_sched_pl = v7_118["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["daily_ploss_mwh"]["per_seed"]
    mlp_unseen_pl = v7_118["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["daily_ploss_mwh"]["per_seed"]
    phy_unseen_pl = v7_118["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["daily_ploss_mwh"]["per_seed"]

    mlp_sched_v = v7_118["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["viol_step_pct"]["mean"]
    phy_sched_v = v7_118["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["viol_step_pct"]["mean"]
    mlp_unseen_v = v7_118["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["viol_step_pct"]["mean"]
    phy_unseen_v = v7_118["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["viol_step_pct"]["mean"]

    means_pl = [np.mean(mlp_sched_pl), np.mean(phy_sched_pl), np.mean(mlp_unseen_pl), np.mean(phy_unseen_pl)]
    stds_pl = [np.std(mlp_sched_pl), np.std(phy_sched_pl), np.std(mlp_unseen_pl), np.std(phy_unseen_pl)]
    ax.bar(x_groups, means_pl, yerr=stds_pl, width=0.62, color=[C_SCALAR, C_PHYGT, C_SCALAR, C_PHYGT],
           alpha=0.84, capsize=4, edgecolor="#1E293B", linewidth=0.9)

    for s in range(5):
        ax.plot([0, 1], [mlp_sched_pl[s], phy_sched_pl[s]], color="#334155", alpha=0.6, lw=1.3, marker="o", markersize=4.5, zorder=5)
        ax.plot([3, 4], [mlp_unseen_pl[s], phy_unseen_pl[s]], color="#334155", alpha=0.6, lw=1.3, marker="o", markersize=4.5, zorder=5)

    pct_s = 100.0 * (means_pl[1] - means_pl[0]) / means_pl[0]
    pct_u = 100.0 * (means_pl[3] - means_pl[2]) / means_pl[2]
    viol_tags = [
        f"{means_pl[0]:.2f}±{stds_pl[0]:.2f} MWh\n(越限 {mlp_sched_v:.2f}%)",
        f"{means_pl[1]:.2f}±{stds_pl[1]:.2f} MWh\n(越限 {phy_sched_v:.2f}%)",
        f"{means_pl[2]:.2f}±{stds_pl[2]:.2f} MWh\n(越限 {mlp_unseen_v:.2f}%)",
        f"{means_pl[3]:.2f}±{stds_pl[3]:.2f} MWh\n(越限 {phy_unseen_v:.2f}%)",
    ]
    for xi, m_val, s_val, tag in zip(x_groups, means_pl, stds_pl, viol_tags):
        y_top = (m_val + s_val + 0.30)
        ax.text(xi, y_top, tag, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.93))

    win_s = sum(p < m - 1e-9 for p, m in zip(phy_sched_pl, mlp_sched_pl))
    win_u = sum(p < m - 1e-9 for p, m in zip(phy_unseen_pl, mlp_unseen_pl))
    ax.annotate(f"{win_s}/5 配对种子改善\n({pct_s:.1f}% 网损)", xy=(0.5, 8.95), xytext=(0.5, 8.95),
                ha="center", va="center", fontsize=8.8, color="#0F766E", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4", alpha=0.95))
    ax.annotate(f"{win_u}/5 配对种子改善\n({pct_u:.1f}% 网损)", xy=(3.5, 8.95), xytext=(3.5, 8.95),
                ha="center", va="center", fontsize=8.8, color="#0F766E", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4", alpha=0.95))

    ax.set_xticks(x_groups)
    ax.set_xticklabels(["Lex-MLP-3C\n(常规重构)", "Lex-PhyGT-3C\n(常规重构)", "Lex-MLP-3C\n(留出未见拓扑)", "Lex-PhyGT-3C\n(留出未见拓扑)"])
    ax.set_ylabel("日均有功网损 (MWh/d)")
    ax.set_ylim(4.0, 9.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(a) IEEE 118 主实验批次逐种子配对轨迹 (表 I, v7)")

    cats = ["常规重构\n(vm_zero 协议)", "留出拓扑\n(vm_zero 协议)", "常规重构\n(局部 vm_prev)", "留出拓扑\n(局部 vm_prev)"]
    x = np.arange(len(cats))
    w = 0.25

    def _collect(metric):
        s_m = [
            v7_118["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["mean"],
            v7_118["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["mean"],
            tp["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["mean"],
            tp["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["mean"],
        ]
        s_e = [
            v7_118["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["std"],
            v7_118["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["std"],
            tp["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["std"],
            tp["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["std"],
        ]
        d_m = [
            tz["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["mean"],
            tz["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["mean"],
            tp["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["mean"],
            tp["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["mean"],
        ]
        d_e = [
            tz["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["std"],
            tz["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["std"],
            tp["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["std"],
            tp["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["std"],
        ]
        p_m = [
            tz["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["mean"],
            tz["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["mean"],
            tp["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["mean"],
            tp["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["mean"],
        ]
        p_e = [
            tz["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["std"],
            tz["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["std"],
            tp["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["std"],
            tp["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["std"],
        ]
        return (s_m, s_e), (d_m, d_e), (p_m, p_e)

    # Panel (b)
    ax = axes[0, 1]
    (v_s, e_s), (v_d, e_d), (v_p, e_p) = _collect("viol_step_pct")
    b1 = ax.bar(x - w, v_s, yerr=e_s, width=w, color=C_SCALAR, label="Lex-MLP-3C (标量监督, 1.27M)", capsize=3, edgecolor="#1E293B", lw=0.8)
    b2 = ax.bar(x, v_d, yerr=e_d, width=w, color=C_DUALSUP, label="Lex-DualSup-MLP-3C (等物理监督无图, 1.33M)", capsize=3, edgecolor="#1E293B", lw=0.8)
    b3 = ax.bar(x + w, v_p, yerr=e_p, width=w, color=C_PHYGT, label="Lex-PhyGT-3C (等物理监督+图编码, 0.42M)", capsize=3, edgecolor="#1E293B", lw=0.8)
    for bg, vg, eg in [(b1, v_s, e_s), (b2, v_d, e_d), (b3, v_p, e_p)]:
        for rect, val, err in zip(bg, vg, eg):
            ax.text(rect.get_x() + rect.get_width() / 2.0, val + err + 0.10, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.axvline(1.5, color="#94A3B8", linestyle=":", lw=1.4)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("断面电压越限率 (%)")
    ax.set_ylim(0, 4.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.92)
    ax.set_title("(b) IEEE 118 等监督消融与部署局部观测核验 (越限率对比)")

    # Panel (c)
    ax = axes[1, 0]
    surr_cats = ["vm_zero\n常规重构", "vm_zero\n留出未见拓扑", "局部 vm_prev\n常规重构", "局部 vm_prev\n留出未见拓扑"]
    xs = np.arange(len(surr_cats))
    ws = 0.30
    rmse_flat = [
        tz["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["bank_v_rmse_milli_pu"]["mean"],
        tz["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["bank_v_rmse_milli_pu"]["mean"],
        tp["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["bank_v_rmse_milli_pu"]["mean"],
        tp["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["bank_v_rmse_milli_pu"]["mean"],
    ]
    rmse_phy = [
        tz["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["bank_v_rmse_milli_pu"]["mean"],
        tz["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["bank_v_rmse_milli_pu"]["mean"],
        tp["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["bank_v_rmse_milli_pu"]["mean"],
        tp["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["bank_v_rmse_milli_pu"]["mean"],
    ]
    std_flat = [
        tz["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["bank_v_rmse_milli_pu"]["std"],
        tz["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["bank_v_rmse_milli_pu"]["std"],
        tp["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["bank_v_rmse_milli_pu"]["std"],
        tp["lex_dualsup_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["bank_v_rmse_milli_pu"]["std"],
    ]
    std_phy = [
        tz["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["bank_v_rmse_milli_pu"]["std"],
        tz["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["bank_v_rmse_milli_pu"]["std"],
        tp["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["bank_v_rmse_milli_pu"]["std"],
        tp["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["bank_v_rmse_milli_pu"]["std"],
    ]
    bf = ax.bar(xs - ws / 2, rmse_flat, yerr=std_flat, width=ws, color=C_DUALSUP, label="Lex-DualSup-MLP-3C (扁平无图编码)", capsize=3, edgecolor="#1E293B", lw=0.8)
    bp = ax.bar(xs + ws / 2, rmse_phy, yerr=std_phy, width=ws, color=C_PHYGT, label="Lex-PhyGT-3C (节点-支路图编码)", capsize=3, edgecolor="#1E293B", lw=0.8)
    for rect, val, err in zip(bf, rmse_flat, std_flat):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val + err + 0.45, f"{val:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#92400E")
    for rect, val, err in zip(bp, rmse_phy, std_phy):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val + err + 0.45, f"{val:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F766E")
    ax.axvline(1.5, color="#94A3B8", linestyle=":", lw=1.4)
    ax.set_xticks(xs)
    ax.set_xticklabels(surr_cats)
    ax.set_ylabel("留出 AC 潮流电压代理 RMSE (milli-p.u.)")
    ax.set_ylim(0, 25.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.6, framealpha=0.92)
    ax.set_title("(c) 留出测试库 (384 固定状态-动作对) 动作后母线电压预测精度")

    # Panel (d)
    ax = axes[1, 1]
    (pl_s, ps_s), (pl_d, ps_d), (pl_p, ps_p) = _collect("daily_ploss_mwh")
    q1 = ax.bar(x - w, pl_s, yerr=ps_s, width=w, color=C_SCALAR, label="Lex-MLP-3C", capsize=3, edgecolor="#1E293B", lw=0.8)
    q2 = ax.bar(x, pl_d, yerr=ps_d, width=w, color=C_DUALSUP, label="Lex-DualSup-MLP-3C", capsize=3, edgecolor="#1E293B", lw=0.8)
    q3 = ax.bar(x + w, pl_p, yerr=ps_p, width=w, color=C_PHYGT, label="Lex-PhyGT-3C", capsize=3, edgecolor="#1E293B", lw=0.8)
    for bg, vg, eg in [(q1, pl_s, ps_s), (q2, pl_d, ps_d), (q3, pl_p, ps_p)]:
        for rect, val, err in zip(bg, vg, eg):
            ax.text(rect.get_x() + rect.get_width() / 2.0, val + err + 0.14, f"{val:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.axvline(1.5, color="#94A3B8", linestyle=":", lw=1.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["常规重构\n(vm_zero)", "留出拓扑\n(vm_zero)", "常规重构\n(局部 vm_prev)", "留出拓扑\n(局部 vm_prev)"])
    ax.set_ylabel("日均有功网损 (MWh/d)")
    ax.set_ylim(4.0, 9.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax.set_title("(d) IEEE 118 等监督消融与局部观测核验 (表 III, 有功网损)")

    fig.suptitle("IEEE 118 光-储-充配电网：主对照配对轨迹、等物理监督消融、共同潮流库精度与局部观测核验 (v7 纯净版)", fontsize=12.6, fontweight="bold", y=0.985)
    fig.text(0.5, 0.012, "注：(a) 取自表 I 主实验批次 (5 配对种子)；(b)–(d) 中 DualSup-MLP 与 PhyGT 取自表 III 同批次配对训练模型 (vm_zero 下 Lex-MLP 引用表 I 基准)。误差棒为五种子标准差。", ha="center", fontsize=8.9, color="#334155")
    plt.tight_layout(rect=[0.0, 0.032, 1.0, 0.958])
    plt.savefig(out_png, dpi=220)
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    p1 = make_3feeder_6panel(V7_PATH, FIG_DIR / "lex_phygt_pv_bess_ev_3feeder.png")
    p2 = make_ieee118_4panel(V7_PATH, TG_PATH, FIG_DIR / "ieee118_ablation_and_field_obs.png")
    print(f"Regenerated both figures ->\n  1. {p1}\n  2. {p2}")
