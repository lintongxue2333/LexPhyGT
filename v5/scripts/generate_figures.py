"""
Portable Relative-Path Figure Generator (`scripts/generate_figures.py`)
=============================================================================
Regenerates both publication figures directly from the locked JSON files into:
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


def plot_ieee118_4panel() -> Path:
    v5 = json.loads((EXP_DIR / "runs_v5_clean" / "lex_phygt_3feeder_results.json").read_text(encoding="utf-8"))
    targ = json.loads((EXP_DIR / "runs_ieee118_targeted" / "ieee118_targeted_ablation_results.json").read_text(encoding="utf-8"))

    k118 = next(k for k in v5.keys() if "118" in str(k))
    v5_118 = v5[k118]["algorithms"]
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
    mlp_sched_pl = v5_118["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["daily_ploss_mwh"]["per_seed"]
    phy_sched_pl = v5_118["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["daily_ploss_mwh"]["per_seed"]
    mlp_unseen_pl = v5_118["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["daily_ploss_mwh"]["per_seed"]
    phy_unseen_pl = v5_118["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["daily_ploss_mwh"]["per_seed"]

    mlp_sched_v = v5_118["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["viol_step_pct"]["mean"]
    phy_sched_v = v5_118["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"]["viol_step_pct"]["mean"]
    mlp_unseen_v = v5_118["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["viol_step_pct"]["mean"]
    phy_unseen_v = v5_118["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"]["viol_step_pct"]["mean"]

    means_pl = [np.mean(mlp_sched_pl), np.mean(phy_sched_pl), np.mean(mlp_unseen_pl), np.mean(phy_unseen_pl)]
    stds_pl = [np.std(mlp_sched_pl), np.std(phy_sched_pl), np.std(mlp_unseen_pl), np.std(phy_unseen_pl)]
    ax.bar(x_groups, means_pl, yerr=stds_pl, width=0.62, color=[C_SCALAR, C_PHYGT, C_SCALAR, C_PHYGT], alpha=0.82, capsize=4, edgecolor="#1E293B", linewidth=0.9)

    for s in range(5):
        ax.plot([0, 1], [mlp_sched_pl[s], phy_sched_pl[s]], color="#334155", alpha=0.55, lw=1.2, marker="o", markersize=4.5, zorder=5)
        ax.plot([3, 4], [mlp_unseen_pl[s], phy_unseen_pl[s]], color="#334155", alpha=0.55, lw=1.2, marker="o", markersize=4.5, zorder=5)

    viol_tags = [
        f"{means_pl[0]:.2f} MWh\n(越限 {mlp_sched_v:.2f}%)",
        f"{means_pl[1]:.2f} MWh\n(越限 {phy_sched_v:.2f}%)",
        f"{means_pl[2]:.2f} MWh\n(越限 {mlp_unseen_v:.2f}%)",
        f"{means_pl[3]:.2f} MWh\n(越限 {phy_unseen_v:.2f}%)",
    ]
    for xi, tag in zip(x_groups, viol_tags):
        y_top = 11.45 if xi in (0, 3) else 6.65
        ax.text(xi, y_top, tag, ha="center", va="bottom", fontsize=8.8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.92))

    ax.annotate("5/5 配对种子全改善\n(-34.8% 网损)", xy=(0.5, 9.85), xytext=(0.5, 9.85),
                ha="center", va="center", fontsize=8.8, color="#0F766E", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4", alpha=0.95))
    ax.annotate("5/5 配对种子全改善\n(-35.4% 网损)", xy=(3.5, 9.85), xytext=(3.5, 9.85),
                ha="center", va="center", fontsize=8.8, color="#0F766E", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4", alpha=0.95))

    ax.set_xticks(x_groups)
    ax.set_xticklabels(["Lex-MLP-3C\n(常规重构)", "Lex-PhyGT-3C\n(常规重构)", "Lex-MLP-3C\n(留出未见拓扑)", "Lex-PhyGT-3C\n(留出未见拓扑)"])
    ax.set_ylabel("日均有功网损 (MWh/d)")
    ax.set_ylim(3.5, 13.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(a) IEEE 118 主对照逐种子配对轨迹 (零控制参考电压 vm_zero)")

    # Panel (b)
    ax = axes[0, 1]
    cats = ["常规重构\n(vm_zero 协议)", "留出拓扑\n(vm_zero 协议)", "常规重构\n(实测 vm_prev)", "留出拓扑\n(实测 vm_prev)"]
    x = np.arange(len(cats))
    w = 0.25

    def _collect(metric):
        s_m = [
            v5_118["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["mean"],
            v5_118["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["mean"],
            tp["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["mean"],
            tp["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["mean"],
        ]
        s_e = [
            v5_118["lex_mlp_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["std"],
            v5_118["lex_mlp_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["std"],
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
            v5_118["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["mean"],
            v5_118["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["mean"],
            tp["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["mean"],
            tp["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["mean"],
        ]
        p_e = [
            v5_118["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["std"],
            v5_118["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["std"],
            tp["lex_phygt_3c"]["aggregate"]["best_val"]["scheduled_smartgrid"][metric]["std"],
            tp["lex_phygt_3c"]["aggregate"]["best_val"]["unseen_contingency_topo"][metric]["std"],
        ]
        return (s_m, s_e), (d_m, d_e), (p_m, p_e)

    (v_s, e_s), (v_d, e_d), (v_p, e_p) = _collect("viol_step_pct")
    b1 = ax.bar(x - w, v_s, yerr=e_s, width=w, color=C_SCALAR, label="Lex-MLP-3C (标量监督, 1.27M)", capsize=3, edgecolor="#1E293B", lw=0.8)
    b2 = ax.bar(x, v_d, yerr=e_d, width=w, color=C_DUALSUP, label="Lex-DualSup-MLP-3C (等物理监督无图, 1.33M)", capsize=3, edgecolor="#1E293B", lw=0.8)
    b3 = ax.bar(x + w, v_p, yerr=e_p, width=w, color=C_PHYGT, label="Lex-PhyGT-3C (等物理监督+图编码, 0.42M)", capsize=3, edgecolor="#1E293B", lw=0.8)
    for bg, vg, eg in [(b1, v_s, e_s), (b2, v_d, e_d), (b3, v_p, e_p)]:
        for rect, val, err in zip(bg, vg, eg):
            ax.text(rect.get_x() + rect.get_width() / 2.0, val + err + 0.22, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.axvline(1.5, color="#94A3B8", linestyle=":", lw=1.4)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("断面电压越限率 (%)")
    ax.set_ylim(0, 13.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.92)
    ax.set_title("(b) IEEE 118 等监督消融与部署局部观测核验 (越限率对比)")

    # Panel (c)
    ax = axes[1, 0]
    surr_cats = ["vm_zero\n常规重构", "vm_zero\n留出未见拓扑", "实测 vm_prev\n常规重构", "实测 vm_prev\n留出未见拓扑"]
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
    ax.set_ylim(0, 25.5)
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
    ax.set_xticklabels(["常规重构\n(vm_zero)", "留出拓扑\n(vm_zero)", "常规重构\n(实测 vm_prev)", "留出拓扑\n(实测 vm_prev)"])
    ax.set_ylabel("日均有功网损 (MWh/d)")
    ax.set_ylim(4.0, 11.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax.set_title("(d) IEEE 118 等监督消融与部署局部观测核验 (有功网损对比)")

    fig.suptitle("IEEE 118 光-储-充配电网：主对照配对轨迹、等物理监督消融、留出潮流代理精度与现场局部观测核验", fontsize=13, fontweight="bold", y=0.985)
    fig.text(0.5, 0.012, "注：每组算法均以 5 个独立配对训练种子 (0..4) 为统计重复单位，共享两个连续 4 日测试窗口 (Day 290–293, Day 325–328, 共 768 个 15 分钟断面)。误差棒为五种子标准差。", ha="center", fontsize=9.2, color="#334155")
    plt.tight_layout(rect=[0.0, 0.032, 1.0, 0.958])
    out_p = FIG_DIR / "ieee118_ablation_and_field_obs.png"
    plt.savefig(out_p, dpi=220)
    plt.close(fig)
    return out_p


if __name__ == "__main__":
    p1 = plot_ieee118_4panel()
    print(f"Regenerated -> {p1}")
