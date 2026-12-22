"""
Extended Experimental Suite (`run_v7_extended_suite.py`)
=============================================================
Addresses all 3 empirical/data upgrades identified in the experimental assessment
WITHOUT touching or overwriting `runs_v7_clean/` or `runs_ieee118_v7_targeted/`:

  1. [Part A] Forensic Nighttime & Negative Generation Audit + Zero-Clip Verification:
       - Audits `gen96.npy` (`Env.py` `IBVR` composite Wind+PV template & slot-6 `-0.001895` noise)
         and `gene_pu.npy` / `load_pu.npy` (366-day empirical hourly PV & load profiles).
       - Verifies frozen `v7` `Lex-PhyGT-3C` under strict non-negative clamping (`min >= 0.0000 MW`).

  2. [Part B] Single-Factor Causal Isolation Ablations on IEEE 118 (25 paired runs, seeds 0..4):
       - Suite B1 (`vm_zero`, 15 runs): Decomposes `NaiveSum-PhyGT-3C` vs `Lex-PhyGT-3C` one factor at a time:
           * `noproj_only_phygt_3c` : `proj=False, causal_mask=True,  w_v=2.5, w_e=1.15` (isolates Projection)
           * `nomask_only_phygt_3c` : `proj=True,  causal_mask=False, w_v=2.5, w_e=1.15` (isolates Q_e Input Mask)
           * `unitw_only_phygt_3c`  : `proj=True,  causal_mask=True,  w_v=1.0, w_e=1.0`  (isolates Weighting w_v, w_e)
       - Suite B2 (`vm_zero` & `vm_prev`, 10 runs): Decomposes `Lex-DualSup-MLP-3C` vs `Lex-PhyGT-3C` one factor at a time:
           * `lex_physprior_mlp_3c` : Flat `SimBa-MLP` encoder (~1.32M params, matching `DualSup-MLP`) equipped with
             the EXACT SAME scattered 10-dim node features, linear DistFlow prior `V_lin`, residual voltage head +
             safety barrier, branch `ΔV_hat` & `r_scale` loss readout, and `300.0` Huber dual supervision —
             isolating SOLELY the 2-layer `ElectricFlowGraphLayerV3` graph message-passing & impedance attention!

  3. [Part C] Pure Solar-Only Empirical 366-Day Clean-PV Paired Retraining on IEEE 118 (`vm_prev`, 15 runs):
       - Uses authentic 366-day empirical `load_pu.npy` + `gene_pu.npy` resampled to 15-min (`35,136` steps),
         strictly enforcing `PV == 0.0000 MW` during astronomical night `[19:00, 06:00)` AND `PV >= 0.0000 MW` everywhere.
       - Trains `lex_mlp_3c`, `lex_dualsup_mlp_3c`, and `lex_phygt_3c` (5 paired seeds 0..4, identical `v7` hyperparams)
         on disjoint empirical days (`Day 0..239` train, `Day 250..253` val, `16` seasonal test days + new `Topo 4`).

  4. [Part D] Untouched Fresh Holdout Evaluation of ALL 100 Already-Frozen `v7` Checkpoints (Zero Retraining!):
       - Evaluates frozen `v7` checkpoints (`best_val` AND `final_ep=24`) on never-used calendar blocks
         (`Day 336..339, 346..349, 356..359`, 12 days = 1,152 steps), fresh RNG seed (`20261221`), wider `±25%`
         node-slot perturbations, non-negative clamped generation (`min >= 0`), shifted switching schedule, AND
         a brand-new strict-tree unseen radial contingency topology `Topo 4` on IEEE 33, 69, and 118.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Dict, List, Optional, Tuple

if os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "0"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from lex_phygt_core import (
    CausalTemporalEnergyCriticV3,
    DecentralizedZonalPVBESSActorGroup,
    FlatSimBaDualCriticsV3,
    GridGraphSpecV3,
    PhysicalZeroPolicy,
    RuleDroopTOUPolicy,
    SimBaBlock,
    differentiable_physical_actuation,
    extract_grid_graph_spec_v3,
    lexicographic_3tier_projection,
    unpack_state_physical_slices,
)
from run_lex_phygt_benchmark import ReplayBufferV5, set_all_seeds
from run_ieee118_targeted_ablations import (
    ConfigurableObsSmartGridEnv,
    FlatDualSupSimBaCritics,
    PhyGTDualCriticsConfigurable,
    TEST_BLOCKS as DEV_TEST_BLOCKS,
    VAL_BLOCKS as DEV_VAL_BLOCKS,
)

FOLLOWUP_ROOT = THIS_DIR / "runs_v7_followup"

# Brand-new strict-tree (`nx.is_tree`) radial contingency topology `Topo 4` per feeder:
# Closes the previously UNUSED 4th tie switch and opens a never-opened sectionalizing branch!
NEW_TOPO4_SPEC: Dict[int, Tuple[int, int]] = {
    33: (35, 31),    # close tie (17-32), open line (31-32)
    69: (71, 57),    # close tie (49-58), open line (57-58)
    118: (120, 111), # close tie (107-112), open line (111-112)
}

# Untouched fresh holdout blocks for frozen v7 checkpoints (disjoint from Train 0..232, Val 245..248, Day 300, Test 290..293 & 325..328)
FRESH_HOLDOUT_BLOCKS: List[Tuple[int, int]] = [(336, 4), (346, 4), (356, 4)]  # 12 days = 1,152 steps

# Disjoint splits for 366-day Empirical Solar-Only Clean-PV retraining & confirmation
EMP_TRAIN_DAYS: List[int] = list(range(0, 240))
EMP_VAL_BLOCKS: List[Tuple[int, int]] = [(250, 4)]
EMP_TEST_BLOCKS: List[Tuple[int, int]] = [(270, 4), (300, 4), (330, 4), (355, 4)]  # 16 days = 1,536 steps


# ---------------------------------------------------------------------------
# 1. Profile Builders & Strict Topology Append Helper
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def periodic_linear_resample(hourly: np.ndarray, samples_per_hour: int = 4) -> np.ndarray:
    hourly = np.asarray(hourly, dtype=float).reshape(-1)
    src_t = np.arange(hourly.size + 1, dtype=float)
    per_v = np.concatenate([hourly, hourly[:1]])
    tgt_t = np.arange(hourly.size * samples_per_hour, dtype=float) / samples_per_hour
    return np.interp(tgt_t, src_t, per_v)


def append_verified_topo4(env: ConfigurableObsSmartGridEnv) -> Tuple[int, GridGraphSpecV3, Dict]:
    """
    Append `Topo 4` to `env.reconfig_topologies` WITHOUT altering `env.switchable_line_idxs` or `env.n_sw`
    (keeping `obs_dim` 100% compatible with frozen `v7` checkpoints!), and verify strict tree `|E| == N - 1`.
    """
    feeder = int(env.env_name)
    t_idx, o_idx = NEW_TOPO4_SPEC[feeder]
    cand = env.nominal_in_service.copy()
    cand[t_idx] = True
    cand[o_idx] = False

    mg = nx.Graph()
    mg.add_nodes_from(range(env.n_bus))
    for lid in np.where(cand)[0]:
        mg.add_edge(int(env.model.line.at[lid, "from_bus"]), int(env.model.line.at[lid, "to_bus"]))
    assert nx.is_tree(mg) and mg.number_of_edges() == env.n_bus - 1, f"Topo 4 on IEEE {feeder} is not a strict tree!"

    # Ensure not already appended
    if len(env.reconfig_topologies) == 4:
        env.reconfig_topologies.append(cand)
    else:
        env.reconfig_topologies[4] = cand
    tid4 = 4
    cur_bk = env.cur_topo_id
    env.set_topology(tid4)
    spec4 = extract_grid_graph_spec_v3(env.model, env.act_q_buses, env.bess_buses, topo_id=tid4, device=torch.device("cpu"))
    env.set_topology(cur_bk)
    meta = {
        "topo_id": tid4,
        "closed_tie_line_idx": int(t_idx),
        "closed_tie_buses": [int(env.model.line.at[t_idx, "from_bus"]), int(env.model.line.at[t_idx, "to_bus"])],
        "opened_sec_line_idx": int(o_idx),
        "opened_sec_buses": [int(env.model.line.at[o_idx, "from_bus"]), int(env.model.line.at[o_idx, "to_bus"])],
        "active_branches": int(cand.sum()),
        "is_strict_tree": True,
    }
    return tid4, spec4, meta


def apply_fresh_untouched_perturbation_profiles(env: ConfigurableObsSmartGridEnv, rng_seed: int = 20261221) -> Dict:
    """
    Construct fresh holdout profiles never seen during v5/v6/v7 development:
      - Base 96-slot template with ALL negative values clamped to 0.0000 (`min >= 0.0`).
      - Brand-new RNG seed (`20261221 + feeder`) and wider `Uniform[0.75, 1.25]` (`±25%`) independent per-node-slot noise.
    """
    l_base = np.load(str(ROOT_DIR / "load96.npy")).reshape(-1)
    g_base = np.maximum(0.0, np.load(str(ROOT_DIR / "gen96.npy")).reshape(-1))
    rng = np.random.default_rng(int(rng_seed) + int(env.env_name))
    n_loads = len(env.base_env.init_load_p_mw)
    n_pv = env.n_iber

    load_mat = l_base[:, None] * rng.uniform(0.75, 1.25, size=(l_base.size, n_loads))
    gen_mat = g_base[:, None] * rng.uniform(0.75, 1.25, size=(g_base.size, n_pv))
    assert (gen_mat < 0.0).sum() == 0, "Negative generation detected in sanitized fresh holdout!"

    env.base_env.load_pu = load_mat.astype(np.float64)
    env.base_env.gene_pu = gen_mat.astype(np.float64)
    env._exo_zero_cache.clear()
    return {
        "rng_seed": int(rng_seed) + int(env.env_name),
        "noise_range": [0.75, 1.25],
        "gen_min": float(gen_mat.min()),
        "gen_max": float(gen_mat.max()),
        "neg_count": int((gen_mat < 0.0).sum()),
    }


def apply_empirical_366d_clean_pv_profiles(env: ConfigurableObsSmartGridEnv, rng_seed: int = 20261221) -> Dict:
    """
    Construct 366-day genuine empirical 15-min Solar-Only Clean-PV & Load profiles from `load_pu.npy` + `gene_pu.npy`:
      - Strict astronomical nighttime zeroing: `PV == 0.0000 MW` for `hour < 6.0` or `hour >= 19.0`.
      - Strict non-negativity everywhere: `PV >= 0.0000 MW` (`neg_count == 0`).
      - Transformer-matched scaling (`0.42 / p95(load_pu)`, `1.12 / max(gene_pu)`) so IEEE 118 peak import (~16.5 MW)
        matches nominal feeder rating while `Physical-Zero` exhibits both midday overvoltage (>1.06 p.u.) and
        evening EVCS undervoltage (<0.86 p.u.).
    """
    lp_raw = periodic_linear_resample(np.load(str(ROOT_DIR / "load_pu.npy")))
    gp_raw = np.maximum(0.0, periodic_linear_resample(np.load(str(ROOT_DIR / "gene_pu.npy"))))
    slots = np.arange(gp_raw.size) % 96
    hrs = slots * 0.25
    night_mask = (hrs < 6.0) | (hrs >= 19.0)
    gp_raw[night_mask] = 0.0

    lp_cal = lp_raw * (0.42 / float(np.percentile(lp_raw, 95)))
    gp_cal = gp_raw * (1.12 / float(gp_raw.max()))

    rng = np.random.default_rng(int(rng_seed) + 1000 + int(env.env_name))
    n_loads = len(env.base_env.init_load_p_mw)
    n_pv = env.n_iber
    load_mat = lp_cal[:, None] * rng.uniform(0.88, 1.12, size=(lp_cal.size, n_loads))
    gen_mat = gp_cal[:, None] * rng.uniform(0.88, 1.12, size=(gp_cal.size, n_pv))
    assert (gen_mat < 0.0).sum() == 0, "Negative PV found!"
    assert float(gen_mat[night_mask].max()) == 0.0, "Non-zero nighttime PV found!"

    env.base_env.load_pu = load_mat.astype(np.float64)
    env.base_env.gene_pu = gen_mat.astype(np.float64)
    env._exo_zero_cache.clear()
    return {
        "days": int(lp_cal.size // 96),
        "steps": int(lp_cal.size),
        "night_hours_zeroed": "[19:00, 24:00) and [00:00, 06:00)",
        "pv_min": float(gen_mat.min()),
        "pv_max": float(gen_mat.max()),
        "pv_night_max": float(gen_mat[night_mask].max()),
        "pv_neg_count": int((gen_mat < 0.0).sum()),
    }


# ---------------------------------------------------------------------------
# 2. Single-Factor Non-Graph Physics-Prior Critic (`FlatPhysPriorDualSupCritics`)
# ---------------------------------------------------------------------------

class FlatPhysPriorDualSupCritics(nn.Module):
    """
    Exact Single-Factor Isolation of Graph Message-Passing & Impedance Attention:
      - Computes the EXACT SAME differentiable physical actuation `(q_exec, p_bess_exec)`.
      - Computes the EXACT SAME 10-dim per-bus scattered features `node_x` (including linear DistFlow voltage prior `v_lin_est`).
      - Replaces ONLY `PhyGT`'s 2-layer `ElectricFlowGraphLayerV3` (edge message passing + Thevenin impedance attention)
        with a parameter-matched dense `SimBa-MLP` cross-bus encoder (`~1.32M` params vs `DualSup-MLP`'s `1.33M` vs `PhyGT`'s `0.42M`).
      - Applies the EXACT SAME residual voltage head `v_lin_est + 0.05 * v_res_head(h)` + safety barrier `qv`.
      - Applies the EXACT SAME branch voltage-drop (`100|ΔV|, 1000*ΔV^2`) & resistance-scaled (`r_scale`) loss readout `qp`.
    """

    def __init__(self, env: ConfigurableObsSmartGridEnv, mlp_hidden: int = 224, node_dim: int = 24):
        super().__init__()
        self.n_bus = env.n_bus
        self.n_iber = env.n_iber
        self.n_svc = env.n_svc
        self.n_bess = env.n_bess
        self.n_q_act = env.n_q_act
        self.n_sw = env.n_sw
        self.bess_p_max = env.bess_p_max_mw
        self.bess_q_max = env.bess_q_max_mvar
        self.loss_scale = float(env.cfg["loss_scale"])
        self.obs_mode = env.obs_mode
        self.v_slack_pu = float(getattr(env, "v_slack_pu", 1.0))
        self.node_dim = int(node_dim)

        in_dim = 10 * self.n_bus + self.n_sw
        out_dim = self.n_bus * self.node_dim
        self.dense_encoder = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            SimBaBlock(mlp_hidden),
            SimBaBlock(mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, out_dim),
        )

        self.v_res_head = nn.Sequential(
            nn.LayerNorm(self.node_dim),
            nn.Linear(self.node_dim, self.node_dim),
            nn.SiLU(),
            nn.Linear(self.node_dim, 1),
        )
        nn.init.zeros_(self.v_res_head[-1].weight)
        nn.init.zeros_(self.v_res_head[-1].bias)

        self.edge_loss_head = nn.Sequential(
            nn.Linear(2 * self.node_dim + 6, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self, obs: torch.Tensor, act: torch.Tensor, spec: GridGraphSpecV3
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = obs.size(0)
        N = self.n_bus
        vm_obs, p_exo, q_exo, _, _, _, _, sw_bits, _ = unpack_state_physical_slices(
            obs, N, self.n_q_act, self.n_bess, self.n_sw
        )
        q_exec, p_bess_exec = differentiable_physical_actuation(
            obs, act, N, self.n_iber, self.n_svc, self.n_bess, self.n_sw, self.bess_p_max, self.bess_q_max
        )

        dq_bus = obs.new_zeros((B, N))
        dp_bus = obs.new_zeros((B, N))
        has_act = obs.new_zeros((B, N))

        idx_q = spec.act_q_buses.unsqueeze(0).expand(B, -1)
        idx_b = spec.bess_buses.unsqueeze(0).expand(B, -1)
        dq_bus.scatter_add_(1, idx_q, q_exec)
        dp_bus.scatter_add_(1, idx_b, p_bess_exec)
        has_act.scatter_add_(1, idx_q, torch.ones_like(q_exec))

        p_post = p_exo - dp_bus
        q_post = q_exo - dq_bus

        if self.obs_mode == "vm_zero":
            dv_lin = torch.matmul(dp_bus, spec.z_r_raw_pu) + torch.matmul(dq_bus, spec.z_x_raw_pu)
            v_lin_est = vm_obs + dv_lin
        else:
            v_lin_est = self.v_slack_pu - (
                torch.matmul(p_post, spec.z_r_raw_pu) + torch.matmul(q_post, spec.z_x_raw_pu)
            )

        slack_d = spec.slack_dist.T.expand(B, N)
        node_x = torch.stack(
            [
                (vm_obs - 1.0) * 10.0,
                p_exo,
                q_exo,
                p_post,
                q_post,
                dp_bus,
                dq_bus,
                (v_lin_est - 1.0) * 10.0,
                has_act,
                slack_d,
            ],
            dim=-1,
        )

        flat_in = torch.cat([node_x.reshape(B, N * 10), sw_bits], dim=-1)
        h = self.dense_encoder(flat_in).reshape(B, N, self.node_dim)

        v_hat_pu = v_lin_est + 0.05 * self.v_res_head(h).squeeze(-1)
        over_m = F.softplus((v_hat_pu - 1.0465) * 500.0) / 500.0
        under_m = F.softplus((0.9535 - v_hat_pu) * 500.0) / 500.0
        qv = -50.0 * (over_m + under_m).sum(dim=1, keepdim=True)

        src_u = spec.edge_index[0][0::2]
        dst_u = spec.edge_index[1][0::2]
        e_attr_u = spec.edge_attr[0::2].unsqueeze(0).expand(B, -1, -1)
        r_scale = spec.r_branch_pu.unsqueeze(0).expand(B, -1, -1)

        h_u, h_v = h[:, src_u, :], h[:, dst_u, :]
        dv_edge = (v_hat_pu[:, src_u] - v_hat_pu[:, dst_u]).unsqueeze(-1) * 100.0
        dv_sq_edge = dv_edge.pow(2) * 0.1
        edge_in = torch.cat([0.5 * (h_u + h_v), (h_u - h_v).abs(), dv_edge.abs(), dv_sq_edge, e_attr_u], dim=-1)
        branch_pl_hat = F.softplus(self.edge_loss_head(edge_in) - 2.5) * 0.05 * r_scale
        qp = -self.loss_scale * branch_pl_hat.sum(dim=1)
        return qv, qp, v_hat_pu, branch_pl_hat.squeeze(-1)


# ---------------------------------------------------------------------------
# 3. Evaluation Helpers (with PF Convergence Tracking, Max V, & Common Bank)
# ---------------------------------------------------------------------------

def evaluate_trajectory_blocks(
    policy: nn.Module,
    env: ConfigurableObsSmartGridEnv,
    blocks: List[Tuple[int, int]],
    device: torch.device,
    specs: List[GridGraphSpecV3],
    ac_surrogate: Optional[nn.Module] = None,
    topo_mode: str = "scheduled",
    fixed_topo_id: int = 0,
    shifted_schedule: bool = False,
) -> Dict[str, Optional[float]]:
    policy.eval()
    if ac_surrogate is not None:
        ac_surrogate.eval()

    orig_sched_fn = env._target_scheduled_topo
    if shifted_schedule:
        def _shifted_topo(slot: int) -> int:
            hour = slot * 0.25
            return 1 if (9.5 <= hour < 14.5) else (2 if (16.5 <= hour < 21.5) else 0)
        env._target_scheduled_topo = _shifted_topo  # type: ignore[method-assign]

    z_fail_before = int(env.zero_pf_fail_count)
    p_fail_before = int(env.post_pf_fail_count)

    tot_ploss_mwh = 0.0
    tot_viol_pu = 0.0
    tot_bus_viol_pct = 0.0
    tot_step_viol = 0.0
    tot_raw_tou_usd = 0.0
    tot_inv_adj_tou_usd = 0.0
    tot_obj = 0.0
    max_peak_mw = -1e9
    min_vm_pu = 10.0
    max_vm_pu = 0.0
    tot_steps = 0
    tot_days = 0
    term_socs: List[float] = []

    v_sq_errs: List[float] = []
    pl_tot_abs_errs_kw: List[float] = []
    pl_edge_abs_errs_kw: List[float] = []

    try:
        with torch.no_grad():
            for start_day, n_days in blocks:
                obs = env.reset(day_idx=start_day, topo_mode=topo_mode, fixed_topo_id=fixed_topo_id)
                for _ in range(n_days * 96):
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    act_t = policy(obs_t)
                    act = act_t.squeeze(0).cpu().numpy()

                    exec_tid = env.cur_topo_id if topo_mode == "fixed" else env._target_scheduled_topo(env.step_n % 96)
                    next_obs, rew_vec, _, info, vm_post, branch_pl = env.step(act)

                    if ac_surrogate is not None:
                        spec_t = specs[exec_tid]
                        _, _, v_hat, edge_pl_hat = ac_surrogate(obs_t, act_t, spec_t)
                        v_hat_np = v_hat.squeeze(0).cpu().numpy()
                        e_hat_np = edge_pl_hat.squeeze(0).cpu().numpy()
                        true_e_np = branch_pl[spec_t.active_line_indices.cpu().numpy()]

                        v_sq_errs.append(float(np.mean((v_hat_np - vm_post) ** 2)))
                        pl_tot_abs_errs_kw.append(float(abs(np.sum(e_hat_np) - np.sum(true_e_np)) * 1000.0))
                        pl_edge_abs_errs_kw.append(float(np.mean(np.abs(e_hat_np - true_e_np)) * 1000.0))

                    obs = next_obs
                    tot_ploss_mwh += info["p_loss_mw"] * env.dt_hours
                    tot_viol_pu += info["viol_total_pu"]
                    tot_bus_viol_pct += info["bus_viol_pct"]
                    tot_step_viol += info["step_viol"]
                    tot_raw_tou_usd += info["raw_tou_dollars"]
                    tot_inv_adj_tou_usd += info["tou_cost_dollars"]
                    tot_obj += float(rew_vec.sum())
                    max_peak_mw = max(max_peak_mw, info["grid_import_mw"])
                    min_vm_pu = min(min_vm_pu, float(vm_post.min()))
                    max_vm_pu = max(max_vm_pu, float(vm_post.max()))
                    tot_steps += 1
                tot_days += n_days
                term_socs.append(float(np.mean(env.soc)))
    finally:
        if shifted_schedule:
            env._target_scheduled_topo = orig_sched_fn  # type: ignore[method-assign]

    return {
        "daily_ploss_mwh": tot_ploss_mwh / tot_days,
        "daily_inv_adj_tou_usd": tot_inv_adj_tou_usd / tot_days,
        "daily_tou_bill_usd": tot_inv_adj_tou_usd / tot_days,
        "daily_raw_tou_usd": tot_raw_tou_usd / tot_days,
        "terminal_soc_mean": float(np.mean(term_socs)),
        "peak_import_mw": max_peak_mw,
        "min_vm_pu": min_vm_pu,
        "max_vm_pu": max_vm_pu,
        "viol_step_pct": 100.0 * tot_step_viol / tot_steps,
        "bus_viol_pct": tot_bus_viol_pct / tot_steps,
        "mean_viol_pu": tot_viol_pu / tot_steps,
        "daily_total_obj": tot_obj / tot_days,
        "zero_pf_fail_count": int(env.zero_pf_fail_count) - z_fail_before,
        "post_pf_fail_count": int(env.post_pf_fail_count) - p_fail_before,
        "heldout_v_rmse_milli_pu": float(math.sqrt(float(np.mean(v_sq_errs))) * 1e3) if v_sq_errs else None,
        "heldout_pl_total_mae_kw": float(np.mean(pl_tot_abs_errs_kw)) if pl_tot_abs_errs_kw else None,
        "heldout_pl_edge_mae_kw": float(np.mean(pl_edge_abs_errs_kw)) if pl_edge_abs_errs_kw else None,
    }


def evaluate_common_bank_blocks(
    ac_surrogate: nn.Module,
    env: ConfigurableObsSmartGridEnv,
    specs: List[GridGraphSpecV3],
    device: torch.device,
    blocks: List[Tuple[int, int]],
    topo_mode: str = "scheduled",
    fixed_topo_id: int = 0,
    bank_seed: int = 202607,
) -> Dict[str, float]:
    """
    Common state-action AC power-flow bank (every 4th 15-min slot across `blocks` x 2 random actions).
    Identical seed `202607` reproduces `run_ieee118_targeted_ablations.evaluate_common_surrogate_bank`!
    """
    ac_surrogate.eval()
    rng = np.random.default_rng(bank_seed)
    v_sq_errs: List[float] = []
    pl_tot_abs_kw: List[float] = []
    pl_edge_abs_kw: List[float] = []

    with torch.no_grad():
        for start_day, n_days in blocks:
            obs = env.reset(day_idx=start_day, topo_mode=topo_mode, fixed_topo_id=fixed_topo_id)
            for step_i in range(n_days * 96):
                if step_i % 4 == 0:
                    saved_step = env.step_n
                    saved_soc = env.soc.copy()
                    saved_tid = env.cur_topo_id
                    saved_vprev = env.last_vm_post.copy() if hasattr(env, "last_vm_post") else None

                    for _ in range(2):
                        rand_act = rng.uniform(-0.85, 0.85, size=env.action_dim).astype(np.float32)
                        exec_tid = env.cur_topo_id if topo_mode == "fixed" else env._target_scheduled_topo(env.step_n % 96)
                        _, _, _, _, vm_true, bpl_true = env.step(rand_act)

                        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                        act_t = torch.as_tensor(rand_act, dtype=torch.float32, device=device).unsqueeze(0)
                        spec_t = specs[exec_tid]
                        _, _, v_hat, e_hat = ac_surrogate(obs_t, act_t, spec_t)
                        v_hat_np = v_hat.squeeze(0).cpu().numpy()
                        e_hat_np = e_hat.squeeze(0).cpu().numpy()
                        e_true_np = bpl_true[spec_t.active_line_indices.cpu().numpy()]

                        v_sq_errs.append(float(np.mean((v_hat_np - vm_true) ** 2)))
                        pl_tot_abs_kw.append(float(abs(np.sum(e_hat_np) - np.sum(e_true_np)) * 1000.0))
                        pl_edge_abs_kw.append(float(np.mean(np.abs(e_hat_np - e_true_np)) * 1000.0))

                        env.step_n = saved_step
                        env.soc = saved_soc.copy()
                        env.set_topology(saved_tid)
                        if saved_vprev is not None:
                            env.last_vm_post = saved_vprev.copy()

                zero_a = np.zeros(env.action_dim, dtype=np.float32)
                obs, _, _, _, _, _ = env.step(zero_a)

    return {
        "bank_v_rmse_milli_pu": float(math.sqrt(float(np.mean(v_sq_errs))) * 1e3),
        "bank_pl_total_mae_kw": float(np.mean(pl_tot_abs_kw)),
        "bank_pl_edge_mae_kw": float(np.mean(pl_edge_abs_kw)),
    }


# ---------------------------------------------------------------------------
# 4. Generalized Single-Factor & Clean-PV Worker (`train_followup_worker`)
# ---------------------------------------------------------------------------

VARIANT_CONFIGS: Dict[str, Dict] = {
    # Suite B1: Post-Critic Safety Coupling Single-Factor Isolation (vm_zero)
    "noproj_only_phygt_3c": {"ac_type": "phygt", "use_proj": False, "causal_mask": True,  "w_v": 2.5, "w_e": 1.15},
    "nomask_only_phygt_3c": {"ac_type": "phygt", "use_proj": True,  "causal_mask": False, "w_v": 2.5, "w_e": 1.15},
    "unitw_only_phygt_3c":  {"ac_type": "phygt", "use_proj": True,  "causal_mask": True,  "w_v": 1.0, "w_e": 1.00},
    # Suite B2: Graph Message-Passing & Impedance Attention Single-Factor Isolation (vm_zero & vm_prev)
    "lex_physprior_mlp_3c": {"ac_type": "physprior_mlp", "use_proj": True, "causal_mask": True, "w_v": 2.5, "w_e": 1.15},
    # Standard v7 methods for Suite C (366-day Empirical Solar-Only Clean-PV retraining)
    "lex_mlp_3c":           {"ac_type": "scalar_mlp",    "use_proj": True, "causal_mask": True, "w_v": 2.5, "w_e": 1.15},
    "lex_dualsup_mlp_3c":   {"ac_type": "dualsup_mlp",   "use_proj": True, "causal_mask": True, "w_v": 2.5, "w_e": 1.15},
    "lex_phygt_3c":         {"ac_type": "phygt",         "use_proj": True, "causal_mask": True, "w_v": 2.5, "w_e": 1.15},
}


def train_followup_worker(job: Tuple[str, str, str, int, int, int]) -> Dict:
    suite_name, obs_mode, alg, seed, gpu_id, episodes = job
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    run_dir = FOLLOWUP_ROOT / suite_name / "checkpoints" / f"{alg}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "train_summary.json"
    if summary_path.exists():
        try:
            cached = json.loads(summary_path.read_text(encoding="utf-8"))
            if cached.get("episodes") == episodes and "unseen_topo4" in cached.get("test_eval", {}).get("best_val", {}):
                print(f"[SKIP] {suite_name} | {alg} s={seed} already verified.", flush=True)
                return cached
        except Exception:
            pass

    t0 = time.perf_counter()
    set_all_seeds(seed)
    is_emp_cleanpv = (suite_name == "empirical_366d_cleanpv_vm_prev")
    env = ConfigurableObsSmartGridEnv(env_name=118, enable_reconfig=True, seed=seed, obs_mode=obs_mode)
    val_env = ConfigurableObsSmartGridEnv(env_name=118, enable_reconfig=True, seed=seed + 1000, obs_mode=obs_mode)

    if is_emp_cleanpv:
        apply_empirical_366d_clean_pv_profiles(env, rng_seed=20261221)
        apply_empirical_366d_clean_pv_profiles(val_env, rng_seed=20261221)
        val_blocks = EMP_VAL_BLOCKS
        test_blocks = EMP_TEST_BLOCKS
    else:
        val_blocks = DEV_VAL_BLOCKS
        test_blocks = DEV_TEST_BLOCKS

    # Build specs for Topo 0, 1, 2, 3 (training ONLY uses Topo 0, 1, 2!) + append Topo 4 to val_env for holdout testing
    specs_train = env.build_all_graph_specs(device)
    n_train_topos = min(3, len(specs_train))
    append_verified_topo4(val_env)
    specs_eval = val_env.build_all_graph_specs(device)

    vcfg = VARIANT_CONFIGS[alg]
    ac_type = vcfg["ac_type"]
    use_proj = bool(vcfg["use_proj"])
    causal_mask = bool(vcfg["causal_mask"])
    w_v = float(vcfg["w_v"])
    w_e = float(vcfg["w_e"])
    use_dual_sup = ac_type in {"phygt", "dualsup_mlp", "physprior_mlp"}

    set_all_seeds(seed)
    actor = DecentralizedZonalPVBESSActorGroup(env, hidden_dim=192).to(device)
    actor_targ = copy.deepcopy(actor).requires_grad_(False)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=2.5e-4)

    if ac_type == "phygt":
        ac_critic: nn.Module = PhyGTDualCriticsConfigurable(env, hidden_dim=128, num_layers=2, num_heads=4).to(device)
    elif ac_type == "physprior_mlp":
        ac_critic = FlatPhysPriorDualSupCritics(env, mlp_hidden=224, node_dim=24).to(device)
    elif ac_type == "dualsup_mlp":
        ac_critic = FlatDualSupSimBaCritics(env, hidden_dim=256).to(device)
    else:
        ac_critic = FlatSimBaDualCriticsV3(env, hidden_dim=256, twin=False).to(device)

    qe = CausalTemporalEnergyCriticV3(env, hidden_dim=192, causal_mask=causal_mask).to(device)
    qe_targ = copy.deepcopy(qe).requires_grad_(False)
    critic_params = list(ac_critic.parameters()) + list(qe.parameters())
    critic_opt = torch.optim.Adam(critic_params, lr=4.5e-4)

    n_actor_params = sum(p.numel() for p in actor.parameters())
    n_ac_critic_params = sum(p.numel() for p in ac_critic.parameters())
    n_critic_params = sum(p.numel() for p in critic_params)

    warmup_steps = 288
    tot_grad_steps = max(1, episodes * 192 - warmup_steps)
    actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=tot_grad_steps, eta_min=5e-5)
    critic_sched = torch.optim.lr_scheduler.CosineAnnealingLR(critic_opt, T_max=tot_grad_steps * 2, eta_min=1e-4)

    buf = ReplayBufferV5(env.obs_dim, env.action_dim, env.n_bus, env.n_total_lines, capacity=30000)
    batch_size = 128
    gamma_e = 0.98
    tau = 0.015
    eval_every = max(1, min(6, episodes))

    step_count = 0
    val_history = []
    v_hat_rmses: List[float] = []
    pl_edge_maes: List[float] = []

    set_all_seeds(seed + 5000)
    for ep in range(1, episodes + 1):
        day_idx = ((ep - 1) * 11 + seed * 5) % 235
        init_soc = np.random.uniform(0.25, 0.75, size=env.n_bess).astype(np.float32)
        if ep % 4 == 0:
            known_tid = ((ep // 4 - 1) + seed) % n_train_topos
            obs = env.reset(day_idx=day_idx, topo_mode="fixed", fixed_topo_id=known_tid, init_soc=init_soc)
        else:
            obs = env.reset(day_idx=day_idx, topo_mode="scheduled", init_soc=init_soc)

        noise_std = max(0.04, 0.16 * (1.0 - 0.75 * (ep - 1) / max(episodes - 1, 1)))
        for _ in range(192):
            step_count += 1
            if step_count <= warmup_steps:
                act = np.random.uniform(-0.75, 0.75, size=env.action_dim).astype(np.float32)
            else:
                with torch.no_grad():
                    a0 = actor(torch.as_tensor(obs, dtype=torch.float32, device=device)).cpu().numpy()
                act = np.clip(a0 + np.random.normal(0.0, noise_std, size=env.action_dim), -1.0, 1.0).astype(np.float32)

            next_obs, rew_vec, _, info, vm_post, branch_pl = env.step(act)
            if info.get("converged", True):
                buf.add(obs, act, rew_vec, next_obs, False, vm_post, branch_pl, topo_id=info["topo_id"])
            obs = next_obs

            if buf.size >= batch_size and step_count > warmup_steps:
                for upd_i in range(2):
                    batch = buf.sample(batch_size, device)
                    r_p = batch["rew"][:, 0:1]
                    r_v = batch["rew"][:, 1:2]
                    r_e = batch["rew"][:, 2:3]
                    not_done = 1.0 - batch["done"]

                    with torch.no_grad():
                        na = (actor_targ(batch["next_obs"]) + 0.08 * torch.randn_like(batch["act"]).clamp(-0.2, 0.2)).clamp(-1.0, 1.0)
                        ne1, ne2 = qe_targ(batch["next_obs"], na)
                        tgt_e = r_e + gamma_e * not_done * torch.minimum(ne1, ne2)

                    qe1, qe2 = qe(batch["obs"], batch["act"])
                    loss_qe = F.smooth_l1_loss(qe1, tgt_e) + F.smooth_l1_loss(qe2, tgt_e)

                    if use_dual_sup:
                        loss_ac = torch.tensor(0.0, device=device)
                        v_rmse_acc = 0.0
                        pl_mae_acc = 0.0
                        for tid in range(n_train_topos):
                            m_np = batch["topo_id_np"] == tid
                            if not np.any(m_np):
                                continue
                            mt = torch.as_tensor(m_np, device=device)
                            w = float(m_np.mean())
                            spec_t = specs_train[tid]
                            _, _, v_hat, edge_pl_hat = ac_critic(batch["obs"][mt], batch["act"][mt], spec_t)
                            true_edge_pl = batch["branch_pl"][mt].index_select(1, spec_t.active_line_indices)

                            l_v_aux = 300.0 * F.smooth_l1_loss(v_hat, batch["vm_post"][mt])
                            l_e_aux = 300.0 * F.smooth_l1_loss(edge_pl_hat, true_edge_pl)
                            loss_ac = loss_ac + w * (l_v_aux + l_e_aux)
                            v_rmse_acc += w * float(torch.sqrt(F.mse_loss(v_hat, batch["vm_post"][mt])).item())
                            pl_mae_acc += w * float((edge_pl_hat - true_edge_pl).abs().sum(dim=1).mean().item())
                        v_hat_rmses.append(v_rmse_acc)
                        pl_edge_maes.append(pl_mae_acc)
                    else:
                        qv1, qp1 = ac_critic(batch["obs"], batch["act"])
                        loss_ac = F.smooth_l1_loss(qv1, r_v) + F.smooth_l1_loss(qp1, r_p)

                    c_loss = loss_ac + loss_qe
                    critic_opt.zero_grad()
                    c_loss.backward()
                    nn.utils.clip_grad_norm_(critic_params, 5.0)
                    critic_opt.step()
                    critic_sched.step()

                    if upd_i == 1:
                        a_pol = actor(batch["obs"])
                        a_leaf = a_pol.detach().requires_grad_(True)
                        qe_l, _ = qe(batch["obs"], a_leaf)

                        if use_dual_sup:
                            qv_all = torch.zeros((batch_size, 1), device=device)
                            qp_all = torch.zeros((batch_size, 1), device=device)
                            for tid in range(n_train_topos):
                                m_np = batch["topo_id_np"] == tid
                                if not np.any(m_np):
                                    continue
                                mt = torch.as_tensor(m_np, device=device)
                                qv_t, qp_t, _, _ = ac_critic(batch["obs"][mt], a_leaf[mt], specs_train[tid])
                                qv_all[mt] = qv_t
                                qp_all[mt] = qp_t
                        else:
                            qv_all, qp_all = ac_critic(batch["obs"], a_leaf)

                        g_v = torch.autograd.grad((w_v * qv_all).sum(), a_leaf, retain_graph=True)[0]
                        g_p = torch.autograd.grad(qp_all.sum(), a_leaf, retain_graph=True)[0]
                        g_e = torch.autograd.grad((w_e * qe_l).sum(), a_leaf)[0]
                        if use_proj:
                            g_tot = lexicographic_3tier_projection(g_v, g_p, g_e) / float(batch_size)
                        else:
                            g_tot = (g_v + g_p + g_e) / float(batch_size)

                        actor_opt.zero_grad()
                        a_pol.backward(-g_tot)
                        nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                        actor_opt.step()
                        actor_sched.step()

                        with torch.no_grad():
                            for tp, lp in zip(actor_targ.parameters(), actor.parameters()):
                                tp.data.mul_(1.0 - tau).add_(lp.data, alpha=tau)
                            for tp, lp in zip(qe_targ.parameters(), qe.parameters()):
                                tp.data.mul_(1.0 - tau).add_(lp.data, alpha=tau)

        if ep % eval_every == 0 or ep == episodes:
            vm = evaluate_trajectory_blocks(
                actor, val_env, val_blocks, device, specs_eval, ac_surrogate=None, topo_mode="scheduled"
            )
            vm["episode"] = ep
            vm["train_replay_v_rmse_pu"] = float(np.mean(v_hat_rmses[-200:])) if v_hat_rmses else None
            vm["train_replay_pl_mae_kw"] = float(np.mean(pl_edge_maes[-200:]) * 1000.0) if pl_edge_maes else None
            val_history.append(vm)
            torch.save(
                {
                    "actor_state_dict": actor.state_dict(),
                    "ac_critic_state_dict": ac_critic.state_dict() if use_dual_sup else None,
                    "episode": ep,
                    "val_metrics": vm,
                },
                run_dir / f"ckpt_ep{ep}.pt",
            )
            print(
                f"[{suite_name:24s} | {alg:22s} | s={seed} | ep={ep:2d}] "
                f"Val StepViol={vm['viol_step_pct']:5.2f}% | Ploss={vm['daily_ploss_mwh']:.3f} | "
                f"InvAdj=${vm['daily_inv_adj_tou_usd']:.1f} | Peak={vm['peak_import_mw']:.2f} | Obj={vm['daily_total_obj']:.2f}",
                flush=True,
            )

    cand_val = [v for v in val_history if v["episode"] >= min(12, episodes)]
    zero_viol = [v for v in cand_val if v["viol_step_pct"] == 0.0]
    qualified = [v for v in cand_val if v["viol_step_pct"] <= 1.0]
    if zero_viol:
        best_val = max(zero_viol, key=lambda v: v["daily_total_obj"])
    elif qualified:
        best_val = max(qualified, key=lambda v: v["daily_total_obj"])
    else:
        best_val = min(cand_val, key=lambda v: (round(v["viol_step_pct"], 2), -v["daily_total_obj"]))
    best_ep = int(best_val["episode"])

    bank_blocks = test_blocks[:2]  # 8 days -> 384 state-action pairs, matching Table III
    test_eval: Dict[str, Dict] = {}
    for label, ep_sel in [("best_val", best_ep), ("final_ep", episodes)]:
        if label == "final_ep" and ep_sel == best_ep and "best_val" in test_eval:
            test_eval["final_ep"] = copy.deepcopy(test_eval["best_val"])
            continue
        ck = torch.load(run_dir / f"ckpt_ep{ep_sel}.pt", map_location=device, weights_only=False)
        actor.load_state_dict(ck["actor_state_dict"], strict=True)
        if use_dual_sup and ck.get("ac_critic_state_dict") is not None:
            ac_critic.load_state_dict(ck["ac_critic_state_dict"], strict=True)
            surr_mod: Optional[nn.Module] = ac_critic
        else:
            surr_mod = None

        sched_res = evaluate_trajectory_blocks(
            actor, val_env, test_blocks, device, specs_eval, ac_surrogate=surr_mod, topo_mode="scheduled"
        )
        unseen3_res = evaluate_trajectory_blocks(
            actor, val_env, test_blocks, device, specs_eval, ac_surrogate=surr_mod, topo_mode="fixed", fixed_topo_id=3
        )
        unseen4_res = evaluate_trajectory_blocks(
            actor, val_env, test_blocks, device, specs_eval, ac_surrogate=surr_mod, topo_mode="fixed", fixed_topo_id=4
        )
        if surr_mod is not None:
            sched_res.update(evaluate_common_bank_blocks(surr_mod, val_env, specs_eval, device, bank_blocks, "scheduled"))
            unseen3_res.update(evaluate_common_bank_blocks(surr_mod, val_env, specs_eval, device, bank_blocks, "fixed", 3))
            unseen4_res.update(evaluate_common_bank_blocks(surr_mod, val_env, specs_eval, device, bank_blocks, "fixed", 4))

        test_eval[label] = {
            "selected_episode": ep_sel,
            "scheduled_smartgrid": sched_res,
            "unseen_contingency_topo": unseen3_res,
            "unseen_topo4": unseen4_res,
        }

    out = {
        "suite": suite_name,
        "feeder": 118,
        "obs_mode": obs_mode,
        "alg": alg,
        "variant_config": vcfg,
        "episodes": episodes,
        "seed": seed,
        "actor_params": n_actor_params,
        "ac_critic_params": n_ac_critic_params,
        "critic_params": n_critic_params,
        "train_zero_pf_fail_count": int(env.zero_pf_fail_count),
        "train_post_pf_fail_count": int(env.post_pf_fail_count),
        "best_val_episode": best_ep,
        "train_replay_v_rmse_milli_pu": float(np.mean(v_hat_rmses[-200:]) * 1e3) if v_hat_rmses else None,
        "train_replay_pl_mae_kw": float(np.mean(pl_edge_maes[-200:]) * 1000.0) if pl_edge_maes else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "val_history": val_history,
        "test_eval": test_eval,
    }
    summary_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 5. Zero-Retrain Frozen `v7` Checkpoint Holdout Worker (Part D)
# ---------------------------------------------------------------------------

def eval_frozen_v7_worker(job: Tuple[str, int, str, str, int, int]) -> Dict:
    """
    Evaluate an ALREADY-FROZEN `v7` model (`runs_v7_clean` or `runs_ieee118_v7_targeted`)
    on the brand-new Untouched Fresh Holdout Suite (`Day 336..339, 346..349, 356..359`,
    fresh RNG seed `20261221`, wider `±25%` noise, `min PV >= 0`, shifted schedule + new `Topo 4`).
    """
    src_group, feeder, obs_mode, alg, seed, gpu_id = job
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

    if src_group == "main_3feeder":
        ckpt_dir = THIS_DIR / "runs_v7_clean" / f"ieee{feeder}_reconfig" / "checkpoints" / f"{alg}_seed{seed}"
    else:
        ckpt_dir = THIS_DIR / "runs_ieee118_v7_targeted" / f"ieee{feeder}_{obs_mode}" / "checkpoints" / f"{alg}_seed{seed}"

    ts = json.loads((ckpt_dir / "train_summary.json").read_text(encoding="utf-8"))
    best_ep = int(ts["best_val_episode"])
    final_ep = int(ts.get("episodes", 24))

    env = ConfigurableObsSmartGridEnv(env_name=feeder, enable_reconfig=True, seed=999, obs_mode=obs_mode)
    prof_meta = apply_fresh_untouched_perturbation_profiles(env, rng_seed=20261221)
    _, _, topo4_meta = append_verified_topo4(env)
    specs = [
        extract_grid_graph_spec_v3(env.model, env.act_q_buses, env.bess_buses, topo_id=tid, device=device)
        for tid in range(len(env.reconfig_topologies))
    ]
    # Ensure each spec reflects its exact topology
    specs = env.build_all_graph_specs(device)

    actor = DecentralizedZonalPVBESSActorGroup(env, hidden_dim=192).to(device)
    has_surr = alg in {"naivesum_phygt_3c", "lex_phygt_3c", "lex_dualsup_mlp_3c"}
    if alg in {"naivesum_phygt_3c", "lex_phygt_3c"}:
        surr_net: Optional[nn.Module] = PhyGTDualCriticsConfigurable(env).to(device)
    elif alg == "lex_dualsup_mlp_3c":
        surr_net = FlatDualSupSimBaCritics(env, hidden_dim=256).to(device)
    else:
        surr_net = None

    bank_blocks = FRESH_HOLDOUT_BLOCKS[:2]  # 8 days -> 384 samples on untouched days!
    eval_out: Dict[str, Dict] = {}
    for lbl, ep_sel in [("best_val", best_ep), ("final_ep", final_ep)]:
        if lbl == "final_ep" and ep_sel == best_ep and "best_val" in eval_out:
            eval_out["final_ep"] = copy.deepcopy(eval_out["best_val"])
            continue
        ck = torch.load(ckpt_dir / f"ckpt_ep{ep_sel}.pt", map_location=device, weights_only=False)
        actor.load_state_dict(ck["actor_state_dict"], strict=True)
        use_surr = None
        if has_surr and surr_net is not None and ck.get("ac_critic_state_dict") is not None:
            surr_net.load_state_dict(ck["ac_critic_state_dict"], strict=True)
            use_surr = surr_net

        orig_sched_fn = env._target_scheduled_topo
        def _shifted_topo(slot: int) -> int:
            hour = slot * 0.25
            return 1 if (9.5 <= hour < 14.5) else (2 if (16.5 <= hour < 21.5) else 0)
        env._target_scheduled_topo = _shifted_topo  # type: ignore[method-assign]
        try:
            shifted_res = evaluate_trajectory_blocks(
                actor, env, FRESH_HOLDOUT_BLOCKS, device, specs, ac_surrogate=use_surr,
                topo_mode="scheduled", shifted_schedule=False
            )
            if use_surr is not None and src_group == "ieee118_targeted":
                shifted_res.update(evaluate_common_bank_blocks(use_surr, env, specs, device, bank_blocks, "scheduled"))
        finally:
            env._target_scheduled_topo = orig_sched_fn  # type: ignore[method-assign]
        topo4_res = evaluate_trajectory_blocks(
            actor, env, FRESH_HOLDOUT_BLOCKS, device, specs, ac_surrogate=use_surr,
            topo_mode="fixed", fixed_topo_id=4, shifted_schedule=False
        )
        if use_surr is not None and src_group == "ieee118_targeted":
            topo4_res.update(evaluate_common_bank_blocks(use_surr, env, specs, device, bank_blocks, "fixed", 4))

        eval_out[lbl] = {
            "selected_episode": ep_sel,
            "shifted_schedule_reconfig": shifted_res,
            "unseen_topo4_fresh": topo4_res,
        }

    return {
        "src_group": src_group,
        "feeder": feeder,
        "obs_mode": obs_mode,
        "alg": alg,
        "seed": seed,
        "profile_meta": prof_meta,
        "topo4_meta": topo4_meta,
        "holdout_eval": eval_out,
    }


# ---------------------------------------------------------------------------
# 6. Aggregation & Part A Forensic Audit Runner
# ---------------------------------------------------------------------------

def _agg(vals: List[float]) -> Dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "per_seed": [float(x) for x in arr]}


def aggregate_records(records: List[Dict], eval_field: str, mode_keys: List[str]) -> Dict:
    out = {}
    for ck_lbl in ["best_val", "final_ep"]:
        out[ck_lbl] = {}
        for mk in mode_keys:
            sample0 = records[0][eval_field][ck_lbl][mk]
            mkeys = [k for k, v in sample0.items() if v is not None]
            out[ck_lbl][mk] = {
                k: _agg([r[eval_field][ck_lbl][mk][k] for r in records]) for k in mkeys
            }
    return out


def run_part_a_forensic_and_nonneg_audit() -> Dict:
    print("\n=== [Part A] Running Forensic PV Audit & Exact Non-Negative Clip Verification ===", flush=True)
    g96 = np.load(str(ROOT_DIR / "gen96.npy")).reshape(-1)
    l96 = np.load(str(ROOT_DIR / "load96.npy")).reshape(-1)
    gp = np.load(str(ROOT_DIR / "gene_pu.npy")).reshape(366, 24)
    lp = np.load(str(ROOT_DIR / "load_pu.npy")).reshape(366, 24)

    g96_days = g96.reshape(-1, 96)
    identical_days = int(np.sum(np.max(np.abs(g96_days - g96_days[0:1, :]), axis=1) < 1e-12))
    neg_slots = np.where(g96_days[0] < 0.0)[0].tolist()

    two_stats = {}
    for f in [33, 69, 118]:
        tg = np.load(str(ROOT_DIR / f"two{f}gen.npy"))
        two_stats[f"two{f}gen.npy"] = {
            "shape": list(tg.shape),
            "sha256": _sha256(ROOT_DIR / f"two{f}gen.npy"),
            "min": float(tg.min()),
            "max": float(tg.max()),
            "negative_entries": int((tg < 0.0).sum()),
            "negative_slot_of_day": sorted(list(set((np.where(tg < 0.0)[0] % 96).tolist()))),
        }

    # Replay frozen v7 Lex-PhyGT-3C (seeds 0..4) on IEEE 118 vm_zero & vm_prev with strict np.maximum(0.0, two118gen)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    nonneg_replay = {}
    for src_tag, obs_mode, base_dir in [
        ("ieee118_main_vm_zero", "vm_zero", THIS_DIR / "runs_v7_clean" / "ieee118_reconfig"),
        ("ieee118_targeted_vm_prev", "vm_prev", THIS_DIR / "runs_ieee118_v7_targeted" / "ieee118_vm_prev"),
    ]:
        env = ConfigurableObsSmartGridEnv(env_name=118, enable_reconfig=True, seed=0, obs_mode=obs_mode)
        env.base_env.gene_pu = np.maximum(0.0, env.base_env.gene_pu.copy())
        assert int((env.base_env.gene_pu < 0.0).sum()) == 0
        env._exo_zero_cache.clear()
        specs = env.build_all_graph_specs(device)
        actor = DecentralizedZonalPVBESSActorGroup(env, hidden_dim=192).to(device)

        sched_pl, sched_v, uns_pl, uns_v = [], [], [], []
        orig_sched_pl, orig_uns_pl = [], []
        for s in range(5):
            ck_dir = base_dir / "checkpoints" / f"lex_phygt_3c_seed{s}"
            ts = json.loads((ck_dir / "train_summary.json").read_text(encoding="utf-8"))
            b_ep = int(ts["best_val_episode"])
            ck = torch.load(ck_dir / f"ckpt_ep{b_ep}.pt", map_location=device, weights_only=False)
            actor.load_state_dict(ck["actor_state_dict"], strict=True)
            rs = evaluate_trajectory_blocks(actor, env, DEV_TEST_BLOCKS, device, specs, None, "scheduled")
            ru = evaluate_trajectory_blocks(actor, env, DEV_TEST_BLOCKS, device, specs, None, "fixed", 3)
            sched_pl.append(rs["daily_ploss_mwh"])
            sched_v.append(rs["viol_step_pct"])
            uns_pl.append(ru["daily_ploss_mwh"])
            uns_v.append(ru["viol_step_pct"])
            orig_sched_pl.append(ts["test_eval"]["best_val"]["scheduled_smartgrid"]["daily_ploss_mwh"])
            orig_uns_pl.append(ts["test_eval"]["best_val"]["unseen_contingency_topo"]["daily_ploss_mwh"])

        nonneg_replay[src_tag] = {
            "scheduled_viol_pct_nonneg": _agg(sched_v),
            "scheduled_ploss_mwh_nonneg": _agg(sched_pl),
            "scheduled_max_abs_ploss_diff_vs_raw_v7": float(np.max(np.abs(np.array(sched_pl) - np.array(orig_sched_pl)))),
            "unseen_viol_pct_nonneg": _agg(uns_v),
            "unseen_ploss_mwh_nonneg": _agg(uns_pl),
            "unseen_max_abs_ploss_diff_vs_raw_v7": float(np.max(np.abs(np.array(uns_pl) - np.array(orig_uns_pl)))),
        }

    # Verify strict nx.is_tree across Topo 0..4 on all 3 feeders
    topo_audit = {}
    for f in [33, 69, 118]:
        env_f = ConfigurableObsSmartGridEnv(env_name=f, enable_reconfig=True, seed=0, obs_mode="vm_zero")
        _, _, t4_meta = append_verified_topo4(env_f)
        t_list = []
        for tid, mask in enumerate(env_f.reconfig_topologies):
            mg = nx.Graph()
            mg.add_nodes_from(range(env_f.n_bus))
            for lid in np.where(mask)[0]:
                mg.add_edge(int(env_f.model.line.at[lid, "from_bus"]), int(env_f.model.line.at[lid, "to_bus"]))
            t_list.append({
                "topo_id": tid,
                "active_edges": int(mask.sum()),
                "is_strict_tree": bool(nx.is_tree(mg) and mg.number_of_edges() == env_f.n_bus - 1),
            })
        topo_audit[f"ieee{f}"] = {"topologies_0_to_4": t_list, "new_topo4_detail": t4_meta}

    audit_obj = {
        "legacy_gen96_forensics": {
            "source_origin": "Env.py line 141 (`name='IBVR'`, Qiong Liu et al. One-Step Two-Critic VVC workspace): composite Inverter-Based Variable Renewable (mixed Wind + PV) single-day 96-slot template tiled 401 times (`38,496` steps) with `Uniform[0.8, 1.2]` per-inverter perturbation.",
            "shape": list(g96.shape),
            "total_days_tiled": int(g96_days.shape[0]),
            "identical_days_to_day0": identical_days,
            "nighttime_00h_to_05h45_range_pu": [float(g96_days[0, :24].min()), float(g96_days[0, :24].max())],
            "negative_slot_indices_in_day": neg_slots,
            "negative_slot_time": "01:30 (slot 6)",
            "negative_value_pu": float(g96_days[0, 6]),
            "two_gen_files": two_stats,
            "nonnegative_clamp_sensitivity_on_frozen_v7_phygt": nonneg_replay,
        },
        "empirical_366d_gene_pu_forensics": {
            "source_origin": "Root workspace `gene_pu.npy` & `load_pu.npy` (`8,784 = 366 x 24` hourly full-year empirical PV & load records; `prepare_annual_revision_profiles.py`). Raw夜间 `-0.0012 p.u.` reflects inverter standby tare loss and is clamped to `0.0000 MW`.",
            "hourly_shape": [366, 24],
            "distinct_empirical_days": int(len(np.unique(np.round(gp, 5), axis=0))),
            "raw_hourly_min_max": [float(gp.min()), float(gp.max())],
            "daily_peak_pv_percentiles_p10_p50_p90_max": [
                float(np.percentile(gp.max(axis=1), 10)),
                float(np.median(gp.max(axis=1))),
                float(np.percentile(gp.max(axis=1), 90)),
                float(gp.max()),
            ],
        },
        "strict_tree_topology_audit_0_to_4": topo_audit,
    }
    FOLLOWUP_ROOT.mkdir(parents=True, exist_ok=True)
    out_p = FOLLOWUP_ROOT / "pv_forensic_and_nonneg_audit.json"
    out_p.write_text(json.dumps(audit_obj, indent=2), encoding="utf-8")
    print(f"  -> Saved Part A forensic & non-neg audit to {out_p}", flush=True)
    return audit_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()

    FOLLOWUP_ROOT.mkdir(parents=True, exist_ok=True)
    n_gpus = max(1, torch.cuda.device_count())
    print(f"Follow-Up Suite | GPUs={n_gpus} | episodes={args.episodes} | max_workers={args.max_workers}", flush=True)

    if args.smoke_only:
        import shutil
        print("Running 2-episode smoke verification of `lex_physprior_mlp_3c` and `noproj_only_phygt_3c`...", flush=True)
        r1 = train_followup_worker(("smoke_test", "vm_prev", "lex_physprior_mlp_3c", 0, 0, 2))
        r2 = train_followup_worker(("smoke_test", "vm_zero", "noproj_only_phygt_3c", 0, 0, 2))
        shutil.rmtree(FOLLOWUP_ROOT / "smoke_test", ignore_errors=True)
        print(f"Smoke OK! PhysPrior AC params={r1['ac_critic_params']:,}, NoProj AC params={r2['ac_critic_params']:,}", flush=True)
        return

    # 1. Part A: Forensic PV audit + non-negative clamp replay
    run_part_a_forensic_and_nonneg_audit()

    # 2. Build all 40 GPU training jobs (Part B: 25 single-factor ablations + Part C: 15 Empirical 366d Clean-PV runs)
    seeds = [0, 1, 2, 3, 4]
    train_jobs: List[Tuple[str, str, str, int, int, int]] = []
    jid = 0
    for alg in ["noproj_only_phygt_3c", "nomask_only_phygt_3c", "unitw_only_phygt_3c"]:
        for s in seeds:
            train_jobs.append(("single_factor_coupling_vm_zero", "vm_zero", alg, s, jid % n_gpus, args.episodes))
            jid += 1
    for obs_m in ["vm_zero", "vm_prev"]:
        for s in seeds:
            train_jobs.append((f"single_factor_physprior_{obs_m}", obs_m, "lex_physprior_mlp_3c", s, jid % n_gpus, args.episodes))
            jid += 1
    for alg in ["lex_mlp_3c", "lex_dualsup_mlp_3c", "lex_phygt_3c"]:
        for s in seeds:
            train_jobs.append(("empirical_366d_cleanpv_vm_prev", "vm_prev", alg, s, jid % n_gpus, args.episodes))
            jid += 1

    print(f"\n=== [Parts B & C] Launching {len(train_jobs)} Paired GPU Training Jobs across {n_gpus} GPUs ===", flush=True)
    t_start = time.perf_counter()
    pending = list(train_jobs)
    results_map: Dict[Tuple[str, str, int], Dict] = {}
    for attempt in range(1, 4):
        if not pending:
            break
        w_cnt = args.max_workers if attempt == 1 else max(2, args.max_workers // 2)
        print(f"  [Wave Attempt {attempt}/3] {len(pending)} jobs (max_workers={w_cnt})...", flush=True)
        failed = []
        with ProcessPoolExecutor(max_workers=w_cnt) as ex:
            fmap = {ex.submit(train_followup_worker, jb): jb for jb in pending}
            for fut in as_completed(fmap):
                jb = fmap[fut]
                try:
                    res = fut.result()
                    results_map[(jb[0], jb[2], jb[3])] = res
                except Exception as exc:
                    print(f"[WARN] Job {jb} failed on attempt {attempt}: {exc}", flush=True)
                    traceback.print_exc()
                    failed.append(jb)
        pending = failed
        if pending:
            time.sleep(3.0)
    if pending:
        raise RuntimeError(f"{len(pending)} training jobs failed after 3 attempts: {pending}")
    print(f"  -> All {len(train_jobs)} GPU training jobs finished in {(time.perf_counter()-t_start)/60.0:.2f} min!", flush=True)

    # Aggregate Part B (`ieee118_single_factor_ablations.json`)
    mode_keys_3 = ["scheduled_smartgrid", "unseen_contingency_topo", "unseen_topo4"]
    b1_out = {}
    for alg in ["noproj_only_phygt_3c", "nomask_only_phygt_3c", "unitw_only_phygt_3c"]:
        recs = [results_map[("single_factor_coupling_vm_zero", alg, s)] for s in seeds]
        b1_out[alg] = {
            "variant_config": recs[0]["variant_config"],
            "ac_critic_params": recs[0]["ac_critic_params"],
            "aggregate": aggregate_records(recs, "test_eval", mode_keys_3),
            "seeds": recs,
        }
    b2_out = {}
    for obs_m in ["vm_zero", "vm_prev"]:
        recs = [results_map[(f"single_factor_physprior_{obs_m}", "lex_physprior_mlp_3c", s)] for s in seeds]
        b2_out[obs_m] = {
            "lex_physprior_mlp_3c": {
                "variant_config": recs[0]["variant_config"],
                "ac_critic_params": recs[0]["ac_critic_params"],
                "aggregate": aggregate_records(recs, "test_eval", mode_keys_3),
                "seeds": recs,
            }
        }
    sf_path = FOLLOWUP_ROOT / "ieee118_single_factor_ablations.json"
    sf_path.write_text(json.dumps({
        "coupling_single_factor_vm_zero": b1_out,
        "encoder_single_factor_physprior_mlp": b2_out,
    }, indent=2), encoding="utf-8")
    print(f"  -> Saved Part B single-factor ablations to {sf_path}", flush=True)

    # Aggregate Part C (`ieee118_empirical_cleanpv_vm_prev.json`) with Physical-Zero & Rule-Droop-TOU references
    emp_env = ConfigurableObsSmartGridEnv(env_name=118, enable_reconfig=True, seed=999, obs_mode="vm_prev")
    emp_prof_meta = apply_empirical_366d_clean_pv_profiles(emp_env, rng_seed=20261221)
    _, _, emp_t4_meta = append_verified_topo4(emp_env)
    emp_specs = emp_env.build_all_graph_specs(torch.device("cpu"))
    p_zero = PhysicalZeroPolicy(emp_env.action_dim)
    p_rule = RuleDroopTOUPolicy(emp_env)
    emp_refs = {}
    for rname, rpol in [("physical_zero", p_zero), ("rule_droop_tou", p_rule)]:
        emp_refs[rname] = {
            "scheduled_smartgrid": evaluate_trajectory_blocks(rpol, emp_env, EMP_TEST_BLOCKS, torch.device("cpu"), emp_specs, None, "scheduled"),
            "unseen_contingency_topo": evaluate_trajectory_blocks(rpol, emp_env, EMP_TEST_BLOCKS, torch.device("cpu"), emp_specs, None, "fixed", 3),
            "unseen_topo4": evaluate_trajectory_blocks(rpol, emp_env, EMP_TEST_BLOCKS, torch.device("cpu"), emp_specs, None, "fixed", 4),
        }
    emp_algs = {}
    for alg in ["lex_mlp_3c", "lex_dualsup_mlp_3c", "lex_phygt_3c"]:
        recs = [results_map[("empirical_366d_cleanpv_vm_prev", alg, s)] for s in seeds]
        emp_algs[alg] = {
            "ac_critic_params": recs[0]["ac_critic_params"],
            "aggregate": aggregate_records(recs, "test_eval", mode_keys_3),
            "seeds": recs,
        }
    emp_path = FOLLOWUP_ROOT / "ieee118_empirical_cleanpv_vm_prev.json"
    emp_path.write_text(json.dumps({
        "profile_metadata": emp_prof_meta,
        "topo4_metadata": emp_t4_meta,
        "train_days_count": len(EMP_TRAIN_DAYS),
        "val_blocks": EMP_VAL_BLOCKS,
        "test_blocks": EMP_TEST_BLOCKS,
        "references": emp_refs,
        "algorithms": emp_algs,
    }, indent=2), encoding="utf-8")
    print(f"  -> Saved Part C 366-day Empirical Solar-Only Clean-PV results to {emp_path}", flush=True)

    # 3. Part D: Zero-Retrain Frozen `v7` Checkpoints Evaluated on Untouched Fresh Holdout Suite
    print("\n=== [Part D] Evaluating ALL 100 Frozen `v7` Checkpoints on Untouched Fresh Holdout + New `Topo 4` ===", flush=True)
    holdout_jobs: List[Tuple[str, int, str, str, int, int]] = []
    hid = 0
    for f in [33, 69, 118]:
        for alg in ["myopic_mlp_3c", "full_td_mlp_3c", "lex_mlp_3c", "naivesum_phygt_3c", "lex_phygt_3c"]:
            for s in seeds:
                holdout_jobs.append(("main_3feeder", f, "vm_zero", alg, s, hid % n_gpus))
                hid += 1
    for alg in ["lex_dualsup_mlp_3c", "lex_phygt_3c"]:
        for s in seeds:
            holdout_jobs.append(("ieee118_targeted", 118, "vm_zero", alg, s, hid % n_gpus))
            hid += 1
    for alg in ["lex_mlp_3c", "lex_dualsup_mlp_3c", "lex_phygt_3c"]:
        for s in seeds:
            holdout_jobs.append(("ieee118_targeted", 118, "vm_prev", alg, s, hid % n_gpus))
            hid += 1

    holdout_res_map: Dict[Tuple[str, int, str, str, int], Dict] = {}
    with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
        fmap = {ex.submit(eval_frozen_v7_worker, jb): jb for jb in holdout_jobs}
        for fut in as_completed(fmap):
            jb = fmap[fut]
            r = fut.result()
            holdout_res_map[(jb[0], jb[1], jb[2], jb[3], jb[4])] = r

    # Compute deterministic references (`physical_zero` & `rule_droop_tou`) on the Untouched Fresh Holdout Suite
    holdout_modes = ["shifted_schedule_reconfig", "unseen_topo4_fresh"]
    frozen_out: Dict[str, Dict] = {"holdout_blocks": FRESH_HOLDOUT_BLOCKS, "main_3feeder": {}, "ieee118_targeted": {}}

    for f in [33, 69, 118]:
        henv = ConfigurableObsSmartGridEnv(env_name=f, enable_reconfig=True, seed=999, obs_mode="vm_zero")
        pmeta = apply_fresh_untouched_perturbation_profiles(henv, rng_seed=20261221)
        _, _, t4m = append_verified_topo4(henv)
        hspecs = henv.build_all_graph_specs(torch.device("cpu"))
        pz = PhysicalZeroPolicy(henv.action_dim)
        pr = RuleDroopTOUPolicy(henv)
        hrefs = {
            "physical_zero": {
                "shifted_schedule_reconfig": evaluate_trajectory_blocks(pz, henv, FRESH_HOLDOUT_BLOCKS, torch.device("cpu"), hspecs, None, "scheduled", shifted_schedule=True),
                "unseen_topo4_fresh": evaluate_trajectory_blocks(pz, henv, FRESH_HOLDOUT_BLOCKS, torch.device("cpu"), hspecs, None, "fixed", 4),
            },
            "rule_droop_tou": {
                "shifted_schedule_reconfig": evaluate_trajectory_blocks(pr, henv, FRESH_HOLDOUT_BLOCKS, torch.device("cpu"), hspecs, None, "scheduled", shifted_schedule=True),
                "unseen_topo4_fresh": evaluate_trajectory_blocks(pr, henv, FRESH_HOLDOUT_BLOCKS, torch.device("cpu"), hspecs, None, "fixed", 4),
            },
        }
        halgs = {}
        for alg in ["myopic_mlp_3c", "full_td_mlp_3c", "lex_mlp_3c", "naivesum_phygt_3c", "lex_phygt_3c"]:
            recs = [holdout_res_map[("main_3feeder", f, "vm_zero", alg, s)] for s in seeds]
            halgs[alg] = {"aggregate": aggregate_records(recs, "holdout_eval", holdout_modes)}
        frozen_out["main_3feeder"][f"ieee{f}_reconfig"] = {
            "profile_meta": pmeta,
            "topo4_meta": t4m,
            "references": hrefs,
            "algorithms": halgs,
        }

    for obs_m, algs_list in [
        ("vm_zero", ["lex_dualsup_mlp_3c", "lex_phygt_3c"]),
        ("vm_prev", ["lex_mlp_3c", "lex_dualsup_mlp_3c", "lex_phygt_3c"]),
    ]:
        henv = ConfigurableObsSmartGridEnv(env_name=118, enable_reconfig=True, seed=999, obs_mode=obs_m)
        apply_fresh_untouched_perturbation_profiles(henv, rng_seed=20261221)
        append_verified_topo4(henv)
        hspecs = henv.build_all_graph_specs(torch.device("cpu"))
        pz = PhysicalZeroPolicy(henv.action_dim)
        pr = RuleDroopTOUPolicy(henv)
        hrefs = {
            "physical_zero": {
                "shifted_schedule_reconfig": evaluate_trajectory_blocks(pz, henv, FRESH_HOLDOUT_BLOCKS, torch.device("cpu"), hspecs, None, "scheduled", shifted_schedule=True),
                "unseen_topo4_fresh": evaluate_trajectory_blocks(pz, henv, FRESH_HOLDOUT_BLOCKS, torch.device("cpu"), hspecs, None, "fixed", 4),
            },
            "rule_droop_tou": {
                "shifted_schedule_reconfig": evaluate_trajectory_blocks(pr, henv, FRESH_HOLDOUT_BLOCKS, torch.device("cpu"), hspecs, None, "scheduled", shifted_schedule=True),
                "unseen_topo4_fresh": evaluate_trajectory_blocks(pr, henv, FRESH_HOLDOUT_BLOCKS, torch.device("cpu"), hspecs, None, "fixed", 4),
            },
        }
        halgs = {}
        for alg in algs_list:
            recs = [holdout_res_map[("ieee118_targeted", 118, obs_m, alg, s)] for s in seeds]
            halgs[alg] = {"aggregate": aggregate_records(recs, "holdout_eval", holdout_modes)}
        frozen_out["ieee118_targeted"][obs_m] = {"references": hrefs, "algorithms": halgs}

    fz_path = FOLLOWUP_ROOT / "frozen_v7_untouched_holdout.json"
    fz_path.write_text(json.dumps(frozen_out, indent=2), encoding="utf-8")
    print(f"  -> Saved Part D frozen v7 untouched holdout results to {fz_path}", flush=True)
    print("\nALL 4 FOLLOW-UP STAGES COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
