"""
Targeted IEEE 118 Targeted Verification Suite
===================================================
Addresses the two decisive experimental comparisons without touching `runs_v5_clean`:

1. Equal-Supervision & Equal-Readout Ablation (`lex_dualsup_mlp_3c`, 5 paired seeds 0..4):
   - Keeps the exact same Flat SimBa-MLP encoder trunk (`hidden_dim=256`, input `[obs, act, q_exec, p_exec]`,
     zero graph structure or impedance priors) as `lex_mlp_3c`.
   - Uses the EXACT SAME nodal post-action voltage `vm_post` (300 * SmoothL1) and active branch
     Joule loss `branch_pl` (300 * SmoothL1) supervision as `lex_phygt_3c`.
   - Uses the EXACT SAME strictly monotonic safety barrier `Q_v` and non-negative active-branch
     sum `Q_p` readout as `lex_phygt_3c`.
   - Also records held-out AC power-flow surrogate prediction accuracy (`RMSE(V_hat)` in milli-p.u.
     and `MAE(sum l_hat)` in kW) on BOTH held-out test days (`topo_id in {0,1,2}`) and the strictly
     held-out unseen contingency topology (`topo_id = 3`), on both a common fixed state-action bank
     and closed-loop trajectories.

2. Pure Field-Measurable Local Observation Verification (`obs_mode = "vm_prev"`, 5 paired seeds 0..4):
   - Replaces simulator zero-control reference voltage `vm_zero` in `obs[:, 0:N]` with the actual
     previous-step post-action bus voltage `vm_prev = V_{t-1}^{post}` (100% locally measurable by
     field bus PTs in each zone with ZERO online power-flow solver).
   - Evaluates the full 3-step ladder (`lex_mlp_3c`, `lex_dualsup_mlp_3c`, `lex_phygt_3c`) across
     all 5 paired seeds `0..4` on IEEE 118 (both scheduled reconfiguration and unseen topology).
   - Reports exact dual-billing metrics (`daily_raw_tou_usd`, `daily_inv_adj_tou_usd` at $78/MWh,
     and `terminal_soc_mean`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from lex_phygt_core import (  # noqa: E402
    CausalTemporalEnergyCriticV3,
    DecentralizedZonalPVBESSActorGroup,
    ElectricFlowGraphLayerV3,
    FlatSimBaDualCriticsV3,
    GridGraphSpecV3,
    MultiScaleSmartGridEnv,
    PhysicalZeroPolicy,
    RuleDroopTOUPolicy,
    SimBaBlock,
    differentiable_physical_actuation,
    lexicographic_3tier_projection,
    unpack_state_physical_slices,
)
from run_lex_phygt_benchmark import ReplayBufferV5, VAL_BLOCKS, TEST_BLOCKS, set_all_seeds  # noqa: E402

TARGET_ROOT = THIS_DIR / "runs_ieee118_v7_targeted"


# ---------------------------------------------------------------------------
# 1. Field-Measurable Observation Wrapper (`vm_zero` vs `vm_prev`)
# ---------------------------------------------------------------------------

class ConfigurableObsSmartGridEnv(MultiScaleSmartGridEnv):
    """
    Supports two observation voltage modes:
      - "vm_zero": exact v5 benchmark protocol (simulator zero-control reference voltage V_t^(0))
      - "vm_prev": pure field-measurement protocol (previous-step post-action bus voltage V_{t-1}^{post})
    """

    def __init__(self, env_name: int = 118, enable_reconfig: bool = True, seed: int = 777, obs_mode: str = "vm_zero"):
        assert obs_mode in ("vm_zero", "vm_prev"), f"Invalid obs_mode={obs_mode}"
        self.obs_mode = obs_mode
        super().__init__(env_name=env_name, enable_reconfig=enable_reconfig, seed=seed)
        self.v_slack_pu = float(self.model.ext_grid["vm_pu"].values[0]) if len(self.model.ext_grid) > 0 else 1.0
        self.last_vm_post = np.ones(self.n_bus, dtype=np.float32) * self.v_slack_pu

    def reset(self, day_idx: int = 0, topo_mode: str = "scheduled", fixed_topo_id: int = 0, init_soc: Optional[np.ndarray] = None) -> np.ndarray:
        self.step_n = int(day_idx) * 96
        self.soc = np.full(self.n_bess, 0.50, dtype=np.float32) if init_soc is None else np.asarray(init_soc, dtype=np.float32).copy()
        self.topo_mode = topo_mode
        tid = int(fixed_topo_id) if topo_mode == "fixed" else self._target_scheduled_topo(0)
        self.set_topology(tid)
        vm_zero, p_exo, q_exo, q_max_all, _ = self._get_zero_injection_state(self.step_n, self.cur_topo_id)
        if self.obs_mode == "vm_prev":
            prev_t = max(0, self.step_n - 1)
            prev_slot = prev_t % 96
            prev_tid = tid if topo_mode == "fixed" else self._target_scheduled_topo(prev_slot)
            vm_prev_init, _, _, _, _ = self._get_zero_injection_state(prev_t, prev_tid)
            self.set_topology(tid)
            self.last_vm_post = vm_prev_init.copy()
            v_obs = self.last_vm_post
        else:
            v_obs = vm_zero
        return self._build_obs_from_cached(0, v_obs, p_exo, q_exo, q_max_all)

    def step(self, action: np.ndarray):
        next_obs, rew_vec, done_day, info, vm_post, branch_pl_all = super().step(action)
        self.last_vm_post = vm_post.copy()
        if self.obs_mode == "vm_prev":
            next_obs = next_obs.copy()
            next_obs[0:self.n_bus] = self.last_vm_post
        return next_obs, rew_vec, done_day, info, vm_post, branch_pl_all


# ---------------------------------------------------------------------------
# 2. Equal-Supervision & Equal-Readout Flat SimBa-MLP Dual Critics
#    + `vm_prev`-Compatible PhyGTDualCritics
# ---------------------------------------------------------------------------

class FlatDualSupSimBaCritics(nn.Module):
    """
    Strict Equal-Supervision & Equal-Readout Flat SimBa-MLP Control (`lex_dualsup_mlp_3c`):
      - Encoder: Same Flat SimBa-MLP(hidden_dim=256) trunks over `[obs, act, q_exec, p_exec]`
        as `FlatSimBaDualCriticsV3` (`lex_mlp_3c`). Zero graph edges or branch impedances.
      - Supervision: Exact same `vm_post` (300 * SmoothL1) + `branch_pl` (300 * SmoothL1).
      - Readout & Safety Barrier: Exact same monotonic nodal barrier `Q_v` and non-negative
        active-branch sum `Q_p` as `PhyGTDualCritics`.
    """

    def __init__(self, env: MultiScaleSmartGridEnv, hidden_dim: int = 256):
        super().__init__()
        self.n_bus = env.n_bus
        self.n_total_lines = env.n_total_lines
        self.n_iber = env.n_iber
        self.n_svc = env.n_svc
        self.n_bess = env.n_bess
        self.n_q_act = env.n_q_act
        self.n_sw = env.n_sw
        self.bess_p_max = env.bess_p_max_mw
        self.bess_q_max = env.bess_q_max_mvar
        self.loss_scale = float(env.cfg["loss_scale"])
        in_dim = env.obs_dim + env.action_dim + env.n_q_act + env.n_bess

        self.v_trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            SimBaBlock(hidden_dim),
            SimBaBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.v_head = nn.Linear(hidden_dim, self.n_bus)
        nn.init.zeros_(self.v_head.weight)
        nn.init.zeros_(self.v_head.bias)

        self.pl_trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            SimBaBlock(hidden_dim),
            SimBaBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.pl_head = nn.Linear(hidden_dim, self.n_total_lines)

    def forward(
        self, obs: torch.Tensor, act: torch.Tensor, spec: GridGraphSpecV3
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vm_ref = obs[:, 0:self.n_bus]
        q_exec, p_exec = differentiable_physical_actuation(
            obs, act, self.n_bus, self.n_iber, self.n_svc, self.n_bess, self.n_sw, self.bess_p_max, self.bess_q_max
        )
        x = torch.cat([obs, act, q_exec, p_exec], dim=-1)

        v_hat_pu = vm_ref + 0.05 * self.v_head(self.v_trunk(x))
        over_m = F.softplus((v_hat_pu - 1.0465) * 500.0) / 500.0
        under_m = F.softplus((0.9535 - v_hat_pu) * 500.0) / 500.0
        qv = -50.0 * (over_m + under_m).sum(dim=1, keepdim=True)

        all_pl_hat = F.softplus(self.pl_head(self.pl_trunk(x)) - 2.5) * 0.05
        branch_pl_hat = all_pl_hat.index_select(1, spec.active_line_indices)
        qp = -self.loss_scale * branch_pl_hat.sum(dim=1, keepdim=True)
        return qv, qp, v_hat_pu, branch_pl_hat


class PhyGTDualCriticsConfigurable(nn.Module):
    """
    Identical to PhyGTDualCriticsV3 when obs_mode=='vm_zero';
    when obs_mode=='vm_prev' (no simulator vm_zero), forms the linear DistFlow prior
    purely from post-action net injections (P_post, Q_post) and branch impedances:
        v_lin_est = V_slack - P_post @ Z_R - Q_post @ Z_X.
    """

    def __init__(self, env: ConfigurableObsSmartGridEnv, hidden_dim: int = 128, num_layers: int = 2, num_heads: int = 4):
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

        self.node_embed = nn.Sequential(
            nn.Linear(10, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList(
            [ElectricFlowGraphLayerV3(hidden_dim, edge_dim=4, num_heads=num_heads) for _ in range(num_layers)]
        )
        self.v_res_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.v_res_head[-1].weight)
        nn.init.zeros_(self.v_res_head[-1].bias)

        self.edge_loss_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + 6, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self, obs: torch.Tensor, act: torch.Tensor, spec: GridGraphSpecV3
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = obs.size(0)
        N = self.n_bus
        vm_obs, p_exo, q_exo, _, _, _, _, _, _ = unpack_state_physical_slices(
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

        h = self.node_embed(node_x)
        for layer in self.layers:
            h = layer(h, spec)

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
# 3. Evaluation with Exact Dual-Billing, Terminal SoC, & Held-Out Surrogate Error
# ---------------------------------------------------------------------------

def evaluate_detailed_with_surrogate(
    policy: nn.Module,
    env: ConfigurableObsSmartGridEnv,
    blocks: List[Tuple[int, int]],
    device: torch.device,
    specs: List[GridGraphSpecV3],
    ac_surrogate: Optional[nn.Module] = None,
    topo_mode: str = "scheduled",
    fixed_topo_id: int = 0,
) -> Dict[str, Optional[float]]:
    policy.eval()
    if ac_surrogate is not None:
        ac_surrogate.eval()

    tot_ploss_mwh = 0.0
    tot_viol_pu = 0.0
    tot_bus_viol_pct = 0.0
    tot_step_viol = 0.0
    tot_raw_tou_usd = 0.0
    tot_inv_adj_tou_usd = 0.0
    tot_obj = 0.0
    max_peak_mw = -1e9
    end_socs = []

    v_sq_errs = []
    pl_tot_abs_errs_kw = []
    pl_edge_sum_abs_errs_kw = []

    total_days = sum(nd for _, nd in blocks)
    total_steps = total_days * 96

    with torch.no_grad():
        for start_day, n_days in blocks:
            obs = env.reset(day_idx=start_day, topo_mode=topo_mode, fixed_topo_id=fixed_topo_id)
            for _ in range(n_days * 96):
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                act_t = policy(obs_t)
                act = act_t.squeeze(0).cpu().numpy()
                next_obs, rew_vec, _, info, vm_post, branch_pl = env.step(act)

                if ac_surrogate is not None:
                    spec_t = specs[int(info["topo_id"])]
                    _, _, v_hat, edge_pl_hat = ac_surrogate(obs_t, act_t, spec_t)
                    vm_gt = torch.as_tensor(vm_post, dtype=torch.float32, device=device).unsqueeze(0)
                    pl_gt = torch.as_tensor(branch_pl, dtype=torch.float32, device=device).unsqueeze(0).index_select(
                        1, spec_t.active_line_indices
                    )
                    v_sq_errs.append(float(F.mse_loss(v_hat, vm_gt).item()))
                    pl_edge_sum_abs_errs_kw.append(float((edge_pl_hat - pl_gt).abs().sum().item() * 1000.0))
                    pl_tot_abs_errs_kw.append(float((edge_pl_hat.sum() - pl_gt.sum()).abs().item() * 1000.0))

                obs = next_obs
                tot_ploss_mwh += info["p_loss_mw"] * 0.25
                tot_viol_pu += info["viol_total_pu"]
                tot_bus_viol_pct += info["bus_viol_pct"]
                tot_step_viol += info["step_viol"]
                tot_inv_adj_tou_usd += info["tou_cost_dollars"]
                tot_raw_tou_usd += info["raw_tou_dollars"]
                tot_obj += float(rew_vec[0] + rew_vec[1] + rew_vec[2])
                max_peak_mw = max(max_peak_mw, info["grid_import_mw"])
            end_socs.append(float(np.mean(env.soc)))

    policy.train()
    if ac_surrogate is not None:
        ac_surrogate.train()

    n_d = float(total_days)
    return {
        "daily_total_obj": tot_obj / n_d,
        "viol_step_pct": 100.0 * tot_step_viol / total_steps,
        "bus_viol_pct": tot_bus_viol_pct / total_steps,
        "daily_viol_pu": tot_viol_pu / n_d,
        "daily_ploss_mwh": tot_ploss_mwh / n_d,
        "daily_tou_bill_usd": tot_inv_adj_tou_usd / n_d,
        "daily_inv_adj_tou_usd": tot_inv_adj_tou_usd / n_d,
        "daily_raw_tou_usd": tot_raw_tou_usd / n_d,
        "terminal_soc_mean": float(np.mean(end_socs)),
        "peak_import_mw": max_peak_mw,
        "heldout_v_rmse_milli_pu": float(np.sqrt(np.mean(v_sq_errs)) * 1e3) if v_sq_errs else None,
        "heldout_pl_edge_sum_mae_kw": float(np.mean(pl_edge_sum_abs_errs_kw)) if pl_edge_sum_abs_errs_kw else None,
        "heldout_pl_total_mae_kw": float(np.mean(pl_tot_abs_errs_kw)) if pl_tot_abs_errs_kw else None,
    }


def evaluate_common_surrogate_bank(
    ac_surrogate: nn.Module,
    env: ConfigurableObsSmartGridEnv,
    specs: List[GridGraphSpecV3],
    device: torch.device,
    topo_mode: str = "scheduled",
    fixed_topo_id: int = 0,
) -> Dict[str, float]:
    """
    Evaluates a dual-supervised AC Critic against ground-truth pandapower AC power flow
    on an IDENTICAL seeded sequence of random feasible actions over TEST_BLOCKS (every 2nd step = 384 samples),
    eliminating any policy-distribution shift when comparing FlatDualSupMLP vs PhyGT!
    """
    ac_surrogate.eval()
    rng = np.random.RandomState(20261120)
    v_sq_errs = []
    pl_edge_sum_abs_errs_kw = []
    pl_tot_abs_errs_kw = []

    with torch.no_grad():
        for start_day, n_days in TEST_BLOCKS:
            obs = env.reset(day_idx=start_day, topo_mode=topo_mode, fixed_topo_id=fixed_topo_id)
            for step_i in range(n_days * 96):
                act = rng.uniform(-0.80, 0.80, size=env.action_dim).astype(np.float32)
                next_obs, _, _, info, vm_post, branch_pl = env.step(act)
                if step_i % 2 == 0:
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    act_t = torch.as_tensor(act, dtype=torch.float32, device=device).unsqueeze(0)
                    spec_t = specs[int(info["topo_id"])]
                    _, _, v_hat, edge_pl_hat = ac_surrogate(obs_t, act_t, spec_t)
                    vm_gt = torch.as_tensor(vm_post, dtype=torch.float32, device=device).unsqueeze(0)
                    pl_gt = torch.as_tensor(branch_pl, dtype=torch.float32, device=device).unsqueeze(0).index_select(
                        1, spec_t.active_line_indices
                    )
                    v_sq_errs.append(float(F.mse_loss(v_hat, vm_gt).item()))
                    pl_edge_sum_abs_errs_kw.append(float((edge_pl_hat - pl_gt).abs().sum().item() * 1000.0))
                    pl_tot_abs_errs_kw.append(float((edge_pl_hat.sum() - pl_gt.sum()).abs().item() * 1000.0))
                obs = next_obs

    ac_surrogate.train()
    return {
        "bank_v_rmse_milli_pu": float(np.sqrt(np.mean(v_sq_errs)) * 1e3),
        "bank_pl_edge_sum_mae_kw": float(np.mean(pl_edge_sum_abs_errs_kw)),
        "bank_pl_total_mae_kw": float(np.mean(pl_tot_abs_errs_kw)),
    }


# ---------------------------------------------------------------------------
# 4. Single-Run Trainer
# ---------------------------------------------------------------------------

TARGETED_ALGS = ["lex_mlp_3c", "lex_dualsup_mlp_3c", "lex_phygt_3c"]


def train_targeted_run(
    obs_mode: str,
    alg: str,
    seed: int,
    feeder: int = 118,
    episodes: int = 24,
    eval_every: int = 6,
) -> Dict:
    assert alg in TARGETED_ALGS, f"Unsupported alg={alg}"
    scen_tag = f"ieee{feeder}_{obs_mode}"
    run_dir = TARGET_ROOT / scen_tag / "checkpoints" / f"{alg}_seed{seed}"
    summary_path = run_dir / "train_summary.json"
    if summary_path.exists():
        print(f"[reuse] {scen_tag} | {alg} | seed={seed}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    set_all_seeds(seed)
    env = ConfigurableObsSmartGridEnv(env_name=feeder, enable_reconfig=True, seed=seed, obs_mode=obs_mode)
    val_env = ConfigurableObsSmartGridEnv(env_name=feeder, enable_reconfig=True, seed=seed + 1000, obs_mode=obs_mode)
    specs = env.build_all_graph_specs(device)
    n_train_topos = min(3, len(specs))

    set_all_seeds(seed)
    actor = DecentralizedZonalPVBESSActorGroup(env, hidden_dim=192).to(device)
    actor_targ = copy.deepcopy(actor).requires_grad_(False)
    actor_opt = optim.Adam(actor.parameters(), lr=2.5e-4)

    use_dual_sup = alg in ("lex_dualsup_mlp_3c", "lex_phygt_3c")
    if alg == "lex_phygt_3c":
        ac_critic = PhyGTDualCriticsConfigurable(env, hidden_dim=128, num_layers=2, num_heads=4).to(device)
    elif alg == "lex_dualsup_mlp_3c":
        ac_critic = FlatDualSupSimBaCritics(env, hidden_dim=256).to(device)
    else:
        ac_critic = FlatSimBaDualCriticsV3(env, hidden_dim=256, twin=False).to(device)

    qe = CausalTemporalEnergyCriticV3(env, hidden_dim=192, causal_mask=True).to(device)
    qe_targ = copy.deepcopy(qe).requires_grad_(False)

    critic_params = list(ac_critic.parameters()) + list(qe.parameters())
    critic_opt = optim.Adam(critic_params, lr=4.5e-4)

    n_actor_params = sum(p.numel() for p in actor.parameters())
    n_ac_critic_params = sum(p.numel() for p in ac_critic.parameters())
    n_critic_params = sum(p.numel() for p in critic_params)

    tot_grad_steps = max(1, episodes * 192 - 288)
    actor_sched = optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=tot_grad_steps, eta_min=5e-5)
    critic_sched = optim.lr_scheduler.CosineAnnealingLR(critic_opt, T_max=tot_grad_steps * 2, eta_min=1e-4)

    buf = ReplayBufferV5(env.obs_dim, env.action_dim, env.n_bus, env.n_total_lines, capacity=30000)
    warmup_steps = 288
    batch_size = 128
    gamma_e = 0.98
    tau = 0.015
    step_count = 0
    v_hat_rmses = []
    pl_edge_maes = []
    val_history = []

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
                            spec_t = specs[tid]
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
                                qv_t, qp_t, _, _ = ac_critic(batch["obs"][mt], a_leaf[mt], specs[tid])
                                qv_all[mt] = qv_t
                                qp_all[mt] = qp_t
                        else:
                            qv_all, qp_all = ac_critic(batch["obs"], a_leaf)

                        g_v = torch.autograd.grad((2.5 * qv_all).sum(), a_leaf, retain_graph=True)[0]
                        g_p = torch.autograd.grad(qp_all.sum(), a_leaf, retain_graph=True)[0]
                        g_e = torch.autograd.grad((1.15 * qe_l).sum(), a_leaf)[0]
                        g_tot = lexicographic_3tier_projection(g_v, g_p, g_e) / float(batch_size)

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
            vm = evaluate_detailed_with_surrogate(
                actor, val_env, VAL_BLOCKS, device, specs, ac_surrogate=None, topo_mode="scheduled"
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
                f"[{scen_tag:16s} | {alg:20s} | s={seed} | ep={ep:2d}] "
                f"Val StepViol={vm['viol_step_pct']:5.2f}% | Ploss={vm['daily_ploss_mwh']:.3f} MWh | "
                f"InvAdjTOU=${vm['daily_inv_adj_tou_usd']:.1f} (Raw=${vm['daily_raw_tou_usd']:.1f}, SoC={vm['terminal_soc_mean']:.3f}) | "
                f"Peak={vm['peak_import_mw']:.2f} MW | Obj={vm['daily_total_obj']:.2f}",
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

    unseen_tid = len(specs) - 1
    test_eval = {}
    for label, ep_sel in [("best_val", best_ep), ("final_ep", episodes)]:
        ck = torch.load(run_dir / f"ckpt_ep{ep_sel}.pt", map_location=device, weights_only=False)
        actor.load_state_dict(ck["actor_state_dict"], strict=True)
        if use_dual_sup and ck.get("ac_critic_state_dict") is not None:
            ac_critic.load_state_dict(ck["ac_critic_state_dict"], strict=True)
            surr_mod = ac_critic
        else:
            surr_mod = None

        sched_res = evaluate_detailed_with_surrogate(
            actor, val_env, TEST_BLOCKS, device, specs, ac_surrogate=surr_mod, topo_mode="scheduled"
        )
        unseen_res = evaluate_detailed_with_surrogate(
            actor, val_env, TEST_BLOCKS, device, specs, ac_surrogate=surr_mod, topo_mode="fixed", fixed_topo_id=unseen_tid
        )
        if surr_mod is not None and label == "best_val":
            sched_bank = evaluate_common_surrogate_bank(surr_mod, val_env, specs, device, topo_mode="scheduled")
            unseen_bank = evaluate_common_surrogate_bank(
                surr_mod, val_env, specs, device, topo_mode="fixed", fixed_topo_id=unseen_tid
            )
            sched_res.update(sched_bank)
            unseen_res.update(unseen_bank)

        test_eval[label] = {
            "selected_episode": ep_sel,
            "scheduled_smartgrid": sched_res,
            "unseen_contingency_topo": unseen_res,
        }

    out = {
        "feeder": feeder,
        "obs_mode": obs_mode,
        "alg": alg,
        "seed": seed,
        "actor_params": n_actor_params,
        "ac_critic_params": n_ac_critic_params,
        "critic_params": n_critic_params,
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
# 5. Multi-GPU Batch Orchestrator & Aggregator
# ---------------------------------------------------------------------------

def _agg(vals: List[float]) -> Dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "per_seed": [float(x) for x in arr]}


def summarize_suite(obs_mode: str, algs: List[str], seeds: List[int], feeder: int = 118) -> Dict:
    scen_tag = f"ieee{feeder}_{obs_mode}"
    device = torch.device("cpu")
    env = ConfigurableObsSmartGridEnv(env_name=feeder, enable_reconfig=True, seed=999, obs_mode=obs_mode)
    specs = env.build_all_graph_specs(device)
    unseen_tid = len(specs) - 1
    p_zero = PhysicalZeroPolicy(env.action_dim).to(device)
    p_rule = RuleDroopTOUPolicy(env).to(device)

    refs = {
        "physical_zero": {
            "scheduled_smartgrid": evaluate_detailed_with_surrogate(p_zero, env, TEST_BLOCKS, device, specs, None, "scheduled"),
            "unseen_contingency_topo": evaluate_detailed_with_surrogate(p_zero, env, TEST_BLOCKS, device, specs, None, "fixed", unseen_tid),
        },
        "rule_droop_tou": {
            "scheduled_smartgrid": evaluate_detailed_with_surrogate(p_rule, env, TEST_BLOCKS, device, specs, None, "scheduled"),
            "unseen_contingency_topo": evaluate_detailed_with_surrogate(p_rule, env, TEST_BLOCKS, device, specs, None, "fixed", unseen_tid),
        },
    }

    alg_out = {}
    for alg in algs:
        rows = []
        for s in seeds:
            p = TARGET_ROOT / scen_tag / "checkpoints" / f"{alg}_seed{s}" / "train_summary.json"
            rows.append(json.loads(p.read_text(encoding="utf-8")))

        agg_rules = {}
        for rlabel in ["best_val", "final_ep"]:
            agg_modes = {}
            for mkey in ["scheduled_smartgrid", "unseen_contingency_topo"]:
                sample_d = rows[0]["test_eval"][rlabel][mkey]
                agg_modes[mkey] = {}
                for k, v0 in sample_d.items():
                    if v0 is None:
                        agg_modes[mkey][k] = None
                    else:
                        agg_modes[mkey][k] = _agg([r["test_eval"][rlabel][mkey][k] for r in rows])
            agg_rules[rlabel] = agg_modes

        tr_v = [r["train_replay_v_rmse_milli_pu"] for r in rows if r["train_replay_v_rmse_milli_pu"] is not None]
        tr_p = [r["train_replay_pl_mae_kw"] for r in rows if r["train_replay_pl_mae_kw"] is not None]
        alg_out[alg] = {
            "actor_params": rows[0]["actor_params"],
            "ac_critic_params": rows[0]["ac_critic_params"],
            "critic_params": rows[0]["critic_params"],
            "train_replay_v_rmse_milli_pu": _agg(tr_v) if tr_v else None,
            "train_replay_pl_mae_kw": _agg(tr_p) if tr_p else None,
            "aggregate": agg_rules,
            "seeds": rows,
        }

    return {"feeder": feeder, "obs_mode": obs_mode, "references": refs, "algorithms": alg_out}


def launch_all_targeted(gpus: List[int], max_workers: int, seeds: List[int]) -> None:
    TARGET_ROOT.mkdir(parents=True, exist_ok=True)
    log_dir = TARGET_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Jobs:
    #   1) vm_zero: lex_dualsup_mlp_3c (5 seeds, pairs directly with runs_v5_clean lex_mlp_3c & lex_phygt_3c)
    #               + lex_phygt_3c (5 seeds, saves ac_critic_state_dict for held-out surrogate RMSE/MAE!)
    #   2) vm_prev: lex_mlp_3c, lex_dualsup_mlp_3c, lex_phygt_3c (5 seeds each = 15 runs, pure field measurement!)
    job_specs: List[Tuple[str, str, int]] = []
    for s in seeds:
        job_specs.append(("vm_zero", "lex_dualsup_mlp_3c", s))
        job_specs.append(("vm_zero", "lex_phygt_3c", s))
    for s in seeds:
        for a in ["lex_mlp_3c", "lex_dualsup_mlp_3c", "lex_phygt_3c"]:
            job_specs.append(("vm_prev", a, s))

    pending: List[Tuple[str, str, int]] = []
    for obs_m, alg, s in job_specs:
        sp = TARGET_ROOT / f"ieee118_{obs_m}" / "checkpoints" / f"{alg}_seed{s}" / "train_summary.json"
        if sp.exists():
            print(f"[batch] Already done: {obs_m} | {alg} | s={s}", flush=True)
        else:
            pending.append((obs_m, alg, s))

    print(f"[batch] Launching {len(pending)}/{len(job_specs)} IEEE 118 targeted jobs across GPUs {gpus} (workers={max_workers})", flush=True)

    def _worker(idx: int, job: Tuple[str, str, int]):
        obs_m, alg, s = job
        gpu_id = gpus[idx % len(gpus)]
        env_os = os.environ.copy()
        env_os["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env_os["OMP_NUM_THREADS"] = "1"
        env_os["MKL_NUM_THREADS"] = "1"
        log_f = log_dir / f"ieee118_{obs_m}_{alg}_seed{s}.log"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--single",
            "--obs-mode", obs_m,
            "--alg", alg,
            "--seed", str(s),
        ]
        for attempt in range(3):
            with open(log_f, "w", encoding="utf-8") as lf:
                proc = subprocess.run(cmd, env=env_os, stdout=lf, stderr=subprocess.STDOUT)
            if proc.returncode == 0:
                return f"Done GPU-{gpu_id}: {obs_m} | {alg} | s={s}"
            time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Failed ({proc.returncode}): {obs_m} {alg} s={s} -> {log_f}")

    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_worker, i, j) for i, j in enumerate(pending)]
            for fut in as_completed(futs):
                print(fut.result(), flush=True)

    out_summary = {
        "vm_zero_ablation_and_surrogate": summarize_suite("vm_zero", ["lex_dualsup_mlp_3c", "lex_phygt_3c"], seeds),
        "vm_prev_field_measurement_3ladder": summarize_suite(
            "vm_prev", ["lex_mlp_3c", "lex_dualsup_mlp_3c", "lex_phygt_3c"], seeds
        ),
    }
    out_file = TARGET_ROOT / "ieee118_targeted_ablation_results.json"
    out_file.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"[batch] Saved complete IEEE 118 targeted results -> {out_file}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--single", action="store_true")
    p.add_argument("--obs-mode", type=str, default="vm_zero")
    p.add_argument("--alg", type=str, default="lex_dualsup_mlp_3c")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = p.parse_args()

    if args.single:
        train_targeted_run(obs_mode=args.obs_mode, alg=args.alg, seed=args.seed)
    else:
        launch_all_targeted(gpus=args.gpus, max_workers=args.max_workers, seeds=args.seeds)


if __name__ == "__main__":
    main()
