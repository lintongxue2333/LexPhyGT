"""
Lexicographic Hybrid-Horizon Physics-Graph Three-Critic (Lex-PhyGT-3C)
for Multi-Timescale PV-SVG-BESS-EVCS Active Distribution Networks (v5)
======================================================================
Core Methodological Architecture (Node-Edge-Storage Tri-Level Physics Decomposition):
  1. Nodes (Bus Voltage Safety, gamma_v = 0):
       Differentiable physical (P_post, Q_post) bus-injection scattering + DistFlow prior
       + Electric-Flow Graph Transformer -> Nodal post-action voltage surrogate V_hat(G_t, a)
       supervised by replay `vm_post` (0 extra PF calls), composed with a strictly monotonic
       Margin-Clean Nodal Barrier Q_v^PhyGT(V_hat) (zero safe-zone gradient ripple!).
  2. Edges (Branch Joule Loss, gamma_p = 0):
       Resistance-weighted branch difference readout -> Non-negative per-branch active loss
       surrogate l_hat_e(G_t, a) >= 0 supervised by replay `branch_pl_mw` (0 extra PF calls),
       summed directly over live edges E_t: Q_p^PhyGT = -loss_scale * sum_{e in E_t} l_hat_e.
  3. Storage Units (Inter-temporal Arbitrage & Peak Shaving, gamma_e = 0.98):
       Variance-reduced potential-shaped storage & peak-shaving reward + Causal Action-Subspace
       Twin SimBa Critic Q_e routed strictly to BESS active power P_bess (dQ_e / da_Q === 0).
  4. Policy Update:
       Three-Tier Lexicographic Conflict-Projected Policy Gradient
       (Tier 1: Nodal Voltage Safety -> Tier 2: Branch Joule Loss -> Tier 3: TOU & Peak Economy).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandapower as pp
import pandapower.topology as top
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import Env  # noqa: E402


def _safe_runpp(model) -> bool:
    try:
        pp.runpp(model, algorithm="bfsw", numba=Env._PP_RUNPP_NUMBA)
        return True
    except Exception:
        try:
            pp.runpp(model, algorithm="nr", init="flat", max_iteration=50, numba=Env._PP_RUNPP_NUMBA)
            return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# 1. Topology & Electrical Sensitivity Tensor Extraction
# ---------------------------------------------------------------------------

@dataclass
class GridGraphSpecV3:
    topo_id: int
    n_bus: int
    active_line_indices: torch.Tensor  # (E_u,) indices into net.line for active branches
    edge_index: torch.Tensor           # (2, 2*E_u) directed edges
    edge_attr: torch.Tensor            # (2*E_u, 4): normalized [r_pu, x_pu, z_pu, log1p(b)]
    r_branch_pu: torch.Tensor          # (E_u, 1) physical branch resistance scale
    z_reactance: torch.Tensor          # (N, N) normalized Thévenin mutual reactance B^{-1}
    z_resistance: torch.Tensor         # (N, N) normalized Thévenin mutual resistance G^{-1}
    z_x_raw_pu: torch.Tensor           # (N, N) per-MVAr p.u. mutual reactance for DistFlow prior
    z_r_raw_pu: torch.Tensor           # (N, N) per-MW p.u. mutual resistance for DistFlow prior
    slack_dist: torch.Tensor           # (N, 1) normalized electrical distance to slack
    act_q_buses: torch.Tensor          # (M_q,) bus index for each reactive actuator
    bess_buses: torch.Tensor           # (M_bess,) bus index for each BESS unit


def extract_grid_graph_spec_v3(
    net,
    act_q_buses: List[int],
    bess_buses: List[int],
    topo_id: int = 0,
    device: torch.device = torch.device("cpu"),
) -> GridGraphSpecV3:
    n_bus = len(net.bus)
    base_mva = float(getattr(net, "sn_mva", 1.0) or 1.0)

    src_list, dst_list, attr_list, r_u_list, line_idx_list = [], [], [], [], []
    L_x = np.zeros((n_bus, n_bus), dtype=np.float64)
    L_r = np.zeros((n_bus, n_bus), dtype=np.float64)

    for line_i, row in net.line.iterrows():
        if not bool(row.get("in_service", True)):
            continue
        u = int(row["from_bus"])
        v = int(row["to_bus"])
        if u == v or u >= n_bus or v >= n_bus:
            continue
        length = max(float(row.get("length_km", 1.0)), 1e-6)
        parallel = max(float(row.get("parallel", 1.0)), 1.0)
        r_ohm = float(row.get("r_ohm_per_km", 0.01)) * length / parallel
        x_ohm = float(row.get("x_ohm_per_km", 0.01)) * length / parallel
        vn_kv = max(float(net.bus.at[u, "vn_kv"]), 1e-3)
        z_base = (vn_kv ** 2) / max(base_mva, 1e-6)
        r_pu = max(r_ohm / z_base, 1e-6)
        x_pu = max(x_ohm / z_base, 1e-6)
        z_pu = math.hypot(r_pu, x_pu)
        b_series = x_pu / max(r_pu * r_pu + x_pu * x_pu, 1e-8)

        feat = [r_pu, x_pu, z_pu, math.log1p(b_series)]
        src_list.extend([u, v])
        dst_list.extend([v, u])
        attr_list.extend([feat, feat])
        r_u_list.append(r_pu)
        line_idx_list.append(int(line_i))

        w_x = 1.0 / x_pu
        w_r = 1.0 / r_pu
        L_x[u, u] += w_x
        L_x[v, v] += w_x
        L_x[u, v] -= w_x
        L_x[v, u] -= w_x

        L_r[u, u] += w_r
        L_r[v, v] += w_r
        L_r[u, v] -= w_r
        L_r[v, u] -= w_r

    slack_buses = [int(b) for b in net.ext_grid["bus"].values] if hasattr(net, "ext_grid") and len(net.ext_grid) > 0 else [0]
    L_x_g = L_x.copy()
    L_r_g = L_r.copy()
    for sb in slack_buses:
        L_x_g[sb, :] = 0.0
        L_x_g[:, sb] = 0.0
        L_x_g[sb, sb] = 1e8
        L_r_g[sb, :] = 0.0
        L_r_g[:, sb] = 0.0
        L_r_g[sb, sb] = 1e8

    Z_x_raw = np.linalg.pinv(L_x_g + 1e-7 * np.eye(n_bus))
    Z_r_raw = np.linalg.pinv(L_r_g + 1e-7 * np.eye(n_bus))
    for sb in slack_buses:
        Z_x_raw[sb, :] = 0.0
        Z_x_raw[:, sb] = 0.0
        Z_r_raw[sb, :] = 0.0
        Z_r_raw[:, sb] = 0.0

    Z_x_mw = Z_x_raw / max(base_mva, 1e-6)
    Z_r_mw = Z_r_raw / max(base_mva, 1e-6)

    slack_dist = np.diag(Z_x_raw).copy()
    if slack_dist.max() > 1e-9:
        slack_dist = slack_dist / slack_dist.max()
    Z_x_norm = Z_x_raw / max(Z_x_raw.max(), 1e-9)
    Z_r_norm = Z_r_raw / max(Z_r_raw.max(), 1e-9)

    edge_attr_np = np.asarray(attr_list, dtype=np.float32)
    if len(edge_attr_np) > 0:
        scale = np.maximum(np.std(edge_attr_np[:, :3], axis=0, keepdims=True), 1e-4)
        edge_attr_np[:, :3] = edge_attr_np[:, :3] / scale

    r_u_np = np.asarray(r_u_list, dtype=np.float32)
    r_u_np = r_u_np / max(float(np.mean(r_u_np)), 1e-6)

    return GridGraphSpecV3(
        topo_id=int(topo_id),
        n_bus=n_bus,
        active_line_indices=torch.tensor(line_idx_list, dtype=torch.long, device=device),
        edge_index=torch.tensor([src_list, dst_list], dtype=torch.long, device=device),
        edge_attr=torch.tensor(edge_attr_np, dtype=torch.float32, device=device),
        r_branch_pu=torch.tensor(r_u_np[:, None], dtype=torch.float32, device=device),
        z_reactance=torch.tensor(Z_x_norm, dtype=torch.float32, device=device),
        z_resistance=torch.tensor(Z_r_norm, dtype=torch.float32, device=device),
        z_x_raw_pu=torch.tensor(Z_x_mw, dtype=torch.float32, device=device),
        z_r_raw_pu=torch.tensor(Z_r_mw, dtype=torch.float32, device=device),
        slack_dist=torch.tensor(slack_dist[:, None], dtype=torch.float32, device=device),
        act_q_buses=torch.tensor(act_q_buses, dtype=torch.long, device=device),
        bess_buses=torch.tensor(bess_buses, dtype=torch.long, device=device),
    )


# ---------------------------------------------------------------------------
# 2. Multi-Scale Smart Grid PV + SVG + BESS + EVCS Environment (33 / 69 / 118)
# ---------------------------------------------------------------------------

FEEDER_CONFIGS = {
    33: {
        "id_iber": [17, 21, 24],
        "id_svc": [32],
        "bess_buses": [15, 30],
        "evcs_buses": [17, 29, 32],
        "zones": [
            {"buses": list(range(6, 18)), "q_idx": [0, 4], "bess_idx": [0]},
            {"buses": list(range(18, 22)), "q_idx": [1], "bess_idx": []},
            {"buses": list(range(22, 25)), "q_idx": [2], "bess_idx": []},
            {"buses": list(range(25, 33)), "q_idx": [3, 5], "bess_idx": [1]},
        ],
        "pv_s_scale": 0.65,
        "pv_gen_scale": 1.42,
        "svc_q_max": 1.20,
        "bess_p_max": 0.70,
        "bess_q_max": 0.70,
        "bess_e_cap": 2.10,
        "evcs_p_peak": [0.42, 0.48, 0.38],
        "peak_thr_mw": 2.10,
        "loss_scale": 12.0,
        "econ_scale": 3.0,
        "tie_candidates": [],
    },
    69: {
        "id_iber": [5, 23, 44, 57],
        "id_svc": [13],
        "bess_buses": [25, 61],
        "evcs_buses": [26, 45, 64],
        "zones": [
            {"buses": list(range(1, 10)), "q_idx": [0], "bess_idx": []},
            {"buses": list(range(10, 27)), "q_idx": [1, 4, 5], "bess_idx": [0]},
            {"buses": list(range(35, 48)), "q_idx": [2], "bess_idx": []},
            {"buses": list(range(52, 66)), "q_idx": [3, 6], "bess_idx": [1]},
        ],
        "pv_s_scale": 0.65,
        "pv_gen_scale": 1.42,
        "svc_q_max": 1.20,
        "bess_p_max": 0.75,
        "bess_q_max": 0.75,
        "bess_e_cap": 2.25,
        "evcs_p_peak": [0.42, 0.40, 0.52],
        "peak_thr_mw": 1.90,
        "loss_scale": 12.0,
        "econ_scale": 3.0,
        "tie_candidates": [(10, 42, 0.50, 0.50), (12, 20, 0.50, 0.50), (14, 45, 1.00, 0.50), (49, 58, 2.00, 1.00), (26, 64, 1.00, 0.50)],
    },
    118: {
        "id_iber": [33, 50, 53, 68, 74, 97, 107, 111],
        "id_svc": [44, 104],
        "bess_buses": [51, 72, 84, 110],
        "evcs_buses": [35, 52, 73, 76, 112],
        "zones": [
            {"buses": list(range(1, 60)), "q_idx": [0, 1, 2, 8, 10], "bess_idx": [0]},
            {"buses": list(range(62, 99)), "q_idx": [3, 4, 5, 11, 12], "bess_idx": [1, 2]},
            {"buses": list(range(99, 118)), "q_idx": [6, 7, 9, 13], "bess_idx": [3]},
        ],
        "pv_s_scale": 0.65,
        "pv_gen_scale": 2.25,
        "svc_q_max": 2.00,
        "bess_p_max": 1.60,
        "bess_q_max": 1.60,
        "bess_e_cap": 5.00,
        "evcs_p_peak": [1.10, 1.25, 1.35, 1.20, 1.10],
        "peak_thr_mw": 14.20,
        "loss_scale": 3.0,
        "econ_scale": 0.75,
        "tie_candidates": [(28, 45, 0.18, 0.12), (36, 61, 0.20, 0.14), (76, 94, 0.20, 0.14), (107, 112, 0.18, 0.12)],
    },
}


class MultiScaleSmartGridEnv:
    """
    PV + Bi-directional SVG + 4-Quadrant BESS + Pulsed EVCS Smart Distribution Grid (v5).
    Key Rigor Guarantees:
      1. Exact Physical Zero: action=0 -> 0.000 MW & 0.000 MVAr across all devices.
      2. Continuous Multi-Day SoC Carryover + Energy-Neutral Settlement (p_settle = $78/MWh):
         eliminates any myopic "drain initial battery without refilling" free-energy exploit!
      3. Variance-Reduced Potential-Shaped Storage & Peak-Shaving Reward `r_e`:
         subtracts action-independent exogenous load bill and values stored energy changes
         at shoulder replacement value p_val = $78/MWh, giving clean O(1) TD targets while
         requiring long-horizon foresight (gamma_e=0.98) to save night headroom for $22/MWh
         midday solar surplus and preserve afternoon SoC for $152/MWh evening EVCS super-peak!
      4. Exact Zero-Injection Exogenous Cache: cuts pandapower calls in half with 0 approximation!
    """

    def __init__(self, env_name: int = 33, enable_reconfig: bool = True, seed: int = 777):
        assert env_name in FEEDER_CONFIGS, f"Unsupported env_name={env_name}"
        cfg = FEEDER_CONFIGS[env_name]
        self.cfg = cfg
        self.env_name = env_name
        self.enable_reconfig = bool(enable_reconfig)
        self.dt_hours = 0.25
        self.eta = 0.95
        self.p_val_ref = 0.78  # $78/MWh shoulder replacement value for energy-neutral accounting

        load_pu = np.load(str(ROOT_DIR / "load96.npy"))
        gene_pu = np.load(str(ROOT_DIR / "gen96.npy"))

        cwd_backup = os.getcwd()
        os.chdir(str(ROOT_DIR))
        try:
            self.base_env = Env.grid_case(
                env_name,
                load_pu,
                gene_pu,
                cfg["id_iber"],
                cfg["id_svc"],
                enable_pq_curve=True,
                pv_s_scale=cfg["pv_s_scale"],
                pv_generation_scale=cfg["pv_gen_scale"],
                svc_q_scale=cfg["svc_q_max"] / 2.0,
                svc_absorption_ratio=1.0,
            )
        finally:
            os.chdir(cwd_backup)

        self.model = self.base_env.model
        self.n_bus = self.base_env.n_bus
        self.id_iber = list(cfg["id_iber"])
        self.id_svc = list(cfg["id_svc"])
        self.bess_buses = list(cfg["bess_buses"])
        self.evcs_buses = list(cfg["evcs_buses"])
        self.n_iber = len(self.id_iber)
        self.n_svc = len(self.id_svc)
        self.n_bess = len(self.bess_buses)
        self.n_q_act = self.n_iber + self.n_svc + self.n_bess
        self.action_dim = self.n_q_act + self.n_bess
        self.act_q_buses = self.id_iber + self.id_svc + self.bess_buses

        self.bess_p_max_mw = float(cfg["bess_p_max"])
        self.bess_q_max_mvar = float(cfg["bess_q_max"])
        self.bess_e_cap_mwh = float(cfg["bess_e_cap"])
        self.s_bess_max = math.hypot(self.bess_p_max_mw, self.bess_q_max_mvar)

        self.bess_sgen_idx: List[int] = []
        for b in self.bess_buses:
            idx = pp.create_sgen(
                self.model,
                bus=int(b),
                p_mw=0.0,
                q_mvar=0.0,
                name="BESS",
                scaling=1.0,
                in_service=True,
                max_p_mw=self.bess_p_max_mw,
                min_p_mw=-self.bess_p_max_mw,
                max_q_mvar=self.bess_q_max_mvar,
                min_q_mvar=-self.bess_q_max_mvar,
                controllable=True,
            )
            self.bess_sgen_idx.append(int(idx))

        self.evcs_load_idx: List[int] = []
        for b in self.evcs_buses:
            idx = pp.create_load(self.model, bus=int(b), p_mw=0.0, q_mvar=0.0, name="EVCS")
            self.evcs_load_idx.append(int(idx))

        for u, v, r_ohm, x_ohm in cfg["tie_candidates"]:
            pp.create_line_from_parameters(
                self.model,
                from_bus=int(u),
                to_bus=int(v),
                length_km=1.0,
                r_ohm_per_km=float(r_ohm),
                x_ohm_per_km=float(x_ohm),
                c_nf_per_km=0.0,
                max_i_ka=1.0,
                in_service=False,
                name="TIE_SWITCH",
            )

        # Realistic 5-period Duck-Curve Solar-Valley Tariff ($/MWh / 100):
        #   00:00-07:00 Night Off-Peak : 0.56 ($56/MWh - slightly below p_val=0.78, so myopic fills early and wastes solar!)
        #   07:00-10:30 Morning Ramp   : 0.76 ($76/MWh)
        #   10:30-15:00 Solar Valley   : 0.22 ($22/MWh - huge solar surplus incentive!)
        #   15:00-17:30 Pre-Peak Shldr : 0.86 ($86/MWh - slightly above p_val=0.78, tempting myopic to dump BEFORE EV super-peak!)
        #   17:30-22:00 EV Super-Peak  : 1.52 ($152/MWh - evening fast-charging surge!)
        #   22:00-24:00 Late Shoulder  : 0.68 ($68/MWh)
        steps96 = np.arange(96)
        hour = steps96 * 0.25
        tou = np.full(96, 0.68, dtype=np.float32)
        tou[hour < 7.0] = 0.56
        tou[(hour >= 7.0) & (hour < 10.5)] = 0.76
        tou[(hour >= 10.5) & (hour < 15.0)] = 0.22
        tou[(hour >= 15.0) & (hour < 17.5)] = 0.86
        tou[(hour >= 17.5) & (hour < 22.0)] = 1.52
        self.tou_price = tou

        ev_shape = (
            1.00 * np.exp(-0.5 * ((hour - 19.5) / 1.75) ** 2)
            + 0.42 * np.exp(-0.5 * ((hour - 12.5) / 1.40) ** 2)
            + 0.06
        ).astype(np.float32)
        self.ev_shape = ev_shape
        self.evcs_peaks = np.asarray(cfg["evcs_p_peak"], dtype=np.float32)

        self.nominal_in_service = self.model.line["in_service"].values.astype(bool).copy()
        self.n_total_lines = len(self.nominal_in_service)
        self.reconfig_topologies = self._discover_verified_radial_topologies()

        topo_stack = np.stack(self.reconfig_topologies, axis=0)
        self.switchable_line_idxs = np.where(np.any(topo_stack != topo_stack[0:1], axis=0))[0].tolist()
        if not self.switchable_line_idxs:
            self.switchable_line_idxs = [0]
        self.n_sw = len(self.switchable_line_idxs)

        self._exo_zero_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {}
        self.zero_pf_fail_count: int = 0
        self.post_pf_fail_count: int = 0
        self.soc = np.full(self.n_bess, 0.50, dtype=np.float32)
        self.step_n = 0
        self.cur_topo_id = 0
        self.obs_dim = 3 * self.n_bus + self.n_q_act + 3 * self.n_bess + self.n_sw + 4

    def _discover_verified_radial_topologies(self) -> List[np.ndarray]:
        masks = [self.nominal_in_service.copy()]
        if not self.enable_reconfig:
            return masks

        tie_idxs = np.where(~self.nominal_in_service)[0].tolist()
        active_idxs = np.where(self.nominal_in_service)[0].tolist()
        found = []
        self._apply_exogenous_raw(300 * 96 + 78)
        for t_idx in tie_idxs:
            for o_idx in reversed(active_idxs):
                cand = self.nominal_in_service.copy()
                cand[t_idx] = True
                cand[o_idx] = False
                self.model.line["in_service"] = cand
                mg = top.create_nxgraph(self.model, respect_switches=True)
                if mg.number_of_nodes() != self.n_bus or not self._is_connected_tree(mg):
                    continue
                self.model.sgen.loc[:, "q_mvar"] = 0.0
                self.model.sgen.loc[self.bess_sgen_idx, "p_mw"] = 0.0
                if not _safe_runpp(self.model):
                    continue
                vm = self.model.res_bus.vm_pu.values
                v_floor = 0.84 if self.n_bus >= 100 else 0.88
                if np.all(np.isfinite(vm)) and vm.min() > v_floor and vm.max() < 1.12:
                    found.append(cand)
                    break
            if len(found) >= 3:
                break

        self.model.line["in_service"] = self.nominal_in_service.copy()
        return masks + found

    @staticmethod
    def _is_connected_tree(mg) -> bool:
        import networkx as nx
        return nx.is_connected(mg) and mg.number_of_edges() == mg.number_of_nodes() - 1

    def set_topology(self, topo_id: int) -> None:
        tid = int(topo_id) % len(self.reconfig_topologies)
        if tid != self.cur_topo_id or not np.array_equal(self.model.line["in_service"].values, self.reconfig_topologies[tid]):
            self.cur_topo_id = tid
            self.model.line["in_service"] = self.reconfig_topologies[tid].copy()

    def build_all_graph_specs(self, device: torch.device) -> List[GridGraphSpecV3]:
        specs = []
        cur_backup = self.cur_topo_id
        for tid in range(len(self.reconfig_topologies)):
            self.set_topology(tid)
            specs.append(extract_grid_graph_spec_v3(self.model, self.act_q_buses, self.bess_buses, topo_id=tid, device=device))
        self.set_topology(cur_backup)
        return specs

    def _apply_exogenous_raw(self, t_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        max_t = min(len(self.base_env.load_pu), len(self.base_env.gene_pu)) - 1
        t = int(np.clip(t_idx, 0, max_t))
        n_base_loads = len(self.base_env.init_load_p_mw)
        load_p = self.base_env.load_pu[t] * self.base_env.init_load_p_mw
        load_q = self.base_env.load_pu[t] * self.base_env.init_load_q_mvar
        self.model.load.loc[:n_base_loads - 1, "p_mw"] = load_p
        self.model.load.loc[:n_base_loads - 1, "q_mvar"] = load_q

        pv_p = self.base_env._pv_generation_at(t)
        self.model.sgen.loc[self.base_env._idx_iber_sgen, "p_mw"] = pv_p
        self.base_env._update_pv_q_limits_from_p(pv_p)

        slot = t % 96
        ev_p = self.ev_shape[slot] * self.evcs_peaks
        ev_q = ev_p * 0.22
        self.model.load.loc[self.evcs_load_idx, "p_mw"] = ev_p
        self.model.load.loc[self.evcs_load_idx, "q_mvar"] = ev_q

        p_exo = np.zeros(self.n_bus, dtype=np.float32)
        q_exo = np.zeros(self.n_bus, dtype=np.float32)
        load_buses = self.model.load["bus"].values.astype(int)
        np.add.at(p_exo, load_buses, self.model.load["p_mw"].values.astype(np.float32))
        np.add.at(q_exo, load_buses, self.model.load["q_mvar"].values.astype(np.float32))
        np.add.at(p_exo, np.asarray(self.id_iber, dtype=int), -np.asarray(pv_p, dtype=np.float32))

        pv_svc_sgen = self.base_env._idx_iber_sgen + self.base_env._idx_svc_sgen
        q_max_pv_svc = np.asarray(self.model.sgen.loc[pv_svc_sgen, "max_q_mvar"], dtype=np.float32)
        q_max_all = np.concatenate([q_max_pv_svc, np.full(self.n_bess, self.bess_q_max_mvar, dtype=np.float32)])
        return p_exo, q_exo, q_max_all

    def _get_zero_injection_state(self, t_idx: int, topo_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        max_t = min(len(self.base_env.load_pu), len(self.base_env.gene_pu)) - 1
        t = int(np.clip(t_idx, 0, max_t))
        key = (t, int(topo_id))
        if key in self._exo_zero_cache:
            return self._exo_zero_cache[key]

        self.set_topology(topo_id)
        p_exo, q_exo, q_max_all = self._apply_exogenous_raw(t)
        self.model.sgen.loc[:, "q_mvar"] = 0.0
        self.model.sgen.loc[self.bess_sgen_idx, "p_mw"] = 0.0
        ok_zero = _safe_runpp(self.model)
        if not ok_zero:
            self.zero_pf_fail_count += 1
            raise RuntimeError(f"Zero-control reference AC power flow failed to converge at t={t}, topo_id={topo_id}")
        vm_zero = np.asarray(self.model.res_bus.vm_pu, dtype=np.float32).copy()
        p_imp_zero = float(self.model.res_ext_grid.p_mw.sum())
        val = (vm_zero, p_exo, q_exo, q_max_all, p_imp_zero)
        self._exo_zero_cache[key] = val
        return val

    def _build_obs_from_cached(self, slot: int, vm_zero: np.ndarray, p_exo: np.ndarray, q_exo: np.ndarray, q_max_all: np.ndarray) -> np.ndarray:
        angle = 2.0 * math.pi * (slot / 96.0)
        tou_now = self.tou_price[slot]
        # Future 6-hour peak-to-now spread
        win = np.take(self.tou_price, np.arange(slot + 1, slot + 25) % 96)
        tou_future = float(np.max(win) - tou_now)
        time_feat = np.array([math.sin(angle), math.cos(angle), tou_now, tou_future], dtype=np.float32)
        max_dis = np.maximum(0.0, (self.soc - 0.10) * self.bess_e_cap_mwh * self.eta / self.dt_hours).astype(np.float32)
        max_chg = np.maximum(0.0, (0.90 - self.soc) * self.bess_e_cap_mwh / (self.eta * self.dt_hours)).astype(np.float32)
        sw_bits = self.reconfig_topologies[self.cur_topo_id][self.switchable_line_idxs].astype(np.float32)
        return np.concatenate([
            vm_zero,
            p_exo,
            q_exo,
            q_max_all,
            self.soc.astype(np.float32),
            max_dis,
            max_chg,
            sw_bits,
            time_feat,
        ])

    def _target_scheduled_topo(self, slot: int) -> int:
        if not self.enable_reconfig or len(self.reconfig_topologies) < 3:
            return 0
        hour = slot * 0.25
        return 1 if (10.5 <= hour < 15.0) else (2 if (17.5 <= hour < 22.0) else 0)

    def reset(self, day_idx: int = 0, topo_mode: str = "scheduled", fixed_topo_id: int = 0, init_soc: Optional[np.ndarray] = None) -> np.ndarray:
        self.step_n = int(day_idx) * 96
        self.soc = np.full(self.n_bess, 0.50, dtype=np.float32) if init_soc is None else np.asarray(init_soc, dtype=np.float32).copy()
        self.topo_mode = topo_mode
        tid = int(fixed_topo_id) if topo_mode == "fixed" else self._target_scheduled_topo(0)
        self.set_topology(tid)
        vm_zero, p_exo, q_exo, q_max_all, _ = self._get_zero_injection_state(self.step_n, self.cur_topo_id)
        return self._build_obs_from_cached(0, vm_zero, p_exo, q_exo, q_max_all)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool, Dict, np.ndarray, np.ndarray]:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        t = self.step_n
        slot = t % 96
        tid = self.cur_topo_id if getattr(self, "topo_mode", "scheduled") == "fixed" else self._target_scheduled_topo(slot)
        self.set_topology(tid)

        _, _, _, q_max_all, p_imp_zero = self._get_zero_injection_state(t, tid)
        self._apply_exogenous_raw(t)

        n_pv_svc = self.n_iber + self.n_svc
        pv_svc_sgen = self.base_env._idx_iber_sgen + self.base_env._idx_svc_sgen
        q_pv_svc = action[:n_pv_svc] * q_max_all[:n_pv_svc]
        self.model.sgen.loc[pv_svc_sgen, "q_mvar"] = q_pv_svc

        q_bess_req = action[n_pv_svc:self.n_q_act] * self.bess_q_max_mvar
        p_bess_req = action[self.n_q_act:] * self.bess_p_max_mw

        max_dis = np.maximum(0.0, (self.soc - 0.10) * self.bess_e_cap_mwh * self.eta / self.dt_hours)
        max_chg = np.maximum(0.0, (0.90 - self.soc) * self.bess_e_cap_mwh / (self.eta * self.dt_hours))
        p_bess_exec = np.clip(p_bess_req, -max_chg, max_dis)

        q_bess_lim = np.sqrt(np.maximum(0.0, self.s_bess_max ** 2 - p_bess_exec ** 2))
        q_bess_exec = np.clip(q_bess_req, -q_bess_lim, q_bess_lim)

        self.model.sgen.loc[self.bess_sgen_idx, "p_mw"] = p_bess_exec
        self.model.sgen.loc[self.bess_sgen_idx, "q_mvar"] = q_bess_exec

        converged = _safe_runpp(self.model)
        if converged:
            vm_post = np.asarray(self.model.res_bus.vm_pu, dtype=np.float32).copy()
            branch_pl_all = np.nan_to_num(np.asarray(self.model.res_line.pl_mw, dtype=np.float32), nan=0.0).copy()
            viol_over = float(np.maximum(0.0, vm_post - 1.05).sum())
            viol_under = float(np.maximum(0.0, 0.95 - vm_post).sum())
            viol_total = viol_over + viol_under
            n_viol_buses = int((vm_post > 1.05).sum() + (vm_post < 0.95).sum())
            p_loss_mw = float(branch_pl_all.sum())
            grid_import_mw = float(self.model.res_ext_grid.p_mw.sum())
        else:
            self.post_pf_fail_count += 1
            vm_post = np.ones(self.n_bus, dtype=np.float32) * 0.85
            branch_pl_all = np.zeros(self.n_total_lines, dtype=np.float32)
            viol_total = 2.0
            n_viol_buses = self.n_bus
            p_loss_mw = 2.0
            grid_import_mw = float(self.cfg["peak_thr_mw"]) * 1.5

        soc_prev = self.soc.copy()
        delta_soc = np.where(
            p_bess_exec >= 0.0,
            -(p_bess_exec * self.dt_hours) / (self.eta * self.bess_e_cap_mwh),
            -(p_bess_exec * self.dt_hours * self.eta) / self.bess_e_cap_mwh,
        )
        soc_clip_pen = float(np.mean(np.abs(p_bess_req - p_bess_exec)))
        self.soc = np.clip(self.soc + delta_soc.astype(np.float32), 0.10, 0.90)
        delta_e_mwh = float(np.sum(self.soc - soc_prev) * self.bess_e_cap_mwh)  # >0 stored energy increased

        tou = float(self.tou_price[slot])
        peak_thr = float(self.cfg["peak_thr_mw"])
        econ_s = float(self.cfg["econ_scale"])
        loss_s = float(self.cfg["loss_scale"])

        # Energy-neutral step TOU cost ($): raw grid import bill MINUS replacement value of net stored battery energy!
        # Summing over any multi-day window identically settles net ΔE at p_val_ref ($78/MWh) -> ZERO free-energy exploit!
        raw_tou_dollars = tou * grid_import_mw * self.dt_hours * 100.0
        net_tou_dollars = raw_tou_dollars - (self.p_val_ref * delta_e_mwh * 100.0)

        # Baseline-subtracted & undiscounted terminal-inventory-shaped economic reward:
        #   - Subtracts exogenous zero-control import bill: tou * p_imp_zero * dt
        #   - Credits net stored energy change ΔE at reference tariff p_val_ref ($78/MWh)
        bill_saving = tou * (p_imp_zero - grid_import_mw) * self.dt_hours + self.p_val_ref * delta_e_mwh
        peak_pen = 0.85 * (max(0.0, grid_import_mw - peak_thr) ** 2)
        degradation = 0.012 * float(np.sum(np.abs(p_bess_exec))) * self.dt_hours
        r_e = econ_s * (bill_saving - peak_pen - degradation) - 0.05 * soc_clip_pen

        executed_topo_id = tid
        self.step_n += 1
        done_day = (self.step_n % 96) == 0

        next_slot = self.step_n % 96
        next_tid = self.cur_topo_id if getattr(self, "topo_mode", "scheduled") == "fixed" else self._target_scheduled_topo(next_slot)
        self.set_topology(next_tid)
        vm_z_next, p_exo_next, q_exo_next, q_max_next, _ = self._get_zero_injection_state(self.step_n, next_tid)
        next_obs = self._build_obs_from_cached(next_slot, vm_z_next, p_exo_next, q_exo_next, q_max_next)

        rew_vec = np.array([-loss_s * p_loss_mw, -50.0 * viol_total, r_e], dtype=np.float32)
        info = {
            "converged": bool(converged),
            "topo_id": executed_topo_id,
            "p_loss_mw": p_loss_mw,
            "viol_total_pu": viol_total,
            "bus_viol_pct": 100.0 * n_viol_buses / self.n_bus,
            "step_viol": 1.0 if n_viol_buses > 0 else 0.0,
            "tou_cost_dollars": net_tou_dollars,
            "raw_tou_dollars": raw_tou_dollars,
            "grid_import_mw": grid_import_mw,
            "r_e": r_e,
        }
        return next_obs, rew_vec, done_day, info, vm_post, branch_pl_all


# ---------------------------------------------------------------------------
# 3. Differentiable Physical Capability Mapping
# ---------------------------------------------------------------------------

def unpack_state_physical_slices(obs: torch.Tensor, n_bus: int, n_q_act: int, n_bess: int, n_sw: int):
    vm_pre = obs[:, 0:n_bus]
    p_exo = obs[:, n_bus:2 * n_bus]
    q_exo = obs[:, 2 * n_bus:3 * n_bus]
    i0 = 3 * n_bus
    q_max = obs[:, i0:i0 + n_q_act]
    i1 = i0 + n_q_act
    soc = obs[:, i1:i1 + n_bess]
    i2 = i1 + n_bess
    max_dis = obs[:, i2:i2 + n_bess]
    i3 = i2 + n_bess
    max_chg = obs[:, i3:i3 + n_bess]
    i4 = i3 + n_bess
    sw_bits = obs[:, i4:i4 + n_sw]
    time_feat = obs[:, i4 + n_sw:i4 + n_sw + 4]
    return vm_pre, p_exo, q_exo, q_max, soc, max_dis, max_chg, sw_bits, time_feat


def differentiable_physical_actuation(
    obs: torch.Tensor,
    act: torch.Tensor,
    n_bus: int,
    n_iber: int,
    n_svc: int,
    n_bess: int,
    n_sw: int,
    bess_p_max: float,
    bess_q_max: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n_q_act = n_iber + n_svc + n_bess
    _, _, _, q_max, _, max_dis, max_chg, _, _ = unpack_state_physical_slices(obs, n_bus, n_q_act, n_bess, n_sw)
    n_pv_svc = n_iber + n_svc

    q_pv_svc = act[:, :n_pv_svc] * q_max[:, :n_pv_svc]
    p_req = act[:, n_q_act:n_q_act + n_bess] * bess_p_max
    p_clamped = torch.max(torch.min(p_req, max_dis), -max_chg)
    p_bess_exec = p_clamped + 0.12 * (p_req - p_clamped)

    s_bess_sq = bess_p_max * bess_p_max + bess_q_max * bess_q_max
    q_bess_lim = torch.sqrt(torch.clamp(s_bess_sq - p_clamped.pow(2), min=1e-6))
    q_bess_req = act[:, n_pv_svc:n_q_act] * bess_q_max
    q_bess_clamped = torch.max(torch.min(q_bess_req, q_bess_lim), -q_bess_lim)
    q_bess_exec = q_bess_clamped + 0.12 * (q_bess_req - q_bess_clamped)

    q_exec_all = torch.cat([q_pv_svc, q_bess_exec], dim=-1)
    return q_exec_all, p_bess_exec


# ---------------------------------------------------------------------------
# 4. Decentralized Zonal Actors & Strictly Monotonic Node-Edge Graph Critics
# ---------------------------------------------------------------------------

class SimBaBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * expansion)
        self.fc2 = nn.Linear(dim * expansion, dim)
        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.5)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class LocalZoneActor(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 192,
        n_q_local: int = 0,
        n_zone_buses: int = 0,
        boundary_prior_gain: float = 0.0,
    ):
        super().__init__()
        self.n_q_local = int(n_q_local)
        self.n_zone_buses = int(n_zone_buses)
        self.boundary_prior_gain = float(boundary_prior_gain)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.b1 = SimBaBlock(hidden_dim)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, out_dim))
        nn.init.uniform_(self.head[-1].weight, -3e-3, 3e-3)
        nn.init.uniform_(self.head[-1].bias, -3e-3, 3e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.b1(self.in_proj(x)))
        if self.boundary_prior_gain > 0.0 and self.n_q_local > 0 and self.n_zone_buses > 0:
            v_zone = x[:, 0:self.n_zone_buses]
            v_zmax = v_zone.max(dim=1, keepdim=True).values.expand(-1, self.n_q_local)
            v_zmin = v_zone.min(dim=1, keepdim=True).values.expand(-1, self.n_q_local)
            over_b = -self.boundary_prior_gain * F.softplus((v_zmax - 1.045) * 200.0) / 200.0
            under_b = self.boundary_prior_gain * F.softplus((0.955 - v_zmin) * 200.0) / 200.0
            logits = torch.cat([logits[:, :self.n_q_local] + over_b + under_b, logits[:, self.n_q_local:]], dim=-1)
        return torch.tanh(logits)


class DecentralizedZonalPVBESSActorGroup(nn.Module):
    """
    Communication-free decentralized zonal Actor group (v7 clean attribution):
      - By default (`use_sw_bits=False`), omits raw switch-ID bits from local Actors so unseen
        contingency switches never fire untrained dead linear weights at zero-shot test time.
      - By default (`boundary_prior_gain=0.0`), applies ZERO hardcoded Actor Volt-Var reflex so
        voltage safety, line-loss reduction, and BESS arbitrage are 100% driven by Critic gradients.
    """

    def __init__(
        self,
        env: MultiScaleSmartGridEnv,
        hidden_dim: int = 192,
        use_sw_bits: bool = False,
        boundary_prior_gain: float = 0.0,
    ):
        super().__init__()
        N = env.n_bus
        Mq = env.n_q_act
        Mb = env.n_bess
        Nsw = env.n_sw
        self.action_dim = env.action_dim
        self.actors = nn.ModuleList()
        self.out_indices: List[List[int]] = []

        i_qmax = 3 * N
        i_soc = i_qmax + Mq
        i_dis = i_soc + Mb
        i_chg = i_dis + Mb
        i_sw = i_chg + Mb
        i_time = i_sw + Nsw

        line_u = env.model.line["from_bus"].values.astype(int)
        line_v = env.model.line["to_bus"].values.astype(int)

        for z_idx, zcfg in enumerate(env.cfg["zones"]):
            buses = zcfg["buses"]
            bus_set = set(buses)
            q_idx = zcfg["q_idx"]
            b_idx = zcfg["bess_idx"]
            sw_part: List[int] = []
            if use_sw_bits:
                local_sw_offsets = [
                    k for k, l_id in enumerate(env.switchable_line_idxs)
                    if (int(line_u[l_id]) in bus_set) or (int(line_v[l_id]) in bus_set)
                ]
                sw_part = [i_sw + k for k in local_sw_offsets]
            obs_cols = (
                [b for b in buses]
                + [N + b for b in buses]
                + [2 * N + b for b in buses]
                + [i_qmax + qi for qi in q_idx]
                + [i_soc + bi for bi in b_idx]
                + [i_dis + bi for bi in b_idx]
                + [i_chg + bi for bi in b_idx]
                + sw_part
                + [i_time, i_time + 1, i_time + 2, i_time + 3]
            )
            act_cols = list(q_idx) + [Mq + bi for bi in b_idx]
            self.register_buffer(f"obs_cols_{z_idx}", torch.tensor(obs_cols, dtype=torch.long))
            self.out_indices.append(act_cols)
            self.actors.append(
                LocalZoneActor(
                    len(obs_cols),
                    len(act_cols),
                    hidden_dim=hidden_dim,
                    n_q_local=len(q_idx),
                    n_zone_buses=len(buses),
                    boundary_prior_gain=boundary_prior_gain,
                )
            )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        squeeze = obs.dim() == 1
        if squeeze:
            obs = obs.unsqueeze(0)
        B = obs.size(0)
        act = obs.new_zeros((B, self.action_dim))
        for z_idx, actor in enumerate(self.actors):
            cols = getattr(self, f"obs_cols_{z_idx}")
            act[:, self.out_indices[z_idx]] = actor(obs.index_select(1, cols))
        return act.squeeze(0) if squeeze else act


class ElectricFlowGraphLayerV3(nn.Module):
    def __init__(self, hidden_dim: int = 128, edge_dim: int = 4, num_heads: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm_local = nn.LayerNorm(hidden_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.norm_attn = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.imp_bias_proj = nn.Linear(3, num_heads)
        self.ffn = SimBaBlock(hidden_dim, expansion=2)

    def forward(self, h: torch.Tensor, spec: GridGraphSpecV3) -> torch.Tensor:
        B, N, D = h.shape
        if spec.edge_index.numel() > 0:
            src, dst = spec.edge_index[0], spec.edge_index[1]
            hn = self.norm_local(h)
            e_attr = spec.edge_attr.unsqueeze(0).expand(B, -1, -1)
            msg = self.edge_mlp(torch.cat([hn[:, dst, :], hn[:, src, :] - hn[:, dst, :], e_attr], dim=-1))
            agg = torch.zeros_like(h)
            agg.index_add_(1, dst, msg)
            deg = torch.bincount(dst, minlength=N).clamp_min(1).to(h.dtype).view(1, N, 1)
            h = h + agg / deg

        ha = self.norm_attn(h)
        q, k, v = self.qkv(ha).view(B, N, 3, self.num_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        pair_imp = torch.stack([spec.z_reactance, spec.z_resistance, spec.z_reactance * spec.z_resistance], dim=-1)
        imp_bias = self.imp_bias_proj(pair_imp).permute(2, 0, 1).unsqueeze(0)
        attn = F.softmax(logits + imp_bias, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        h = h + self.proj(out)
        return self.ffn(h)


class PhyGTDualCriticsV3(nn.Module):
    """
    Strictly Monotonic Surrogate-Composed Node-Edge Physics-Graph Dual Critics:
      - Node Head predicts V_hat(G_t, a) (supervised on replay `vm_post`);
        Q_v^PhyGT = -50 * sum_i [softplus_500(V_hat_i - 1.0465) + softplus_500(0.9535 - V_hat_i)]
        -> Strictly monotonic outside [0.9535, 1.0465], identically ~0 gradient in safe interior!
      - Edge Head predicts l_hat_e(G_t, a) >= 0 (supervised on replay `branch_pl_mw`);
        Q_p^PhyGT = -loss_scale * sum_{e in E_t} l_hat_e(G_t, a)
        -> Exact additive branch Joule physics over active edges E_t!
    """

    def __init__(self, env: MultiScaleSmartGridEnv, hidden_dim: int = 128, num_layers: int = 2, num_heads: int = 4):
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
        vm_pre, p_exo, q_exo, _, _, _, _, _, _ = unpack_state_physical_slices(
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

        dv_lin = torch.matmul(dp_bus, spec.z_r_raw_pu) + torch.matmul(dq_bus, spec.z_x_raw_pu)
        v_lin_est = vm_pre + dv_lin

        slack_d = spec.slack_dist.T.expand(B, N)
        node_x = torch.stack(
            [
                (vm_pre - 1.0) * 10.0,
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
        branch_pl_hat = F.softplus(self.edge_loss_head(edge_in) - 2.5) * 0.05 * r_scale  # (B, E_u, 1) MW >= 0
        qp = -self.loss_scale * branch_pl_hat.sum(dim=1)

        return qv, qp, v_hat_pu, branch_pl_hat.squeeze(-1)


class FlatSimBaDualCriticsV3(nn.Module):
    def __init__(self, env: MultiScaleSmartGridEnv, hidden_dim: int = 256, twin: bool = False):
        super().__init__()
        self.n_bus = env.n_bus
        self.n_iber = env.n_iber
        self.n_svc = env.n_svc
        self.n_bess = env.n_bess
        self.n_q_act = env.n_q_act
        self.n_sw = env.n_sw
        self.bess_p_max = env.bess_p_max_mw
        self.bess_q_max = env.bess_q_max_mvar
        self.twin = twin
        in_dim = env.obs_dim + env.action_dim + env.n_q_act + env.n_bess

        def _make_net():
            return nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                SimBaBlock(hidden_dim),
                SimBaBlock(hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )

        self.qv1 = _make_net()
        self.qp1 = _make_net()
        if twin:
            self.qv2 = _make_net()
            self.qp2 = _make_net()

    def _feat(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        q_exec, p_exec = differentiable_physical_actuation(
            obs, act, self.n_bus, self.n_iber, self.n_svc, self.n_bess, self.n_sw, self.bess_p_max, self.bess_q_max
        )
        return torch.cat([obs, act, q_exec, p_exec], dim=-1)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = self._feat(obs, act)
        if self.twin:
            return self.qv1(x), self.qv2(x), self.qp1(x), self.qp2(x)
        return self.qv1(x), self.qp1(x)


class CausalTemporalEnergyCriticV3(nn.Module):
    def __init__(self, env: MultiScaleSmartGridEnv, hidden_dim: int = 192, causal_mask: bool = True):
        super().__init__()
        self.n_bus = env.n_bus
        self.n_iber = env.n_iber
        self.n_svc = env.n_svc
        self.n_bess = env.n_bess
        self.n_q_act = env.n_q_act
        self.n_sw = env.n_sw
        self.bess_p_max = env.bess_p_max_mw
        self.bess_q_max = env.bess_q_max_mvar
        self.causal_mask = causal_mask

        macro_dim = 4 + 3 * env.n_bess + 4
        act_in_dim = env.n_bess if causal_mask else (env.n_q_act + env.n_bess)
        in_dim = macro_dim + act_in_dim

        def _make():
            return nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                SimBaBlock(hidden_dim),
                SimBaBlock(hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )

        self.q1 = _make()
        self.q2 = _make()

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        vm_pre, p_exo, q_exo, _, soc, max_dis, max_chg, _, time_feat = unpack_state_physical_slices(
            obs, self.n_bus, self.n_q_act, self.n_bess, self.n_sw
        )
        q_exec, p_exec = differentiable_physical_actuation(
            obs, act, self.n_bus, self.n_iber, self.n_svc, self.n_bess, self.n_sw, self.bess_p_max, self.bess_q_max
        )
        tot_p = p_exo.sum(dim=1, keepdim=True) / max(float(self.n_bus) * 0.1, 1.0)
        tot_q = q_exo.sum(dim=1, keepdim=True) / max(float(self.n_bus) * 0.1, 1.0)
        vmin = (vm_pre.min(dim=1, keepdim=True).values - 1.0) * 10.0
        vmax = (vm_pre.max(dim=1, keepdim=True).values - 1.0) * 10.0
        act_feat = p_exec if self.causal_mask else torch.cat([q_exec, p_exec], dim=-1)
        x = torch.cat([tot_p, tot_q, vmin, vmax, soc, max_dis, max_chg, time_feat, act_feat], dim=-1)
        return self.q1(x), self.q2(x)


def lexicographic_3tier_projection(
    g_v: torch.Tensor,
    g_p: torch.Tensor,
    g_e: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    gv_norm_sq = g_v.pow(2).sum(dim=-1, keepdim=True)
    has_v = (gv_norm_sq > eps).to(g_v.dtype)

    dot_pv = (g_p * g_v).sum(dim=-1, keepdim=True)
    gp_proj = g_p - has_v * (torch.clamp(dot_pv, max=0.0) / (gv_norm_sq + eps)) * g_v

    dot_ev = (g_e * g_v).sum(dim=-1, keepdim=True)
    ge_proj = g_e - has_v * (torch.clamp(dot_ev, max=0.0) / (gv_norm_sq + eps)) * g_v

    return g_v + gp_proj + ge_proj


class PhysicalZeroPolicy(nn.Module):
    def __init__(self, action_dim: int):
        super().__init__()
        self.action_dim = action_dim

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 1:
            return obs.new_zeros(self.action_dim)
        return obs.new_zeros((obs.size(0), self.action_dim))


class RuleDroopTOUPolicy(nn.Module):
    def __init__(self, env: MultiScaleSmartGridEnv):
        super().__init__()
        self.n_bus = env.n_bus
        self.n_q_act = env.n_q_act
        self.n_bess = env.n_bess
        self.n_sw = env.n_sw
        self.action_dim = env.action_dim
        self.register_buffer("q_buses", torch.tensor(env.act_q_buses, dtype=torch.long))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        squeeze = obs.dim() == 1
        if squeeze:
            obs = obs.unsqueeze(0)
        B = obs.size(0)
        vm_pre, _, _, _, _, _, _, _, time_feat = unpack_state_physical_slices(
            obs, self.n_bus, self.n_q_act, self.n_bess, self.n_sw
        )
        v_loc = vm_pre.index_select(1, self.q_buses)
        q_high = -0.65 * torch.clamp((v_loc - 1.020) / 0.035, min=0.0, max=1.0)
        q_low = 0.65 * torch.clamp((0.980 - v_loc) / 0.035, min=0.0, max=1.0)
        a_q = q_low + q_high

        tou_now = time_feat[:, 2:3]
        p_cmd = torch.where(
            tou_now < 0.35,
            torch.full_like(tou_now, -0.65),
            torch.where(tou_now > 1.20, torch.full_like(tou_now, 0.70), torch.zeros_like(tou_now)),
        )
        a_p = p_cmd.expand(B, self.n_bess)
        out = torch.cat([a_q, a_p], dim=-1)
        return out.squeeze(0) if squeeze else out
