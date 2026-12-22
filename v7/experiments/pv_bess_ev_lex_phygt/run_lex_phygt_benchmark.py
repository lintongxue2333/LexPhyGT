"""
Multi-Feeder Benchmark Runner for Lex-PhyGT-3C on Smart Grid PV-SVG-BESS-EVCS (v5)
==================================================================================
Evaluates across IEEE 33-bus, IEEE 69-bus, and IEEE 118-bus systems under continuous
multi-day operation (continuous SoC carryover + exact energy-neutral TOU accounting):
  Non-Learning References:
    1. physical_zero      : Verified exact 0 MW / 0 MVAr across all PV, SVG, BESS
    2. rule_droop_tou     : IEEE 1547 Local Volt-Var Droop + Solar-Valley/Peak TOU BESS
  Controlled Learning Methods (5 Paired Seeds 0..4, Identical Zonal CTDE Actors):
    3. myopic_mlp_3c      : Single-period 3-critic (gamma_v=gamma_p=gamma_e=0, TSTE extension)
    4. full_td_mlp_3c     : Multi-horizon MATD3 3-critic (gamma_v=gamma_p=gamma_e=0.98)
    5. lex_mlp_3c         : Flat SimBa-MLP Dual Critics + Causal Q_e + 3-Tier Lexicographic Proj
                            (Strict isolation of Node-Edge Graph Critic vs. Flat MLP Critic!)
    6. naivesum_phygt_3c  : PhyGT Graph Critics + Unmasked Q_e + Linear Sum (no LexProj/Causal)
    7. lex_phygt_3c       : Proposed Hybrid-Horizon Node-Edge Physics-Graph Lexicographic 3-Critic
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Dict, List, Tuple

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
    FlatSimBaDualCriticsV3,
    MultiScaleSmartGridEnv,
    PhyGTDualCriticsV3,
    PhysicalZeroPolicy,
    RuleDroopTOUPolicy,
    lexicographic_3tier_projection,
)

OUT_ROOT = THIS_DIR / "runs_v7_clean"
# Continuous multi-day evaluation blocks (continuous SoC across consecutive days!)
VAL_BLOCKS = [(245, 4)]             # 4 continuous days = 384 steps
TEST_BLOCKS = [(290, 4), (325, 4)]  # 2 x 4 continuous days = 8 days = 768 steps

ALGORITHMS = [
    "myopic_mlp_3c",
    "full_td_mlp_3c",
    "lex_mlp_3c",
    "naivesum_phygt_3c",
    "lex_phygt_3c",
]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ReplayBufferV5:
    def __init__(self, obs_dim: int, act_dim: int, n_bus: int, n_lines: int, capacity: int = 25000):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 3), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.vm_post = np.zeros((capacity, n_bus), dtype=np.float32)
        self.branch_pl = np.zeros((capacity, n_lines), dtype=np.float32)
        self.topo_id = np.zeros((capacity,), dtype=np.int64)
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

    def add(self, obs, act, rew, next_obs, done_rollout: bool, vm_post, branch_pl, topo_id: int) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = rew
        self.next_obs[i] = next_obs
        self.done[i, 0] = 1.0 if done_rollout else 0.0
        self.vm_post[i] = vm_post
        self.branch_pl[i] = branch_pl
        self.topo_id[i] = int(topo_id)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[idx], device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], device=device),
            "act": torch.as_tensor(self.act[idx], device=device),
            "rew": torch.as_tensor(self.rew[idx], device=device),
            "done": torch.as_tensor(self.done[idx], device=device),
            "vm_post": torch.as_tensor(self.vm_post[idx], device=device),
            "branch_pl": torch.as_tensor(self.branch_pl[idx], device=device),
            "topo_id_np": self.topo_id[idx],
        }


def evaluate_policy_v5(
    policy: nn.Module,
    env: MultiScaleSmartGridEnv,
    blocks: List[Tuple[int, int]],
    device: torch.device,
    topo_mode: str = "scheduled",
    fixed_topo_id: int = 0,
) -> Dict[str, float]:
    """Evaluate across continuous multi-day blocks with continuous SoC carryover!"""
    policy.eval()
    tot_ploss_mwh = 0.0
    tot_viol_pu = 0.0
    tot_bus_viol_pct = 0.0
    tot_step_viol = 0.0
    tot_tou_usd = 0.0
    tot_raw_tou_usd = 0.0
    tot_obj = 0.0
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
                tot_viol_pu += info["viol_total_pu"]
                tot_bus_viol_pct += info["bus_viol_pct"]
                tot_step_viol += info["step_viol"]
                tot_tou_usd += info["tou_cost_dollars"]
                tot_raw_tou_usd += info["raw_tou_dollars"]
                tot_obj += float(rew_vec[0] + rew_vec[1] + rew_vec[2])
                max_peak_mw = max(max_peak_mw, info["grid_import_mw"])
            end_socs.append(float(np.mean(env.soc)))

    policy.train()
    n_d = float(total_days)
    return {
        "daily_total_obj": tot_obj / n_d,
        "viol_step_pct": 100.0 * tot_step_viol / total_steps,
        "bus_viol_pct": tot_bus_viol_pct / total_steps,
        "daily_viol_pu": tot_viol_pu / n_d,
        "daily_ploss_mwh": tot_ploss_mwh / n_d,
        "daily_tou_bill_usd": tot_tou_usd / n_d,
        "daily_inv_adj_tou_usd": tot_tou_usd / n_d,
        "daily_raw_tou_usd": tot_raw_tou_usd / n_d,
        "terminal_soc_mean": float(np.mean(end_socs)),
        "peak_import_mw": max_peak_mw,
    }


def train_single_run(
    feeder: int,
    alg: str,
    seed: int,
    episodes: int = 24,  # 24 continuous 2-day rollouts = 48 days = 4,608 steps!
    eval_every: int = 6,
    enable_reconfig: bool = True,
) -> Dict:
    assert alg in ALGORITHMS, f"Unknown alg={alg}"
    scen_tag = f"ieee{feeder}_{'reconfig' if enable_reconfig else 'static'}"
    run_dir = OUT_ROOT / scen_tag / "checkpoints" / f"{alg}_seed{seed}"
    summary_path = run_dir / "train_summary.json"
    if summary_path.exists():
        print(f"[reuse] {scen_tag} | {alg} | seed={seed}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    set_all_seeds(seed)
    env = MultiScaleSmartGridEnv(env_name=feeder, enable_reconfig=enable_reconfig, seed=seed)
    val_env = MultiScaleSmartGridEnv(env_name=feeder, enable_reconfig=enable_reconfig, seed=seed + 1000)
    specs = env.build_all_graph_specs(device)
    n_train_topos = min(3, len(specs))

    set_all_seeds(seed)
    actor = DecentralizedZonalPVBESSActorGroup(env, hidden_dim=192).to(device)
    actor_targ = copy.deepcopy(actor).requires_grad_(False)
    actor_opt = optim.Adam(actor.parameters(), lr=2.5e-4)

    use_graph = alg in ("naivesum_phygt_3c", "lex_phygt_3c")
    use_causal = alg in ("lex_mlp_3c", "lex_phygt_3c")
    use_lex = alg in ("lex_mlp_3c", "lex_phygt_3c")
    gamma_ac = 0.98 if alg == "full_td_mlp_3c" else 0.0
    gamma_e = 0.0 if alg == "myopic_mlp_3c" else 0.98

    if use_graph:
        ac_critic = PhyGTDualCriticsV3(env, hidden_dim=128, num_layers=2, num_heads=4).to(device)
        ac_targ = None
    else:
        ac_critic = FlatSimBaDualCriticsV3(env, hidden_dim=256, twin=(gamma_ac > 0.0)).to(device)
        ac_targ = copy.deepcopy(ac_critic).requires_grad_(False) if gamma_ac > 0.0 else None

    qe = CausalTemporalEnergyCriticV3(env, hidden_dim=192, causal_mask=use_causal).to(device)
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
    tau = 0.015
    step_count = 0
    v_hat_rmses = []
    pl_edge_maes = []
    val_history = []

    set_all_seeds(seed + 5000)
    for ep in range(1, episodes + 1):
        day_idx = ((ep - 1) * 11 + seed * 5) % 235
        init_soc = np.random.uniform(0.25, 0.75, size=env.n_bess).astype(np.float32)
        # 75% scheduled intraday reconfiguration + 25% balanced cycles across known Topos {0,1,2} (Topo 3 strictly unseen!):
        if enable_reconfig and (ep % 4 == 0):
            known_tid = ((ep // 4 - 1) + seed) % n_train_topos
            obs = env.reset(day_idx=day_idx, topo_mode="fixed", fixed_topo_id=known_tid, init_soc=init_soc)
        else:
            obs = env.reset(day_idx=day_idx, topo_mode="scheduled", init_soc=init_soc)

        noise_std = max(0.04, 0.16 * (1.0 - 0.75 * (ep - 1) / max(episodes - 1, 1)))
        # Continuous 2-day (192-step) horizon so temporal critic learns cross-midnight SoC continuity!
        for step_in_ep in range(192):
            step_count += 1
            if step_count <= warmup_steps:
                act = np.random.uniform(-0.75, 0.75, size=env.action_dim).astype(np.float32)
            else:
                with torch.no_grad():
                    a0 = actor(torch.as_tensor(obs, dtype=torch.float32, device=device)).cpu().numpy()
                act = np.clip(a0 + np.random.normal(0.0, noise_std, size=env.action_dim), -1.0, 1.0).astype(np.float32)

            next_obs, rew_vec, _, info, vm_post, branch_pl = env.step(act)
            # Continuous infinite-horizon grid operation -> bootstrap across rollout boundary (done=False)!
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
                        if gamma_e > 0.0:
                            ne1, ne2 = qe_targ(batch["next_obs"], na)
                            tgt_e = r_e + gamma_e * not_done * torch.minimum(ne1, ne2)
                        else:
                            tgt_e = r_e

                    qe1, qe2 = qe(batch["obs"], batch["act"])
                    loss_qe = F.smooth_l1_loss(qe1, tgt_e) + F.smooth_l1_loss(qe2, tgt_e)

                    if use_graph:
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
                        if gamma_ac > 0.0:
                            with torch.no_grad():
                                nv1, nv2, np1, np2 = ac_targ(batch["next_obs"], na)
                                tgt_v = r_v + gamma_ac * not_done * torch.minimum(nv1, nv2)
                                tgt_p = r_p + gamma_ac * not_done * torch.minimum(np1, np2)
                            qv1, qv2, qp1, qp2 = ac_critic(batch["obs"], batch["act"])
                            loss_ac = (
                                F.smooth_l1_loss(qv1, tgt_v)
                                + F.smooth_l1_loss(qv2, tgt_v)
                                + F.smooth_l1_loss(qp1, tgt_p)
                                + F.smooth_l1_loss(qp2, tgt_p)
                            )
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

                        if use_graph:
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
                            if gamma_ac > 0.0:
                                qv_raw, _, qp_raw, _ = ac_critic(batch["obs"], a_leaf)
                                # FullTD bootstraps stationary voltage/loss penalty -> scale by (1-gamma_ac)
                                qv_all = (1.0 - gamma_ac) * qv_raw
                                qp_all = (1.0 - gamma_ac) * qp_raw
                            else:
                                qv_all, qp_all = ac_critic(batch["obs"], a_leaf)

                        # Exact Bellman shadow price: dQ_e/da_P is already O(1) marginal stored energy value!
                        if use_lex:
                            g_v = torch.autograd.grad((2.5 * qv_all).sum(), a_leaf, retain_graph=True)[0]
                            g_p = torch.autograd.grad(qp_all.sum(), a_leaf, retain_graph=True)[0]
                            g_e = torch.autograd.grad((1.15 * qe_l).sum(), a_leaf)[0]
                            g_tot = lexicographic_3tier_projection(g_v, g_p, g_e) / float(batch_size)
                        else:
                            obj_sum = (qv_all + qp_all + 1.15 * qe_l).mean()
                            g_tot = torch.autograd.grad(obj_sum, a_leaf)[0]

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
                            if ac_targ is not None:
                                for tp, lp in zip(ac_targ.parameters(), ac_critic.parameters()):
                                    tp.data.mul_(1.0 - tau).add_(lp.data, alpha=tau)

        if ep % eval_every == 0 or ep == episodes:
            vm = evaluate_policy_v5(actor, val_env, VAL_BLOCKS, device, topo_mode="scheduled")
            vm["episode"] = ep
            vm["v_hat_rmse_pu"] = float(np.mean(v_hat_rmses[-200:])) if v_hat_rmses else None
            vm["pl_edge_mae_kw"] = float(np.mean(pl_edge_maes[-200:]) * 1000.0) if pl_edge_maes else None
            val_history.append(vm)
            torch.save(
                {
                    "actor_state_dict": actor.state_dict(),
                    "ac_critic_state_dict": ac_critic.state_dict() if use_graph else None,
                    "episode": ep,
                    "val_metrics": vm,
                },
                run_dir / f"ckpt_ep{ep}.pt",
            )
            print(
                f"[IEEE-{feeder:3d} | {alg:18s} | s={seed} | ep={ep:2d}] "
                f"Val StepViol={vm['viol_step_pct']:5.2f}% | Ploss={vm['daily_ploss_mwh']:.3f} MWh | "
                f"NetTOU=${vm['daily_tou_bill_usd']:.1f} | Peak={vm['peak_import_mw']:.2f} MW | Obj={vm['daily_total_obj']:.2f}"
                + (f" | Vhat={vm['v_hat_rmse_pu']*1e3:.2f}m-pu, PlMAE={vm['pl_edge_mae_kw']:.1f}kW" if vm["v_hat_rmse_pu"] is not None else ""),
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

    test_eval = {}
    for label, ep_sel in [("best_val", best_ep), ("final_ep", episodes)]:
        ck = torch.load(run_dir / f"ckpt_ep{ep_sel}.pt", map_location=device, weights_only=False)
        actor.load_state_dict(ck["actor_state_dict"], strict=True)
        sched_res = evaluate_policy_v5(actor, val_env, TEST_BLOCKS, device, topo_mode="scheduled")
        unseen_tid = len(specs) - 1
        unseen_res = evaluate_policy_v5(actor, val_env, TEST_BLOCKS, device, topo_mode="fixed", fixed_topo_id=unseen_tid)
        test_eval[label] = {
            "selected_episode": ep_sel,
            "scheduled_smartgrid": sched_res,
            "unseen_contingency_topo": unseen_res,
        }

    out = {
        "feeder": feeder,
        "enable_reconfig": enable_reconfig,
        "alg": alg,
        "seed": seed,
        "actor_params": n_actor_params,
        "ac_critic_params": n_ac_critic_params,
        "critic_params": n_critic_params,
        "best_val_episode": best_ep,
        "v_hat_rmse_pu_final": float(np.mean(v_hat_rmses[-200:])) if v_hat_rmses else None,
        "pl_edge_mae_kw_final": float(np.mean(pl_edge_maes[-200:]) * 1000.0) if pl_edge_maes else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "val_history": val_history,
        "test_eval": test_eval,
    }
    summary_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def compute_feeder_references(feeder: int, enable_reconfig: bool) -> Dict:
    device = torch.device("cpu")
    env = MultiScaleSmartGridEnv(env_name=feeder, enable_reconfig=enable_reconfig, seed=999)
    unseen_tid = len(env.reconfig_topologies) - 1
    p_zero = PhysicalZeroPolicy(env.action_dim).to(device)
    p_rule = RuleDroopTOUPolicy(env).to(device)
    return {
        "n_bus": env.n_bus,
        "n_topologies": len(env.reconfig_topologies),
        "action_dim": env.action_dim,
        "physical_zero": {
            "scheduled_smartgrid": evaluate_policy_v5(p_zero, env, TEST_BLOCKS, device, topo_mode="scheduled"),
            "unseen_contingency_topo": evaluate_policy_v5(p_zero, env, TEST_BLOCKS, device, topo_mode="fixed", fixed_topo_id=unseen_tid),
        },
        "rule_droop_tou": {
            "scheduled_smartgrid": evaluate_policy_v5(p_rule, env, TEST_BLOCKS, device, topo_mode="scheduled"),
            "unseen_contingency_topo": evaluate_policy_v5(p_rule, env, TEST_BLOCKS, device, topo_mode="fixed", fixed_topo_id=unseen_tid),
        },
    }


def summarize_feeder(feeder: int, algs: List[str], seeds: List[int], enable_reconfig: bool) -> Dict:
    scen_tag = f"ieee{feeder}_{'reconfig' if enable_reconfig else 'static'}"
    refs = compute_feeder_references(feeder, enable_reconfig)
    alg_out = {}

    def _agg(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "per_seed": [float(x) for x in arr]}

    for alg in algs:
        rows = []
        for s in seeds:
            p = OUT_ROOT / scen_tag / "checkpoints" / f"{alg}_seed{s}" / "train_summary.json"
            rows.append(json.loads(p.read_text(encoding="utf-8")))

        agg_rules = {}
        for rlabel in ["best_val", "final_ep"]:
            agg_modes = {}
            for mkey in ["scheduled_smartgrid", "unseen_contingency_topo"]:
                m_keys = list(rows[0]["test_eval"][rlabel][mkey].keys())
                agg_modes[mkey] = {k: _agg([r["test_eval"][rlabel][mkey][k] for r in rows]) for k in m_keys}
            agg_rules[rlabel] = agg_modes

        v_rmses = [r["v_hat_rmse_pu_final"] for r in rows if r["v_hat_rmse_pu_final"] is not None]
        pl_maes = [r.get("pl_edge_mae_kw_final") for r in rows if r.get("pl_edge_mae_kw_final") is not None]
        alg_out[alg] = {
            "actor_params": rows[0]["actor_params"],
            "critic_params": rows[0]["critic_params"],
            "v_hat_rmse_milli_pu": float(np.mean(v_rmses) * 1e3) if v_rmses else None,
            "pl_edge_mae_kw": float(np.mean(pl_maes)) if pl_maes else None,
            "aggregate": agg_rules,
            "seeds": rows,
        }

    return {"feeder": feeder, "scenario_tag": scen_tag, "references": refs, "algorithms": alg_out}


def launch_batch(
    feeders: List[int],
    algs: List[str],
    seeds: List[int],
    episodes: int,
    eval_every: int,
    enable_reconfig: bool,
    gpus: List[int],
    max_workers: int,
) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_dir = OUT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    pending: List[Tuple[int, str, int]] = []
    for f in feeders:
        scen_tag = f"ieee{f}_{'reconfig' if enable_reconfig else 'static'}"
        for s in seeds:
            for a in algs:
                sp = OUT_ROOT / scen_tag / "checkpoints" / f"{a}_seed{s}" / "train_summary.json"
                if sp.exists():
                    print(f"[batch] Already done: {scen_tag} {a} s={s}")
                else:
                    pending.append((f, a, s))

    py_exe = sys.executable
    script_file = str(Path(__file__).resolve())

    def _worker(idx: int, f: int, a: str, s: int):
        gpu_id = gpus[idx % len(gpus)]
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env_vars["OMP_NUM_THREADS"] = "1"
        env_vars["MKL_NUM_THREADS"] = "1"
        env_vars["PYTHONUNBUFFERED"] = "1"
        lfile = log_dir / f"ieee{f}_{a}_seed{s}.log"
        cmd = [
            py_exe, "-u", script_file,
            "--mode", "train-single",
            "--feeder", str(f),
            "--alg", a,
            "--seed", str(s),
            "--episodes", str(episodes),
            "--eval-every", str(eval_every),
        ]
        if not enable_reconfig:
            cmd.append("--no-reconfig")
        for attempt in range(3):
            with lfile.open("w", encoding="utf-8") as lf:
                res = subprocess.run(cmd, cwd=str(ROOT_DIR), env=env_vars, stdout=lf, stderr=subprocess.STDOUT, text=True)
            if res.returncode == 0:
                return f"IEEE-{f} | {a}_seed{s} (GPU {gpu_id}) OK"
            time.sleep(2.0 * (attempt + 1))
        tail = lfile.read_text(encoding="utf-8")[-2000:]
        raise RuntimeError(f"Failed IEEE-{f} {a} s={s}:\n{tail}")

    if pending:
        print(f"[batch] Launching {len(pending)} jobs across GPUs {gpus} (max_workers={max_workers})...", flush=True)
        with ThreadPoolExecutor(max_workers=min(max_workers, len(pending))) as pool:
            futs = [pool.submit(_worker, i, f, a, s) for i, (f, a, s) in enumerate(pending)]
            for fut in as_completed(futs):
                print("  ->", fut.result(), flush=True)

    out_json = OUT_ROOT / "lex_phygt_3feeder_results.json"
    all_res = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    for f in feeders:
        scen_tag = f"ieee{f}_{'reconfig' if enable_reconfig else 'static'}"
        print(f"[summarize] Computing references & aggregating {scen_tag}...", flush=True)
        all_res[scen_tag] = summarize_feeder(f, algs, seeds, enable_reconfig)
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"[done] Saved results to {out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train-single", "run-batch"], default="run-batch")
    ap.add_argument("--feeder", type=int, default=33)
    ap.add_argument("--feeders", nargs="+", type=int, default=[33, 69, 118])
    ap.add_argument("--alg", default="lex_phygt_3c")
    ap.add_argument("--algs", nargs="+", default=ALGORITHMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--eval-every", type=int, default=6)
    ap.add_argument("--no-reconfig", action="store_true")
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--max-workers", type=int, default=8)
    args = ap.parse_args()

    enable_reconfig = not args.no_reconfig
    if args.mode == "train-single":
        train_single_run(args.feeder, args.alg, args.seed, args.episodes, args.eval_every, enable_reconfig)
    else:
        launch_batch(args.feeders, args.algs, args.seeds, args.episodes, args.eval_every, enable_reconfig, args.gpus, args.max_workers)


if __name__ == "__main__":
    main()
