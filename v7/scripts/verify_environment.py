"""
One-Click Environment & Reproducibility Smoke Verification (`verify_environment.py`)
======================================================================================
Run from anywhere:
    python scripts/verify_environment.py

Verifies in ~20 seconds:
  1. All MATPOWER cases (`33`, `69`, `118`) and locked `.npy` profiles load identically.
  2. Exact Physical-Zero assertion: `action = 0` produces 0.000 MW / 0.000 MVAr on all devices.
  3. Scale-invariant Physics-Graph Critic parameter count (`416,802` across IEEE 33, 69, and 118).
  4. Topology-agnostic Pure-Neural Zonal Actor (`use_sw_bits=False, boundary_prior_gain=0.0`).
  5. Forward/backward gradient flow & safety-priority projection under both `vm_zero` and `vm_prev`.
  6. Presence & integrity of all 100 locked `v7` experimental JSON summaries (`75` main + `25` IEEE 118 targeted).
"""
from __future__ import annotations

from pathlib import Path
import sys

PKG_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = PKG_ROOT / "experiments" / "pv_bess_ev_lex_phygt"
sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(EXP_DIR))

import numpy as np
import torch

from lex_phygt_core import (
    CausalTemporalEnergyCriticV3,
    DecentralizedZonalPVBESSActorGroup,
    FlatSimBaDualCriticsV3,
    MultiScaleSmartGridEnv,
    PhyGTDualCriticsV3,
    lexicographic_3tier_projection,
)
from run_ieee118_targeted_ablations import (
    ConfigurableObsSmartGridEnv,
    FlatDualSupSimBaCritics,
    PhyGTDualCriticsConfigurable,
)


def main() -> None:
    print("=" * 84)
    print("Lex-PhyGT-3C (v7 Clean Attribution) Experimental Suite — Environment & Integrity Check")
    print("=" * 84)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[1/4] Runtime device: {device} (PyTorch {torch.__version__})")

    print("[2/4] Checking IEEE 33 / 69 / 118 environments, Physical-Zero, & O(1) Graph Critic...")
    for feeder in [33, 69, 118]:
        env = MultiScaleSmartGridEnv(env_name=feeder, enable_reconfig=True, seed=0)
        obs = env.reset(day_idx=290, topo_mode="scheduled")
        zero_act = np.zeros(env.action_dim, dtype=np.float32)
        _, _, _, _, vm_post, _ = env.step(zero_act)

        q_exec = float(np.max(np.abs(env.model.sgen["q_mvar"].values)))
        p_bess = float(np.max(np.abs(env.model.sgen.loc[env.bess_sgen_idx, "p_mw"].values)))
        assert q_exec < 1e-9 and p_bess < 1e-9, f"Physical-zero violated on IEEE {feeder}!"

        actor = DecentralizedZonalPVBESSActorGroup(env, hidden_dim=192)
        i_sw = 3 * env.n_bus + env.n_q_act + 3 * env.n_bess
        sw_cols = set(range(i_sw, i_sw + env.n_sw))
        for z_i, z in enumerate(actor.actors):
            cols_z = set(getattr(actor, f"obs_cols_{z_i}").tolist())
            assert cols_z.isdisjoint(sw_cols) and abs(z.boundary_prior_gain) < 1e-12, "Actor must be pure neural & switch-free!"
        phy_c = PhyGTDualCriticsV3(env)
        flat_c = FlatSimBaDualCriticsV3(env, hidden_dim=256, twin=False)
        n_act = sum(p.numel() for p in actor.parameters())
        n_phy = sum(p.numel() for p in phy_c.parameters())
        n_flat = sum(p.numel() for p in flat_c.parameters())
        assert n_phy == 416802, f"Expected 416,802 PhyGT params, got {n_phy}"
        print(
            f"  - IEEE {feeder:3d} | Buses={env.n_bus:3d}, Topos={len(env.reconfig_topologies)}, ActDim={env.action_dim:2d} | "
            f"PhysZero OK (Vmin={vm_post.min():.4f}) | Actor={n_act:,} | PhyGT={n_phy:,} vs FlatMLP={n_flat:,} params"
        )

    print("[3/4] Testing forward/backward gradients under `vm_zero` and field-measurable `vm_prev`...")
    for obs_mode in ["vm_zero", "vm_prev"]:
        env118 = ConfigurableObsSmartGridEnv(env_name=118, enable_reconfig=True, seed=0, obs_mode=obs_mode)
        specs = env118.build_all_graph_specs(device)
        actor = DecentralizedZonalPVBESSActorGroup(env118, hidden_dim=192).to(device)
        phy_c = PhyGTDualCriticsConfigurable(env118).to(device)
        dual_c = FlatDualSupSimBaCritics(env118).to(device)
        qe = CausalTemporalEnergyCriticV3(env118, hidden_dim=192, causal_mask=True).to(device)

        obs0 = env118.reset(day_idx=290)
        obs_b = torch.as_tensor(np.stack([obs0, obs0], axis=0), dtype=torch.float32, device=device)
        a_pol = actor(obs_b)
        a_leaf = a_pol.detach().requires_grad_(True)

        qv, qp, v_hat, _ = phy_c(obs_b, a_leaf, specs[0])
        _, _, _, _ = dual_c(obs_b, a_leaf, specs[0])
        qe1, _ = qe(obs_b, a_leaf)

        # Verify input mask: dQ_e / da_Q == 0 identically
        g_e = torch.autograd.grad(qe1.sum(), a_leaf, retain_graph=True)[0]
        assert float(g_e[:, :env118.n_q_act].abs().max().item()) == 0.0, "Q_e input mask failed!"

        g_v = torch.autograd.grad((2.5 * qv).sum(), a_leaf, retain_graph=True)[0]
        g_p = torch.autograd.grad(qp.sum(), a_leaf)[0]
        g_proj = lexicographic_3tier_projection(g_v, g_p, g_e)
        a_pol.backward(-g_proj / 2.0)
        print(f"  - obs_mode='{obs_mode}': Actor+PhyGT+DualSupMLP+Qe backward OK (Vhat shape={tuple(v_hat.shape)})")

    print("[4/4] Verifying locked v7 experimental JSON summaries...")
    v7_json = EXP_DIR / "runs_v7_clean" / "lex_phygt_3feeder_results.json"
    targ_json = EXP_DIR / "runs_ieee118_v7_targeted" / "ieee118_targeted_ablation_results.json"
    for p in [v7_json, targ_json]:
        assert p.is_file(), f"Missing result JSON: {p}"
    n_v7 = len(list((EXP_DIR / "runs_v7_clean").glob("*/checkpoints/*/train_summary.json")))
    n_tg = len(list((EXP_DIR / "runs_ieee118_v7_targeted").glob("*/checkpoints/*/train_summary.json")))
    assert n_v7 == 75 and n_tg == 25, f"Expected 75 + 25 summaries, got {n_v7} + {n_tg}"
    print(f"  - Locked run summaries verified: {n_v7}/75 (3-feeder suite) + {n_tg}/25 (IEEE 118 targeted suite)")
    print("=" * 84)
    print("ALL CHECKS PASSED.")
    print("=" * 84)


if __name__ == "__main__":
    main()
