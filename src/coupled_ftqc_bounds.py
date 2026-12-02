"""
Coupled Full-Stack Embodied FTQC Resource Solver (Paper #1, v1.0)
=================================================================
Unifies:
  1. Direct v1.0 Google Stim + PyMatching full-circuit Monte Carlo outputs
     (`data/stim_burst_results.json`): weighted Lambda +/- sigma_Lambda, full-circuit
     data+ancilla+readout burst failure P_fail(d, r_b) under Blind, Exact Aware, and
     Non-Oracle Halo-Padded MWPM, plus random-location spatial averaging.
  2. Primary-literature environmental fluxes (`src/environments.py`, v1.0) with
     uniform 10 cm Pb + 5 cm Cu local shielding and shared internal cryostat/PCB
     radiopurity floor Phi_gamma_int = 1.0e-5 cm^-2 s^-1 (Cardani EPJC 2023).
  3. First-Law/Second-Law self-consistent 5-stage cryostat + control placement model
     (`src/cryostat_model.py`, v1.0): A_coax085, B_coax047_RT, B_cryocmos_4K (1 mW/q AT 4 K),
     B_sfq_4K (10 uW/q AT 4 K), and Carnot-Landauer C_dec10 / C_rev, with eta_C = 0.20 (DR)
     for T_env >= 50 K and eta_C = 0.05 (space ADR/sorption) for T_env < 50 K.
  4. Litinski (Quantum 3, 205, 2019, Table 1) magic-state distillation + total active
     logical tile count K_active = K_fac (11) + K_data (10) = 21 simultaneous tiles
     (plus K_data = 100 utility-scale sensitivity check).

v1.0 Rigor & Referee-Proof Upgrades:
  - Quantum Singleton-compliant multi-chip erasure clusters: replaces invalid 2-chip
    encoding with `[[4, 2, 2]]` (N=4 chips, k=2 logical patches, m_mod = N/k = 2.0,
    exact combinatorial C(4,2) = 6 chip-pair coincidence channels -> 3*Gamma^2*tau_rec*t_cyc
    per logical patch) and sensitivity check `[[13, 11, 2]]` (m_mod = 13/11 = 1.182).
  - Exact recovery vulnerability window tau_rec(d) = max(25 us [Li 2025 Ta/Al], d * t_cyc).
  - Hard Continuous-Operation Thermal Cutoff: enforces P_min^cont(d) <= P_env for all
    superconducting architectures (no unphysical macroscopic duty-cycling across ~100 us T_1!).
    Sites where P_env < P_min^cont(d=3) report C_T_continuous = 0 ("Thermally Infeasible").
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from cryostat_model import compute_cryostat_power_per_qubit
from environments import PhysicalEnvironment, get_environments

HBAR = 1.054571817e-34
C_LIGHT = 2.99792458e8
YEAR_S = 365.25 * 86400.0
T_CYC_S = 1.1e-6                      # Google Willow (Nature 638, 920, 2025) surface-code cycle time
LITINSKI_COEFF = 63.0                 # Lower-envelope qubit-cycles / T-gate for 11-tile compact factory
K_FAC_TILES = 11                      # Compact Litinski 15-to-1 factory occupies 11 surface-code tiles
K_DATA_DEFAULT = 10                   # Minimal active algorithm + lattice-surgery routing tiles
K_ACTIVE_DEFAULT = K_FAC_TILES + K_DATA_DEFAULT  # 21 simultaneously active logical tiles
CYCLES_PER_T_COEFF = LITINSKI_COEFF / (2.0 * K_FAC_TILES)  # 63 / 22 = 2.863636... cycles * d per T-gate
TAU_QP_S = 25.0e-6                    # Ta/Al QP recovery midpoint (Li et al., Nat. Commun. 2025: 21-36 us)
EPS_TOTAL_TARGET = 1.0e-2             # Total algorithmic failure budget over run
M_OBSERVER_KG = 1.0e3                 # Reference embodied observer mass [kg]
E_MC2_J = M_OBSERVER_KG * C_LIGHT ** 2
C_LLOYD_1YR = (2.0 * E_MC2_J * YEAR_S) / (math.pi * HBAR)  # 1.712e61 ops/yr


def erasure_code_params(burst_model: str) -> Tuple[int, int, float, float]:
    """
    Return (N_chips, k_logical, area_multiplier m_mod = N/k, pair_coeff_per_tile).
    By the Quantum Singleton Bound, correcting t_e=1 chip erasure requires N - k >= 2.
    For an [[N, N-2, 2]] cluster with independent Poisson chip hit rate Gamma:
      - Unordered chip pairs = C(N, 2) = N*(N-1)/2
      - Each pair has ordered coincidence rate 2 * Gamma^2 * tau_rec
      - With P_fail|2 = 0.5, cluster failure rate per cycle = 0.5 * N*(N-1) * Gamma^2 * tau_rec * t_cyc
      - Amortized per encoded logical tile (k = N-2):
          pair_coeff_per_tile = N*(N-1) / (2 * k)
    """
    if burst_model == "erasure_4_2_2":
        N, k = 4, 2
        return N, k, N / k, (N * (N - 1)) / (2.0 * k)        # m_mod = 2.0, coeff = 3.0
    if burst_model == "erasure_13_11_2":
        N, k = 13, 11
        return N, k, N / k, (N * (N - 1)) / (2.0 * k)        # m_mod = 1.1818, coeff = 7.0909
    return 1, 1, 1.0, 0.0


def build_burst_failure_interpolator(stim_data: Dict, r_b: float, mode: str = "halo"):
    """Smoothly interpolate/extrapolate v1.0 Stim Suite B conditional burst failure P_fail(d, r_b)."""
    key_map = {"blind": "p_fail_blind", "aware": "p_fail_aware", "halo": "p_fail_halo"}
    key = key_map[mode]
    pts = sorted(
        [r for r in stim_data["suite_b_spatial_burst"] if abs(r["r_b"] - r_b) < 1e-9],
        key=lambda r: r["d"],
    )
    ds = np.array([r["d"] for r in pts], dtype=float)
    ps = np.array([r[key] for r in pts], dtype=float)

    valid_tail = [(d, p) for d, p in zip(ds, ps) if 1e-4 <= p <= 0.35]
    if len(valid_tail) >= 2:
        td = np.array([v[0] for v in valid_tail[-3:]], dtype=float)
        tp = np.log(np.array([v[1] for v in valid_tail[-3:]], dtype=float))
        slope, _ = np.polyfit(td, tp, 1)
        slope = float(min(slope, -0.05))
        d_anchor, p_anchor = valid_tail[-1]
    else:
        if ps[-1] > 0.35:
            slope, d_anchor, p_anchor = 0.0, ds[-1], ps[-1]
        else:
            slope, d_anchor, p_anchor = -1.2, ds[-1], max(ps[-1], 1e-5)

    def p_fail(d_val: float) -> float:
        if d_val <= ds[-1]:
            val = float(np.interp(d_val, ds, np.log(np.maximum(ps, 1e-6))))
            return float(min(0.5, max(0.0, math.exp(val))))
        return float(min(0.5, max(1e-30, p_anchor * math.exp(slope * (d_val - d_anchor)))))

    return p_fail


def total_logical_error_per_cycle(
    d: float,
    env: PhysicalEnvironment,
    a0: float,
    lam: float,
    burst_model: str = "erasure_4_2_2",
    p_fail_burst_fn=None,
    pb_shielded: bool | None = None,
    gamma_floor_override: float | None = None,
) -> Tuple[float, float, float]:
    """
    Compute (eps_tile_total, eps_baseline, eps_burst) per surface-code cycle per logical tile.
    `burst_model` options:
      - "none": uncorrelated circuit-level baseline only
      - "trapped_aware" / "trapped_halo": finite-radius phonon-trapped burst (Stim Suite B)
      - "catastrophic_monolithic": Willow-calibrated chip-spanning rare burst floor (P_fail = 0.5)
      - "erasure_4_2_2": Singleton-compliant [[4, 2, 2]] four-chip erasure cluster (Xu et al. 2022)
      - "erasure_13_11_2": High-rate [[13, 11, 2]] factory-level erasure cluster
    """
    eps_base = float(a0 * (lam ** (-0.5 * (d + 1.0))))
    if burst_model == "none":
        return eps_base, eps_base, 0.0

    n_patch_q = int(round(2.0 * d * d))
    if gamma_floor_override is not None:
        # Sensitivity test: ultra-radiopure cryostat floor (e.g. 1e-7 cm^-2 s^-1)
        flux = env.cr_penetrating_flux_cm2_s + min(env.active_gamma_flux_cm2_s(pb_shielded), gamma_floor_override)
        gamma = (n_patch_q * 0.01) * flux * env.mitigated_chip_factor
    else:
        gamma = env.burst_rate_hz(n_patch_q, qubit_pitch_mm=1.0, gap_engineered=True, pb_shielded=pb_shielded)

    if burst_model in ("trapped_aware", "trapped_halo"):
        eps_burst = float(gamma * T_CYC_S * p_fail_burst_fn(d))
    elif burst_model == "catastrophic_monolithic":
        eps_burst = float(gamma * T_CYC_S * 0.5)
    elif burst_model in ("erasure_4_2_2", "erasure_13_11_2"):
        _, _, _, pair_coeff = erasure_code_params(burst_model)
        # Vulnerability window covers BOTH Ta/Al QP clearing (25 us) AND d-cycle chip re-encoding
        tau_rec_s = max(TAU_QP_S, d * T_CYC_S)
        eps_burst = float(pair_coeff * (gamma ** 2) * tau_rec_s * T_CYC_S)
    else:
        raise ValueError(f"Unknown burst_model: {burst_model}")

    return float(eps_base + eps_burst), eps_base, eps_burst


def solve_embodied_ftqc(
    env: PhysicalEnvironment,
    tier: str,
    a0: float,
    lam: float,
    burst_model: str = "erasure_4_2_2",
    p_fail_burst_fn=None,
    duration_s: float = YEAR_S,
    k_active: int = K_ACTIVE_DEFAULT,
    pb_shielded: bool | None = None,
    gamma_floor_override: float | None = None,
) -> Dict:
    """
    Self-consistently maximize achievable CONTINUOUS non-Clifford T-gate count C_T_continuous
    over odd distances d=3..199 subject to:
      1. Hard Continuous-Operation Thermal Cutoff: P_min^cont(d) = m_mod * 2 * K_active * d^2 * P_1q <= P_env
         (required for superconducting qubits with ~100 us T_1/T_2; no invalid macroscopic duty-cycling!).
      2. Annual ambient energy budget: min(P_env * tau, M c^2) / E_T(d).
      3. Full-computer reliability budget across all K_active live logical tiles:
         eps_tot / (K_active * 2.864 * d * eps_tile_tot(d)).
    """
    cryo = compute_cryostat_power_per_qubit(env.T_env_K, tier=tier, t_cyc_s=T_CYC_S)
    p_1q = float(cryo.total_power_W_per_q)
    e_qcyc = p_1q * T_CYC_S
    e_budget = float(min(env.P_env_W * duration_s, E_MC2_J))
    _, _, m_mod, _ = erasure_code_params(burst_model)

    n_max_qubits = int(env.P_env_W // max(p_1q, 1e-300))

    # Full-computer qubit-cycles per distilled T-gate (all K_active tiles live for 2.864*d cycles)
    full_vol_coeff = LITINSKI_COEFF * (k_active / K_FAC_TILES)  # 63.0 * (21/11) = 120.273 d^3

    best_C_cont = 0.0
    best_d_cont = 0
    best_eps_tot = 1.0
    best_eps_burst = 0.0
    best_p_min = 0.0
    d_max_thermal = 0
    bottleneck = "thermally_infeasible"

    # Also track unconstrained energy-budget ceiling strictly for diagnostic comparison (NOT superconducting FTQC)
    best_C_unconstrained = 0.0
    best_d_unconstrained = 3

    for d in range(3, 201, 2):
        n_min_d = m_mod * 2.0 * k_active * (d ** 2)
        p_min_d = n_min_d * p_1q
        e_per_T = m_mod * full_vol_coeff * (d ** 3) * e_qcyc
        C_energy = e_budget / max(e_per_T, 1e-300)

        eps_tot, _, eps_burst = total_logical_error_per_cycle(
            d, env, a0, lam, burst_model=burst_model, p_fail_burst_fn=p_fail_burst_fn,
            pb_shielded=pb_shielded, gamma_floor_override=gamma_floor_override,
        )
        cycles_per_T = CYCLES_PER_T_COEFF * d
        C_rel = EPS_TOTAL_TARGET / max(k_active * eps_tot * cycles_per_T, 1e-300)
        C_ach = min(C_energy, C_rel)

        if C_ach > best_C_unconstrained:
            best_C_unconstrained = float(C_ach)
            best_d_unconstrained = int(d)

        # Enforce Hard Continuous-Operation Thermal Cutoff!
        if p_min_d <= env.P_env_W:
            d_max_thermal = int(d)
            if C_ach > best_C_cont:
                best_C_cont = float(C_ach)
                best_d_cont = int(d)
                best_eps_tot = float(eps_tot)
                best_eps_burst = float(eps_burst)
                best_p_min = float(p_min_d)
                if C_rel < C_energy:
                    bottleneck = "radiation_floor" if eps_burst > 0.5 * eps_tot else "thermal_d_cap"
                else:
                    bottleneck = "energy"

    # Require at least 1 reliable T-gate continuously (and d >= 3 thermally feasible)
    cont_feasible = bool(d_max_thermal >= 3 and best_C_cont >= 1.0)
    if not cont_feasible:
        best_C_cont = 0.0
        best_d_cont = 0
        bottleneck = "thermally_infeasible"
        best_p_min = float(m_mod * 2.0 * k_active * (3 ** 2) * p_1q)

    return {
        "env_key": env.key,
        "env_name": env.name,
        "tier": tier,
        "burst_model": burst_model,
        "k_active": int(k_active),
        "pb_shielded": bool(env.default_pb_shielded if pb_shielded is None else pb_shielded),
        "T_env_K": float(env.T_env_K),
        "eta_carnot": float(cryo.eta_carnot),
        "P_env_W": float(env.P_env_W),
        "P_1q_W": p_1q,
        "N_max_qubits": n_max_qubits,
        "d_max_thermal": int(d_max_thermal),
        "continuous_feasible": cont_feasible,
        "d_opt": int(best_d_cont),
        "C_T_continuous": float(best_C_cont),
        "log10_C_T": float(math.log10(best_C_cont)) if best_C_cont >= 1.0 else None,
        "orders_below_lloyd": float(math.log10(C_LLOYD_1YR / best_C_cont)) if best_C_cont >= 1.0 else None,
        "eps_tile_at_d": float(best_eps_tot),
        "eps_burst_at_d": float(best_eps_burst),
        "P_min_cont_W": float(best_p_min),
        "n_parallel_factories": float(env.P_env_W / best_p_min) if (cont_feasible and best_p_min > 0) else 0.0,
        "regime_bottleneck": bottleneck,
        "diagnostic_unconstrained_C_T": float(best_C_unconstrained),
        "diagnostic_unconstrained_d": int(best_d_unconstrained),
    }


def run_coupled_analysis(project_root: Path) -> Dict:
    stim_path = project_root / "data" / "stim_burst_results.json"
    stim_data = json.loads(stim_path.read_text(encoding="utf-8"))

    # External benchmark check: Litinski (Quantum 3, 205, 2019) Table 1
    lit_calc = 2.0 * 39.8 * (49 ** 3)
    lit_rep = 9.37e6
    assert abs(lit_calc / lit_rep - 1.0) < 0.001

    fits = stim_data["suite_a_fits"]
    print("=== v1.0 Weighted Stim + PyMatching Below-Threshold Fits (Suite A) ===")
    for k_p, f in fits.items():
        print(f"  p={k_p}: Lambda = {f['Lambda']:.2f} +/- {f['sigma_Lambda']:.2f}, A0 = {f['A0']:.4f} (d={f['distances_used']})")

    # Primary physical gate error benchmark: p_phys = 1.0e-3 (and sensitivity check at p_phys = 1.5e-3)
    a0_1e3, lam_1e3 = fits["1.0e-03"]["A0"], fits["1.0e-03"]["Lambda"]
    a0_15e3, lam_15e3 = fits["1.5e-03"]["A0"], fits["1.5e-03"]["Lambda"]
    p_fail_halo_r15 = build_burst_failure_interpolator(stim_data, r_b=1.5, mode="halo")

    envs = get_environments()
    env_by_key = {e.key: e for e in envs}
    out: Dict = {
        "version": "1.0",
        "k_active_default": K_ACTIVE_DEFAULT,
        "stim_fits": fits,
        "litinski_benchmark": {"calc": lit_calc, "reported": lit_rep, "ratio": lit_calc / lit_rep},
        "lloyd_1yr": C_LLOYD_1YR,
        "error_floor_curves": {},
        "tier_matrix": [],
        "sensitivity_checks": {},
    }

    # Error-floor curves across d=3..49 for Figure 2
    ds_curve = list(range(3, 51, 2))
    for env in envs:
        out["error_floor_curves"][env.key] = {
            "d": ds_curve,
            "baseline_no_burst": [total_logical_error_per_cycle(d, env, a0_1e3, lam_1e3, "none")[0] for d in ds_curve],
            "trapped_r15_halo": [total_logical_error_per_cycle(d, env, a0_1e3, lam_1e3, "trapped_halo", p_fail_halo_r15)[0] for d in ds_curve],
            "catastrophic_monolithic": [total_logical_error_per_cycle(d, env, a0_1e3, lam_1e3, "catastrophic_monolithic")[0] for d in ds_curve],
            "erasure_4_2_2": [total_logical_error_per_cycle(d, env, a0_1e3, lam_1e3, "erasure_4_2_2")[0] for d in ds_curve],
            "erasure_13_11_2": [total_logical_error_per_cycle(d, env, a0_1e3, lam_1e3, "erasure_13_11_2")[0] for d in ds_curve],
        }
    # Also store unshielded KREEP lava tube curve & Pb-shielded surface lab curve for explicit contrast!
    out["error_floor_curves"]["lunar_aristarchus_unshielded"] = {
        "d": ds_curve,
        "catastrophic_monolithic": [
            total_logical_error_per_cycle(d, env_by_key["lunar_aristarchus"], a0_1e3, lam_1e3, "catastrophic_monolithic", pb_shielded=False)[0]
            for d in ds_curve
        ],
    }
    out["error_floor_curves"]["surface_lab_pb_shielded"] = {
        "d": ds_curve,
        "catastrophic_monolithic": [
            total_logical_error_per_cycle(d, env_by_key["surface_lab"], a0_1e3, lam_1e3, "catastrophic_monolithic", pb_shielded=True)[0]
            for d in ds_curve
        ],
        "erasure_4_2_2": [
            total_logical_error_per_cycle(d, env_by_key["surface_lab"], a0_1e3, lam_1e3, "erasure_4_2_2", pb_shielded=True)[0]
            for d in ds_curve
        ],
    }

    tiers = ["A_coax085", "B_coax047_RT", "B_cryocmos_4K", "B_sfq_4K", "C_dec10", "C_rev"]
    bmods = [
        ("catastrophic_monolithic", None),
        ("erasure_4_2_2", None),
        ("erasure_13_11_2", None),
        ("trapped_halo", p_fail_halo_r15),
        ("none", None),
    ]

    print(f"\n=== v1.0 Continuous Embodied FTQC Ceilings (1 yr, p=1e-3, K_active={K_ACTIVE_DEFAULT}, [[4,2,2]] Erasure) ===")
    hdr = (
        f"{'Environment':27s} | {'Mono(Cryo4K)':>14s} | {'[[4,2,2]] Cryo4K':>17s} | "
        f"{'[[4,2,2]] SFQ4K':>17s} | {'[[4,2,2]] C10':>13s} | {'N_max(Cryo)':>11s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for env in envs:
        rmap = {}
        for tier in tiers:
            for bmod, pfn in bmods:
                r = solve_embodied_ftqc(env, tier, a0_1e3, lam_1e3, burst_model=bmod, p_fail_burst_fn=pfn)
                out["tier_matrix"].append(r)
                rmap[(tier, bmod)] = r

        def _fmt(r: Dict) -> str:
            if not r["continuous_feasible"]:
                return "INFEAS (0)"
            return f"{r['C_T_continuous']:.2e}(d={r['d_opt']:2d})"

        mc = rmap[("B_cryocmos_4K", "catastrophic_monolithic")]
        dc = rmap[("B_cryocmos_4K", "erasure_4_2_2")]
        ds = rmap[("B_sfq_4K", "erasure_4_2_2")]
        c10 = rmap[("C_dec10", "erasure_4_2_2")]
        print(
            f"{env.name[:27]:27s} | {_fmt(mc):>14s} | {_fmt(dc):>17s} | "
            f"{_fmt(ds):>17s} | {_fmt(c10):>13s} | {dc['N_max_qubits']:11,d}"
        )

    # Sensitivity checks:
    # 1. Surface lab with 10 cm Pb/Cu shielding
    out["sensitivity_checks"]["surface_lab_pb_shielded_cryo4k"] = {
        "mono": solve_embodied_ftqc(env_by_key["surface_lab"], "B_cryocmos_4K", a0_1e3, lam_1e3, "catastrophic_monolithic", pb_shielded=True),
        "erasure_4_2_2": solve_embodied_ftqc(env_by_key["surface_lab"], "B_cryocmos_4K", a0_1e3, lam_1e3, "erasure_4_2_2", pb_shielded=True),
    }
    # 2. Lunar Lava Tube unshielded KREEP vs Pb-shielded (SFQ4K & Cryo4K)
    out["sensitivity_checks"]["lunar_lava_unshielded_vs_shielded"] = {
        "unshielded_sfq_mono": solve_embodied_ftqc(env_by_key["lunar_aristarchus"], "B_sfq_4K", a0_1e3, lam_1e3, "catastrophic_monolithic", pb_shielded=False),
        "unshielded_sfq_422": solve_embodied_ftqc(env_by_key["lunar_aristarchus"], "B_sfq_4K", a0_1e3, lam_1e3, "erasure_4_2_2", pb_shielded=False),
        "shielded_sfq_422": solve_embodied_ftqc(env_by_key["lunar_aristarchus"], "B_sfq_4K", a0_1e3, lam_1e3, "erasure_4_2_2", pb_shielded=True),
    }
    # 3. Utility-scale K_active = 111 (11 factory + 100 data tiles)
    out["sensitivity_checks"]["utility_k111_cryo4k_422"] = {
        k: solve_embodied_ftqc(env_by_key[k], "B_cryocmos_4K", a0_1e3, lam_1e3, "erasure_4_2_2", k_active=111)
        for k in ["deep_ocean", "lngs_underground", "east_antarctica", "surface_lab"]
    }
    # 4. Higher gate error sensitivity p_phys = 1.5e-3 (Lambda ~ 7.53)
    out["sensitivity_checks"]["p15e3_cryo4k_422"] = {
        k: solve_embodied_ftqc(env_by_key[k], "B_cryocmos_4K", a0_15e3, lam_15e3, "erasure_4_2_2")
        for k in ["deep_ocean", "lngs_underground", "east_antarctica", "surface_lab"]
    }
    # 5. Ultra-radiopure cryostat (Phi_gamma_int = 1e-7) separating 4 km Ocean vs 3.8 km LNGS vs 2 km Antarctica
    out["sensitivity_checks"]["ultra_radiopure_1e7_mono_cryo4k"] = {
        k: solve_embodied_ftqc(env_by_key[k], "B_cryocmos_4K", a0_1e3, lam_1e3, "catastrophic_monolithic", gamma_floor_override=1.0e-7)
        for k in ["deep_ocean", "lngs_underground", "east_antarctica"]
    }

    out_path = project_root / "data" / "coupled_ftqc_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSAVED v1.0 coupled FTQC dataset to {out_path} ({out_path.stat().st_size:,d} bytes)")
    return out


if __name__ == "__main__":
    run_coupled_analysis(Path(__file__).resolve().parent.parent)
