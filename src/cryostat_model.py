"""
Dual-Envelope Multi-Stage Cryostat & Control Power Model (Paper B, v2.0)
========================================================================
Eliminates both (i) overly optimistic single-point Carnot projections presented as
engineering numbers and (ii) unsourced step discontinuities at 50 K.

Explicitly brackets superconducting FTQC power budgets between TWO transparent,
primary-literature-anchored refrigeration envelopes:
  1. Engineering Practical COP Envelope (`cooling_model="engineering"`):
     - 50 K stage: 20 W/W (industrial Gifford-McMahon / pulse-tube precooler).
     - 4 K stage: 1,000 W/W (500 kW for 500 W cooling at 4 K; Saadatmand et al.,
       Phys. Rev. Applied / arXiv:2406.06015, Sec. III, p. 9).
     - Sub-4 K stages (Still 0.88 K, CP 0.10 K, MXC 20 mK): empirical small/modular
       dilution-refrigerator work factor from Fellous-Asiani et al. (PRX Quantum 4,
       040319, 2023, Appendix E, p. 34):
           w_eng(T) = 3.24e5 * (1 - T / 300) / T^2   [W/W]
       which gives 8.10e8 W/W at 20 mK (closely bracketing Saadatmand et al.'s
       1 kW/uW = 1.0e9 W/W at 20 mK!), scaled smoothly by (T_env - T_s)/(300 - T_s)
       for colder heat sinks (zero artificial step discontinuity at 50 K).
  2. Asymptotic Large-Plant Carnot Upper Bound (`cooling_model="carnot_20pct"` and
     `cooling_model="carnot_ideal"`):
     - Explicitly labeled as optimistic thermodynamic upper bounds (20% Carnot,
       reflecting megawatt CERN-scale helium plants noted in Fellous-Asiani 2023,
       and 100% ideal Carnot), NEVER as engineering point predictions.
  3. Space Cryocooler Heritage (No false 50 K compressor ban):
     - Notes that flight-proven space missions use oil-free linear mechanical
       pulse-tube / Joule-Thomson compressors paired with sorption/dilution stages
       (Planck Collaboration, A&A 536, A2, 2011; Petach et al., IOP Conf. Ser. MSE
       755, 012018, 2020 [JWST MIRI]; Raab, Cryogenics 50, 572, 2010), while
       passive radiative heat rejection scales strictly as eps * sigma_SB * T_env^4.

Wiring & control loads anchored to Krinner et al. (EPJQT 6, 2, 2019), Bardin et al.
(IEEE JSSC 54, 3043, 2019), McDermott et al. (QST 3, 024004, 2018), and NIST 304 SS
conductivity integrals (Marquardt et al., 2000).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np

k_B = 1.380649e-23        # J/K
SIGMA_SB = 5.670374419e-8  # W m^-2 K^-4

_NIST_SS304_COEFFS = [
    -1.4087, 1.3982, 0.2543, -0.6260, 0.2334, 0.4256, -0.4658, 0.1650, -0.0199,
]

COOLING_MODELS = ("engineering", "carnot_20pct", "carnot_ideal")
HARDWARE_TIERS = ("A_coax085", "B_coax047_RT", "B_cryocmos_4K", "B_sfq_4K", "C_landauer")


def k_ss304(T_K: np.ndarray | float) -> np.ndarray | float:
    T = np.clip(np.asarray(T_K, dtype=float), 1.0, 320.0)
    lt = np.log10(T)
    val = np.zeros_like(lt)
    for i, a in enumerate(_NIST_SS304_COEFFS):
        val = val + a * (lt ** i)
    return 10.0 ** val


def ss304_conductivity_integral(T_low: float, T_high: float, n_pts: int = 400) -> float:
    if T_high <= T_low:
        return 0.0
    ts = np.linspace(T_low, T_high, n_pts)
    return float(np.trapezoid(k_ss304(ts), ts))


_INT_295_TO_50 = ss304_conductivity_integral(50.0, 295.0)
_INT_50_TO_4 = ss304_conductivity_integral(4.0, 50.0)


def stage_work_factor(T_env_K: float, T_stage_K: float, cooling_model: str = "engineering") -> float:
    """
    Electrical work [W] required per Watt of heat extracted from T_stage_K to T_env_K.
    Strictly continuous and monotonic in T_env_K (zero artificial 50 K jump!).
    """
    if T_env_K <= T_stage_K:
        return 0.0
    carnot = (T_env_K - T_stage_K) / T_stage_K
    if cooling_model == "carnot_ideal":
        return carnot
    if cooling_model == "carnot_20pct":
        return carnot / 0.20
    if cooling_model == "engineering":
        # Anchor at T_ref = 300 K using Saadatmand et al. (2026, p. 9) & Fellous-Asiani (2023, App. E):
        #   - 50 K: 20 W/W (25% Carnot at 300 K)
        #   - 4 K: 1,000 W/W (Saadatmand 2026: 500 kW for 500 W at 4 K -> 7.4% Carnot)
        #   - <4 K: 3.24e5 * (1 - T/300) / T^2 (Fellous-Asiani 2023 App. E -> 8.10e8 W/W at 20 mK)
        # Smooth thermodynamic temperature scaling (T_env - T_s)/(300 - T_s) below 300 K.
        scale = (T_env_K - T_stage_K) / (300.0 - T_stage_K)
        if T_stage_K >= 40.0:
            w_300 = 20.0
        elif T_stage_K >= 3.0:
            w_300 = 1000.0
        else:
            w_300 = 3.24e5 * (1.0 - T_stage_K / 300.0) / (T_stage_K ** 2)
        return max(carnot, w_300 * scale)
    raise ValueError(f"Unknown cooling_model: {cooling_model}")


@dataclass(frozen=True)
class CryostatBreakdown:
    T_env_K: float
    tier: str
    cooling_model: str
    ctrl_temp_K: float
    stage_passive_W_per_q: Dict[str, float]
    stage_active_W_per_q: Dict[str, float]
    stage_rejected_W_per_q: Dict[str, float]
    ambient_ctrl_and_bay_W_per_q: float
    landauer_erasure_W_per_q: float
    total_power_W_per_q: float


def compute_cryostat_power_per_qubit(
    T_env_K: float,
    tier: str = "B_cryocmos_4K",
    cooling_model: str = "engineering",
    t_cyc_s: float = 1.1e-6,
    c_dec: float = 10.0,
) -> CryostatBreakdown:
    """First- and Second-Law control-volume per-qubit heat rejection [W/q] into T_env_K."""
    stages = {"50K": 50.0, "4K": 4.0, "Still": 0.88, "CP": 0.10, "MXC": 0.020}
    q_pass = {k: 0.0 for k in stages}
    q_act = {k: 0.0 for k in stages}

    if tier == "C_landauer":
        eta_eff = 1.0 if cooling_model == "carnot_ideal" else 0.20
        c_use = 0.0 if cooling_model == "carnot_ideal" else c_dec
        p_land = (1.0 + c_use) * (k_B * T_env_K * math.log(2.0)) / (eta_eff * t_cyc_s)
        return CryostatBreakdown(
            T_env_K=T_env_K, tier=tier, cooling_model=cooling_model, ctrl_temp_K=T_env_K,
            stage_passive_W_per_q=q_pass, stage_active_W_per_q=q_act,
            stage_rejected_W_per_q={k: 0.0 for k in stages},
            ambient_ctrl_and_bay_W_per_q=0.0, landauer_erasure_W_per_q=p_land,
            total_power_W_per_q=p_land,
        )

    p_land = (1.0 + c_dec) * (k_B * T_env_K * math.log(2.0)) / (0.20 * t_cyc_s)
    thin_coax_scale = (0.047 / 0.085) ** 2  # 0.30574 (Krinner 2019)
    ambient_ctrl_bay = 0.0

    if tier == "A_coax085":
        coax_hi, coax_lo, ctrl_T = 1.0, 1.0, max(T_env_K, 295.0)
        q_act["4K"] = (5.0e-3 / 8.0) + 0.20e-3
        q_act["Still"] = 2.0e-6
        q_act["MXC"] = 0.02e-6
        p_ctrl_warm = 15.0e-3
        warm_leak = coax_hi * 0.101 * (ss304_conductivity_integral(T_env_K, 295.0) / _INT_295_TO_50) if T_env_K < 250.0 else 0.0
        ambient_ctrl_bay = p_ctrl_warm + warm_leak
    elif tier == "B_coax047_RT":
        coax_hi, coax_lo, ctrl_T = thin_coax_scale, thin_coax_scale, max(T_env_K, 295.0)
        q_act["4K"] = 1.0e-6 + 50.0e-6
        q_act["Still"] = 0.5e-6
        q_act["MXC"] = 5.0e-9
        p_ctrl_warm = 1.0e-3
        warm_leak = coax_hi * 0.101 * (ss304_conductivity_integral(T_env_K, 295.0) / _INT_295_TO_50) if T_env_K < 250.0 else 0.0
        ambient_ctrl_bay = p_ctrl_warm + warm_leak
    elif tier == "B_cryocmos_4K":
        coax_hi, coax_lo, ctrl_T = 0.01, thin_coax_scale, 4.0
        q_act["4K"] = 1.0e-3 + 1.0e-6 + 50.0e-6
        q_act["Still"] = 0.5e-6
        q_act["MXC"] = 5.0e-9
    elif tier == "B_sfq_4K":
        coax_hi, coax_lo, ctrl_T = 0.001, 0.10, 4.0
        q_act["4K"] = 10.0e-6 + 1.0e-6 + 10.0e-6
        q_act["Still"] = 0.2e-6
        q_act["MXC"] = 2.0e-9
    else:
        raise ValueError(f"Unknown tier: {tier}")

    if T_env_K > 50.0:
        q_pass["50K"] = coax_hi * 0.101 * (ss304_conductivity_integral(50.0, T_env_K) / _INT_295_TO_50)
        q_pass["4K"] = coax_hi * 0.0022
    elif T_env_K > 4.0:
        q_pass["50K"] = 0.0
        q_pass["4K"] = coax_hi * 0.0022 * (ss304_conductivity_integral(4.0, T_env_K) / _INT_50_TO_4)

    q_pass["Still"] = coax_lo * 6.0e-6
    q_pass["CP"] = coax_lo * 0.726e-6
    q_pass["MXC"] = coax_lo * 0.0405e-6

    stage_rej = {}
    for k, T_s in stages.items():
        w = stage_work_factor(T_env_K, T_s, cooling_model=cooling_model)
        stage_rej[k] = q_pass[k] * w + q_act[k] * (1.0 + w)

    p_tot = sum(stage_rej.values()) + ambient_ctrl_bay + p_land
    return CryostatBreakdown(
        T_env_K=T_env_K, tier=tier, cooling_model=cooling_model, ctrl_temp_K=ctrl_T,
        stage_passive_W_per_q=q_pass, stage_active_W_per_q=q_act,
        stage_rejected_W_per_q=stage_rej, ambient_ctrl_and_bay_W_per_q=ambient_ctrl_bay,
        landauer_erasure_W_per_q=p_land, total_power_W_per_q=p_tot,
    )


def radiative_flux_W_m2(T_env_K: float, emissivity: float = 0.90) -> float:
    return emissivity * SIGMA_SB * (T_env_K ** 4)


if __name__ == "__main__":
    print("=== v2.0 Dual-Envelope Cryostat Comparison at T_env = 300 K [W/qubit] ===")
    for cm in COOLING_MODELS:
        vals = {t: compute_cryostat_power_per_qubit(300.0, t, cm).total_power_W_per_q for t in HARDWARE_TIERS}
        print(f"  {cm:14s}: A={vals['A_coax085']:.2f} W | B_coax={vals['B_coax047_RT']:.2f} W | "
              f"B_cryo4K={vals['B_cryocmos_4K']:.2f} W | B_sfq4K={vals['B_sfq_4K']:.3f} W | MXC_w={stage_work_factor(300.0, 0.02, cm):.2e}")
