"""
Thermodynamically Self-Consistent Multi-Stage Cryostat & Control Power Model (Paper #1, v1.0)
=============================================================================================
Implements a First-Law and Second-Law consistent 5-stage cryogenic heat-rejection model
anchored directly to peer-reviewed superconducting engineering measurements:
  - Krinner et al., EPJ Quantum Technology 6, 2 (2019), Tables 1-2:
      Measured 0.085" SS-SS & NbTi coaxial passive heat loads per qubit at
      50 K, 4 K, Still (0.88 K), Cold Plate (0.10 K), and MXC (20 mK),
      plus 0.047" thin-coax scaling ((0.047/0.085)^2 = 0.3057).
  - Fellous-Asiani et al., PRX Quantum 2, 040335 (2021) & PRX Quantum 4, 040319 (2023):
      Multi-stage Carnot work factor, 4 K parametric amplifier (1 uW/q),
      and room-temperature / cryogenic control budgets.
  - Bardin et al., IEEE J. Solid-State Circuits 54, 3043 (2019):
      4 K Cryo-CMOS quantum controller dissipating ~1-2 mW/qubit AT 4 K (therefore
      subject to the full 4 K -> T_env Carnot multiplication factor!).
  - McDermott et al., Quantum Sci. Technol. 3, 024004 (2018):
      4 K Single-Flux-Quantum (SFQ) digital quantum-classical interface (~10 uW/q at 4 K).
  - Marquardt, Le & Radebaugh, NIST Cryogenic Material Properties Database (2000):
      Exact 304 stainless-steel conductivity integral int_{T_low}^{T_high} k_SS304(T) dT.

v1.0 Thermodynamic Consistency Fixes:
  1. Control-volume First Law: passive heat conducted FROM T_env to stage T_s adds ONLY
     refrigerator work W_s = Q_cond * (T_env - T_s)/(eta_C * T_s) to the ambient heat sink,
     whereas active electrical dissipation Q_act INSIDE stage T_s (e.g., 4 K Cryo-CMOS,
     4 K SFQ, HEMTs, RF attenuation) adds W_s + Q_act = Q_act * [1 + (T_env - T_s)/(eta_C * T_s)]
     to the ambient sink!
  2. Explicit controller placement:
     - Warm RT controllers (`A_coax085`, `B_coax047_RT`) sit at T_ctrl = max(T_env, 295 K).
       If deployed in a cold vacuum environment (T_env < 50 K), passive coax leak from the
       warm 295 K control bay down to the T_env thermal anchor MUST be rejected at T_env!
     - Cryogenic controllers (`B_cryocmos_4K` at 1 mW/q and `B_sfq_4K` at 10 uW/q) sit
       strictly AT 4 K (eliminating the warm electronics bay in <50 K environments), and
       their 4 K electrical dissipation is honestly multiplied by the full 4 K -> T_env
       Carnot factor!
  3. Mechanically realistic cryocooler Carnot efficiency eta_C(T_env):
     - Warm/terrestrial/subterranean (T_env >= 50 K): large-scale DR + pulse-tube, eta_C = 0.20.
     - Cold vacuum/lunar PSR/space (T_env < 50 K): space-qualified sorption / adiabatic
       demagnetization refrigerator (ADR) without warm rotary compressors, eta_C = 0.05.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np

k_B = 1.380649e-23        # J/K
SIGMA_SB = 5.670374419e-8  # W m^-2 K^-4

# NIST 304 Stainless Steel thermal conductivity polynomial (valid 1 K - 300 K)
# Source: Marquardt, Le & Radebaugh, NIST Cryogenic Material Properties Database (2000).
_NIST_SS304_COEFFS = [
    -1.4087,
    1.3982,
    0.2543,
    -0.6260,
    0.2334,
    0.4256,
    -0.4658,
    0.1650,
    -0.0199,
]

ETA_CARNOT_WARM_DR = 0.20    # Large-scale industrial DR/pulse-tube (Fellous-Asiani 2023)
ETA_CARNOT_COLD_ADR = 0.05   # Space-qualified <50 K sorption/ADR cooler (no warm rotary compressor)


def default_eta_carnot(T_env_K: float) -> float:
    """Physically self-consistent cryocooler Carnot fraction as a function of ambient sink T_env."""
    return ETA_CARNOT_WARM_DR if T_env_K >= 50.0 else ETA_CARNOT_COLD_ADR


def k_ss304(T_K: np.ndarray | float) -> np.ndarray | float:
    """Thermal conductivity of 304 stainless steel [W/(m K)] from NIST cryogenic fit (1-300 K)."""
    T = np.clip(np.asarray(T_K, dtype=float), 1.0, 320.0)
    lt = np.log10(T)
    val = np.zeros_like(lt)
    for i, a in enumerate(_NIST_SS304_COEFFS):
        val = val + a * (lt ** i)
    return 10.0 ** val


def ss304_conductivity_integral(T_low: float, T_high: float, n_pts: int = 400) -> float:
    """Compute int_{T_low}^{T_high} k_SS304(T) dT [W/m] via trapezoidal integration."""
    if T_high <= T_low:
        return 0.0
    ts = np.linspace(T_low, T_high, n_pts)
    ks = k_ss304(ts)
    return float(np.trapezoid(ks, ts))


_INT_295_TO_50 = ss304_conductivity_integral(50.0, 295.0)
_INT_50_TO_4 = ss304_conductivity_integral(4.0, 50.0)


@dataclass(frozen=True)
class CryostatBreakdown:
    T_env_K: float
    tier: str
    eta_carnot: float
    ctrl_temp_K: float                            # Physical temperature where control ASIC sits [K]
    stage_passive_W_per_q: Dict[str, float]       # Passive coax conduction entering stage [W/q]
    stage_active_W_per_q: Dict[str, float]        # Active electrical dissipation inside stage [W/q]
    stage_rejected_W_per_q: Dict[str, float]      # Net heat rejected at T_env per stage [W/q]
    ambient_ctrl_and_bay_W_per_q: float           # Direct heat rejected at T_env (RT ctrl / warm-box anchor)
    landauer_erasure_W_per_q: float               # Carnot-Landauer syndrome + decoder erasure [W/q]
    total_power_W_per_q: float                    # Total net heat rejected at ambient sink T_env [W/q]


def stage_carnot_work_factor(T_env_K: float, T_stage_K: float, eta_carnot: float) -> float:
    """Refrigerator electrical work per Watt extracted from T_stage_K to T_env_K."""
    if T_env_K <= T_stage_K:
        return 0.0
    return ((T_env_K - T_stage_K) / T_stage_K) / eta_carnot


def compute_cryostat_power_per_qubit(
    T_env_K: float,
    tier: str = "B_cryocmos_4K",
    eta_carnot: float | None = None,
    t_cyc_s: float = 1.1e-6,      # Google Willow Nature 2025 cycle time = 1.1 us
    c_dec: float = 10.0,          # Classical decoder irreversible bit erasures / qubit-cycle
) -> CryostatBreakdown:
    """
    Compute First-Law and Second-Law consistent per-physical-qubit heat rejection [W/qubit]
    into ambient thermal sink `T_env_K` across five hardware tiers:
      - "A_coax085"     : Current 0.085" SS coax + 4 K HEMT + 15 mW/q warm RT control (Krinner 2019)
      - "B_coax047_RT"  : Scaled 0.047" thin SS coax + 4 K paramp + 1 mW/q warm RT control
      - "B_cryocmos_4K" : 4 K Cryo-CMOS (1 mW/q AT 4 K, Bardin 2019) + 100:1 mux feed + 0.047" <4K coax
      - "B_sfq_4K"      : Future 4 K SFQ / photonic cryo-control (10 uW/q AT 4 K, McDermott 2018)
      - "C_dec10"       : Ultimate Carnot-Landauer floor (c_dec=10, zero wiring/control overhead)
      - "C_rev"         : Ultimate reversible-decoder Carnot-Landauer floor (c_dec=0, zero overhead)
    """
    eta = default_eta_carnot(T_env_K) if eta_carnot is None else float(eta_carnot)
    stages = {
        "50K": 50.0,
        "4K": 4.0,
        "Still": 0.88,
        "CP": 0.10,
        "MXC": 0.020,
    }
    q_pass = {k: 0.0 for k in stages}
    q_act = {k: 0.0 for k in stages}

    # Carnot-Landauer syndrome + decoder erasure rejected at T_env:
    #   - Tier C_rev:   ideal Carnot (eta_C = 1.0) & reversible decoder (c_dec = 0) -> strict Landauer bound
    #   - Tier C_dec10: uniform practical Carnot (eta_C = 0.20) & compact classical decoder (c_dec = 10)
    #   - Engineering tiers (A/B_*): use site cryocooler efficiency eta_C(T_env) (0.20 DR vs 0.05 space ADR)
    if tier == "C_rev":
        eta_c = 1.0 if eta_carnot is None else float(eta_carnot)
        p_land_rev = (k_B * T_env_K * math.log(2.0)) / (eta_c * t_cyc_s)
        return CryostatBreakdown(
            T_env_K=T_env_K, tier=tier, eta_carnot=eta_c, ctrl_temp_K=T_env_K,
            stage_passive_W_per_q=q_pass, stage_active_W_per_q=q_act,
            stage_rejected_W_per_q={k: 0.0 for k in stages},
            ambient_ctrl_and_bay_W_per_q=0.0,
            landauer_erasure_W_per_q=p_land_rev,
            total_power_W_per_q=p_land_rev,
        )

    if tier == "C_dec10":
        eta_c = ETA_CARNOT_WARM_DR if eta_carnot is None else float(eta_carnot)
        p_land_dec10 = (1.0 + c_dec) * (k_B * T_env_K * math.log(2.0)) / (eta_c * t_cyc_s)
        return CryostatBreakdown(
            T_env_K=T_env_K, tier=tier, eta_carnot=eta_c, ctrl_temp_K=T_env_K,
            stage_passive_W_per_q=q_pass, stage_active_W_per_q=q_act,
            stage_rejected_W_per_q={k: 0.0 for k in stages},
            ambient_ctrl_and_bay_W_per_q=0.0,
            landauer_erasure_W_per_q=p_land_dec10,
            total_power_W_per_q=p_land_dec10,
        )

    e_bit = (k_B * T_env_K * math.log(2.0)) / eta
    p_land_dec10 = (1.0 + c_dec) * e_bit / t_cyc_s

    # Measured Krinner et al. (2019, Table 2) 0.085" SS coax passive loads per qubit:
    #   50 K (295->50 K): 101 mW; 4 K (50->4 K): 2.2 mW; Still: 6.0 uW; CP: 0.726 uW; MXC: 0.0405 uW.
    thin_coax_scale = (0.047 / 0.085) ** 2  # 0.30574 (Krinner 2019 §6)
    ambient_ctrl_bay = 0.0

    if tier == "A_coax085":
        coax_hi = 1.0
        coax_lo = 1.0
        ctrl_T = max(T_env_K, 295.0)
        q_act["4K"] = (5.0e-3 / 8.0) + 0.20e-3   # 4 K HEMT (0.625 mW/q) + active microwave atten (0.20 mW/q)
        q_act["Still"] = 2.0e-6
        q_act["MXC"] = 0.02e-6
        p_ctrl_warm = 15.0e-3                    # 15 mW/q RT control (Fellous-Asiani 2023)
        if T_env_K < 250.0:
            # Warm 295 K control bay anchored passively at T_env dumps 295->T_env coax leak + electronics heat!
            warm_bay_leak = coax_hi * 0.101 * (ss304_conductivity_integral(T_env_K, 295.0) / _INT_295_TO_50)
            ambient_ctrl_bay = p_ctrl_warm + warm_bay_leak
        else:
            ambient_ctrl_bay = p_ctrl_warm

    elif tier == "B_coax047_RT":
        coax_hi = thin_coax_scale                # 0.3057
        coax_lo = thin_coax_scale
        ctrl_T = max(T_env_K, 295.0)
        q_act["4K"] = 1.0e-6 + 50.0e-6           # 4 K paramp (1 uW/q) + optimized drive atten (50 uW/q)
        q_act["Still"] = 0.5e-6
        q_act["MXC"] = 5.0e-9
        p_ctrl_warm = 1.0e-3                     # 1 mW/q RT control (Fellous-Asiani 2023 Scenario A)
        if T_env_K < 250.0:
            warm_bay_leak = coax_hi * 0.101 * (ss304_conductivity_integral(T_env_K, 295.0) / _INT_295_TO_50)
            ambient_ctrl_bay = p_ctrl_warm + warm_bay_leak
        else:
            ambient_ctrl_bay = p_ctrl_warm

    elif tier == "B_cryocmos_4K":
        # 4 K Cryo-CMOS controller (Bardin et al., IEEE JSSC 54, 3043, 2019: ~1-2 mW/q AT 4 K)
        # Eliminates per-qubit warm coax bundle above 4 K via 100:1 multiplexed digital/clock feed!
        coax_hi = 0.01                           # 100:1 multiplexed digital/clock coax above 4 K
        coax_lo = thin_coax_scale                # 0.047" thin coax from 4 K down to MXC
        ctrl_T = 4.0
        q_act["4K"] = 1.0e-3 + 1.0e-6 + 50.0e-6  # 1.0 mW/q Cryo-CMOS AT 4 K + 1 uW paramp + 50 uW RF atten!
        q_act["Still"] = 0.5e-6
        q_act["MXC"] = 5.0e-9
        ambient_ctrl_bay = 0.0                   # No warm per-qubit electronics box!

    elif tier == "B_sfq_4K":
        # Future 4 K Superconducting SFQ / Photonic Cryo-Control (McDermott et al., QST 3, 024004, 2018)
        # Optical fiber multiplexed feed (~0 passive heat above 4 K) + NbTi micro-striplines below 4 K
        coax_hi = 0.001                          # 1000:1 optical/fiber feed above 4 K
        coax_lo = 0.10                           # Superconducting NbTi thin-film flex striplines below 4 K
        ctrl_T = 4.0
        q_act["4K"] = 10.0e-6 + 1.0e-6 + 10.0e-6 # 10 uW/q SFQ logic + 1 uW paramp + 10 uW SFQ bias/drive AT 4 K
        q_act["Still"] = 0.2e-6
        q_act["MXC"] = 2.0e-9
        ambient_ctrl_bay = 0.0

    else:
        raise ValueError(f"Unknown cryostat tier: {tier}")

    # Passive coax conduction scaled via exact NIST 304 SS thermal conductivity integrals:
    if T_env_K > 50.0:
        frac_50 = ss304_conductivity_integral(50.0, T_env_K) / _INT_295_TO_50
        q_pass["50K"] = coax_hi * 0.101 * frac_50
        q_pass["4K"] = coax_hi * 0.0022
    elif T_env_K > 4.0:
        # Ambient sink is below 50 K: 50 K stage is passively bypassed; coax enters 4 K from T_env_K!
        q_pass["50K"] = 0.0
        frac_4 = ss304_conductivity_integral(4.0, T_env_K) / _INT_50_TO_4
        q_pass["4K"] = coax_hi * 0.0022 * frac_4
    else:
        q_pass["50K"] = 0.0
        q_pass["4K"] = 0.0

    # Lower stages (below 4 K) remain anchored to 4 K whenever T_env_K > 4 K
    q_pass["Still"] = coax_lo * 6.0e-6
    q_pass["CP"] = coax_lo * 0.726e-6
    q_pass["MXC"] = coax_lo * 0.0405e-6

    # Control-volume First Law net heat rejected to ambient sink T_env_K:
    #   - Passive heat leak from T_env -> T_s: net environmental load = W_s = Q_pass * w_carnot
    #   - Active electrical dissipation INSIDE stage T_s: net environmental load = Q_act * (1 + w_carnot)
    stage_rej: Dict[str, float] = {}
    for k, T_s in stages.items():
        w = stage_carnot_work_factor(T_env_K, T_s, eta)
        stage_rej[k] = q_pass[k] * w + q_act[k] * (1.0 + w)

    p_tot = sum(stage_rej.values()) + ambient_ctrl_bay + p_land_dec10
    return CryostatBreakdown(
        T_env_K=T_env_K,
        tier=tier,
        eta_carnot=eta,
        ctrl_temp_K=ctrl_T,
        stage_passive_W_per_q=q_pass,
        stage_active_W_per_q=q_act,
        stage_rejected_W_per_q=stage_rej,
        ambient_ctrl_and_bay_W_per_q=ambient_ctrl_bay,
        landauer_erasure_W_per_q=p_land_dec10,
        total_power_W_per_q=p_tot,
    )


def radiative_flux_W_m2(T_env_K: float, emissivity: float = 0.90) -> float:
    """Stefan-Boltzmann passive radiative heat rejection flux [W/m^2]."""
    return emissivity * SIGMA_SB * (T_env_K ** 4)


if __name__ == "__main__":
    print("=== v1.0 Thermodynamically Self-Consistent Cryostat Power per Physical Qubit ===")
    print(f"{'T_env':>6s} {'etaC':>5s} | {'A_coax085':>10s} | {'B_coax047':>10s} | {'B_cryo4K':>10s} | {'B_sfq4K':>10s} | {'C_dec10':>10s}")
    print("-" * 78)
    for T in [300.0, 275.0, 250.0, 50.0, 30.0, 20.0, 18.1]:
        res = {t: compute_cryostat_power_per_qubit(T, tier=t) for t in ["A_coax085", "B_coax047_RT", "B_cryocmos_4K", "B_sfq_4K", "C_dec10"]}
        print(
            f"{T:6.1f} {res['B_cryocmos_4K'].eta_carnot:5.2f} | "
            f"{res['A_coax085'].total_power_W_per_q*1e3:7.2f} mW | "
            f"{res['B_coax047_RT'].total_power_W_per_q*1e3:7.2f} mW | "
            f"{res['B_cryocmos_4K'].total_power_W_per_q*1e3:7.2f} mW | "
            f"{res['B_sfq_4K'].total_power_W_per_q*1e3:7.2f} mW | "
            f"{res['C_dec10'].total_power_W_per_q:10.2e} W"
        )
