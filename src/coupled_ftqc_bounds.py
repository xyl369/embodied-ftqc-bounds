"""
Full-Stack Phase-Diagram Model of Superconducting FTQC under Coupled Radiopurity/Stress,
Stabilizer-Valid Modular Erasure, and Dual-Envelope Cryogenic Bounds (Paper B, v2.1.0)
========================================================================================

Upgrades in v2.1.0 (incorporating full-text second-order forensic audit):
  1. VERBATIM XU ET AL. (PRL 129, 240502, 2022) COINCIDENCE PREFACTOR & TABLE S1 tau_rec(d):
     - Main text p. 3: includes active ancilla syndrome chip via (n+1)*lambda coincidence
       rate: Gamma_fail = n * lambda * [(n + 1) * lambda * tau_rec(d)]^(d_out - 1) / (d_out - 1)!
       divided by k logical tiles (reproducing Xu p. 5 '5 hours' for [[4,1,2]] -> 5.14 h
       and '51 days' for [[7,1,3]] -> 51.7 d verbatim!).
     - Supplemental Material p. 9 Table S1: models distance-dependent sequential erasure-flag
       recovery window tau_rec(d):
         * [[4,1,2]]: 5 t_SQ(d) + 6 t_NSCX(d) = d * (41 t_cyc + 6 t_NCX) = 46.9 us * d
         * [[7,1,3]]: 13 t_SQ(d) + 24 t_NSCX(d) = d * (157 t_cyc + 24 t_NCX) = 179.9 us * d
         * Even-[[4,2,2]]: 5 t_SQ(d) + 8 t_NSCX(d) = 60.7 us * d
         * Even-[[12,10,2]]: 5 t_SQ(d) + 24 t_NSCX(d) = 171.1 us * d
       while retaining parameterized tau_rec sensitivity sweeps [25, 2000] us covering
       Knill QEC (210-342 us at d=10) and parallel multi-ancilla acceleration.
  2. SUB-4K INTERCONNECT ARCHITECTURE SPLIT (KRINNER 2019 SS COAX vs. SAADATMAND 2026 NbTi):
     Explicitly contrasts dissipative stainless-steel sub-4K coax (`B_cryocmos_4K`: 23.3 W/q,
     `B_sfq_4K`: 7.61 W/q) against all-superconducting NbTi sub-4K interconnects anchored to
     Saadatmand et al. (PRApplied 2026, Table II: `B_cryocmos_4K_nbti`: 1.76 W/q,
     `B_sfq_4K_nbti`: 0.77 W/q), delineating the exact physical condition for the 1 MW thermal wall.
  3. SIMULTANEOUS DUAL-BASIS (X + Z) BASELINE QEC & EXACT INTEGER PARALLELISM:
     Uses eps_base(d) = eps_Z(d) + eps_X(d) from Paper A v1.1.0 and exact integer module
     throughput floor(P_env / P_min) * T_yr / t_dist(d).
  4. GENERALIZED INTERNAL FLUX Phi_int = Phi_int,rad + Phi_mech,eq:
     Incorporates non-radiogenic mechanical vibration (Kono et al. 2024) and cryogenic
     stress-relaxation phonon bursts (Anthony-Petersen et al. 2024) alongside Cardani (2023)
     and De Dominicis (2026) radiopurity benchmarks.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from cryostat_model import (
    COOLING_MODELS,
    HARDWARE_TIERS,
    compute_cryostat_power_per_qubit,
    radiative_flux_W_m2,
)
from environments import (
    INTERNAL_RADIOPURITY_BENCHMARKS,
    WILLOW_MITIGATION_FACTOR,
    get_site_benchmarks,
)

T_CYC_S = 1.1e-6            # Google Willow Nature 2025 surface-code cycle time [s]
T_NCX_S = 0.3e-6            # Xu et al. 2022 SM p. 9 Bell-pair inter-chip physical CX gate [s]
YEAR_S = 365.25 * 86400.0   # 1 year [s]
EPS_TOT = 1.0e-2            # Algorithm logical failure budget
LITINSKI_T_CYCLES_COEFF = 63.0 / 22.0  # 2.86364 d cycles per distilled T-gate (Litinski 2019 Table 1)
K_FAC_COMPACT = 11          # 15-to-1 compact factory tiles
K_DATA_BASELINE = 10        # Minimal active algorithmic/routing tiles
K_ACTIVE_DEFAULT = K_FAC_COMPACT + K_DATA_BASELINE  # 21 active logical tiles


def modular_code_spec(code_name: str) -> Dict:
    """
    Return verified stabilizer-valid modular erasure code specification (Xu et al. 2022
    p. 3 ancilla-inclusive coincidence prefactors & SM p. 9 Table S1 tau_rec(d) formulas).
    Raises ValueError for invalid odd-n [[n, n-2, 2]] codes.
    """
    specs = {
        "monolithic": {
            "n_data": 1, "k_log": 1, "n_anc_res": 0, "d_outer": 1,
            "m_mod": 1.0, "coinc_factor_per_tile": 0.5,
            "tau_sq_coeff": 0.0, "tau_nscx_coeff": 0.0, "xu_d10_ref_tau_s": 0.0,
            "source": "Monolithic single-substrate surface-code tiles",
        },
        "xu_4_1_2": {
            "n_data": 4, "k_log": 1, "n_anc_res": 2, "d_outer": 2,
            "m_mod": 6.0,  # 4 data + 1 ancilla + 1 reserve = 6x (Xu et al. 2022 SM p. 10)
            "coinc_factor_per_tile": 4.0 * 5.0 / 1.0,  # n*(n+1)/k = 20.0 (Xu 2022 p. 3; gives 5.14 h at lambda=0.1/s)
            "tau_sq_coeff": 5.0, "tau_nscx_coeff": 6.0,  # Xu SM Table S1: 5 t_SQ + 6 t_NSCX
            "xu_d10_ref_tau_s": 270.0e-6,
            "source": "Xu et al., PRL 129, 240502 (2022) p. 3 & SM Table S1 [[4,1,2]]",
        },
        "xu_7_1_3": {
            "n_data": 7, "k_log": 1, "n_anc_res": 2, "d_outer": 3,
            "m_mod": 9.0,  # 7 data + 1 ancilla + 1 reserve = 9x (Xu et al. 2022 SM p. 10)
            "coinc_factor_per_tile": 7.0 * (8.0 ** 2) / 2.0,  # n*(n+1)^2/(2!*k) = 224.0 (Xu 2022 p. 3; gives 51.7 d at lambda=0.1/s)
            "tau_sq_coeff": 13.0, "tau_nscx_coeff": 24.0,  # Xu SM Table S1: 13 t_SQ + 24 t_NSCX
            "xu_d10_ref_tau_s": 1000.0e-6,
            "source": "Xu et al., PRL 129, 240502 (2022) p. 3 & SM Table S1 [[7,1,3]]",
        },
        "even_4_2_2": {
            "n_data": 4, "k_log": 2, "n_anc_res": 2, "d_outer": 2,
            "m_mod": 6.0 / 2.0,  # 3.0x (even n=4 satisfies S1 S2 = (-1)^4 S2 S1 = +S2 S1)
            "coinc_factor_per_tile": 4.0 * 5.0 / 2.0,  # n*(n+1)/k = 10.0
            "tau_sq_coeff": 5.0, "tau_nscx_coeff": 8.0,  # t_SQ + 2*T_4 = 5 t_SQ + 8 t_NSCX
            "xu_d10_ref_tau_s": 342.0e-6,
            "source": "Author-analyzed even-n [[4,2,2]] high-rate erasure variant + ancilla + reserve",
        },
        "even_12_10_2": {
            "n_data": 12, "k_log": 10, "n_anc_res": 2, "d_outer": 2,
            "m_mod": 14.0 / 10.0,  # 1.40x (even n=12 satisfies S1 S2 = +S2 S1; odd n=13 does NOT exist)
            "coinc_factor_per_tile": 12.0 * 13.0 / 10.0,  # n*(n+1)/k = 15.6
            "tau_sq_coeff": 5.0, "tau_nscx_coeff": 24.0,  # t_SQ + 2*T_12 = 5 t_SQ + 24 t_NSCX
            "xu_d10_ref_tau_s": 966.0e-6,
            "source": "Author-analyzed even-n [[12,10,2]] high-rate erasure variant + ancilla + reserve",
        },
    }
    if code_name not in specs:
        raise ValueError(f"Invalid or unsupported modular code: {code_name}")
    spec = specs[code_name]
    if code_name.startswith("even_"):
        assert spec["n_data"] % 2 == 0, "[[n, n-2, 2]] stabilizer code exists ONLY for even n!"
    return spec


def compute_tau_rec_s(code_name: str, d: int, t_cyc_s: float = T_CYC_S, t_ncx_s: float = T_NCX_S) -> float:
    """
    Exact distance-dependent outer recovery duration tau_rec(d) from Xu et al. (2022)
    Supplemental Material p. 9 Table S1:
        t_SQ(d)   = d * t_cyc
        t_NSCX(d) = 6 * t_SQ(d) + d * t_NCX = d * (6 * t_cyc + t_NCX)
        tau_rec(d) = alpha_SQ * t_SQ(d) + alpha_NSCX * t_NSCX(d)
    """
    spec = modular_code_spec(code_name)
    if spec["d_outer"] == 1:
        return 0.0
    t_sq = d * t_cyc_s
    t_nscx = d * (6.0 * t_cyc_s + t_ncx_s)
    return float(spec["tau_sq_coeff"] * t_sq + spec["tau_nscx_coeff"] * t_nscx)


def load_paper_a_stim_curves(paper_a_json: Path) -> Dict:
    """
    Load verified dual-basis (Z + X) baseline Lambda (p=1e-3) and localized 198 us
    Z-biased phase-burst failure curves from either the bundled self-contained
    calibration file (data/companion_stim_calibration.json) or a full companion
    Stim+PyMatching output JSON.
    """
    data = json.loads(paper_a_json.read_text(encoding="utf-8"))
    if "z_phase_198us_pts" in data and "Lambda_z" in data:
        return {
            "paper_a_version": str(data.get("paper_a_version", "1.3.0")),
            "A0_z": float(data["A0_z"]),
            "Lambda_z": float(data["Lambda_z"]),
            "Lambda_z_se": float(data["Lambda_z_se"]),
            "A0_x": float(data["A0_x"]),
            "Lambda_x": float(data["Lambda_x"]),
            "Lambda_x_se": float(data["Lambda_x_se"]),
            "z_phase_198us_pts": {
                int(d): {k: float(v) for k, v in vals.items()}
                for d, vals in data["z_phase_198us_pts"].items()
            },
        }

    fit_z = data["suite_1_baseline"]["fits"]["z_1.0e-03"]
    fit_x = data["suite_1_baseline"]["fits"]["x_1.0e-03"]

    z_phase_pts = {}
    for row in data["suite_3_temporal_and_phase"]["z_biased_phase_tails"]:
        if abs(row["p_peak_z"] - 0.06) < 1e-6 and abs(row["tau_cycles"] - 180.0) < 1e-6:
            z_phase_pts[int(row["d"])] = {
                dec: max(float(row["decoders"][dec]["p_fail"]), 1.0 / row["decoders"][dec]["shots"])
                for dec in ("blind", "hard_erasure", "soft_halo", "bayes_conv", "oracle")
            }

    return {
        "paper_a_version": data["metadata"]["version"],
        "A0_z": float(fit_z["A0"]),
        "Lambda_z": float(fit_z["Lambda"]),
        "Lambda_z_se": float(fit_z["Lambda_se"]),
        "A0_x": float(fit_x["A0"]),
        "Lambda_x": float(fit_x["Lambda"]),
        "Lambda_x_se": float(fit_x["Lambda_se"]),
        "z_phase_198us_pts": z_phase_pts,
    }


def make_log_interpolator(pts: Dict[int, float]) -> Callable[[int], float]:
    """Monotonic log-linear interpolator/extrapolator P_fail^loc(d) from Paper A Stim data."""
    ds = np.array(sorted(pts.keys()), dtype=float)
    ys = np.array([math.log(max(pts[int(d)], 1e-12)) for d in ds], dtype=float)
    slope, _ = np.polyfit(ds[-min(3, len(ds)):], ys[-min(3, len(ds)):], 1)
    slope = min(float(slope), -0.05)

    def _fn(d: int) -> float:
        if d <= ds[-1]:
            return float(min(0.5, math.exp(np.interp(float(d), ds, ys))))
        return float(min(0.5, math.exp(ys[-1] + slope * (d - ds[-1]))))

    return _fn


def dual_basis_baseline_error(d: int, pa: Dict) -> float:
    """Simultaneous logical X + Z baseline error rate per cycle: eps_Z(d) + eps_X(d)."""
    ez = pa["A0_z"] * (pa["Lambda_z"] ** (-0.5 * (d + 1.0)))
    ex = pa["A0_x"] * (pa["Lambda_x"] ** (-0.5 * (d + 1.0)))
    return float(ez + ex)


def tile_error_rate_per_cycle(
    d: int,
    total_flux_cm2_s: float,
    pa: Dict,
    code_name: str = "xu_4_1_2",
    eta_cat: float = 1.0,
    p_fail_loc_fn: Optional[Callable[[int], float]] = None,
    tau_rec_override_s: Optional[float] = None,
    tau_rec_scale: float = 1.0,
    mitigation_factor: float = WILLOW_MITIGATION_FACTOR,
    qubit_pitch_mm: float = 1.0,
) -> Tuple[float, float, float, float]:
    """
    Compute (eps_total, eps_base, eps_burst, tau_rec_used_s) per surface-code cycle per logical tile.
    Couples dual-basis (X+Z) baseline QEC, Paper A's localized burst failure curve P_fail^loc(d),
    and Xu et al. (2022) p. 3 & SM Table S1 outer-code coincidences.
    """
    eps_base = dual_basis_baseline_error(d, pa)
    n_patch_q = 2 * d * d
    chip_area_cm2 = n_patch_q * ((qubit_pitch_mm * 0.1) ** 2)
    gamma_tot = chip_area_cm2 * total_flux_cm2_s * mitigation_factor
    gamma_loc = (1.0 - eta_cat) * gamma_tot
    gamma_cat = eta_cat * gamma_tot

    p_loc = p_fail_loc_fn(d) if p_fail_loc_fn is not None else 0.0
    eps_loc = float(gamma_loc * T_CYC_S * p_loc)

    spec = modular_code_spec(code_name)
    if code_name == "monolithic":
        tau_rec = 0.0
        eps_cat = float(0.5 * gamma_cat * T_CYC_S)
    elif spec["d_outer"] in (2, 3):
        base_tau = (
            tau_rec_scale * compute_tau_rec_s(code_name, d)
            if tau_rec_override_s is None
            else tau_rec_override_s
        )
        tau_rec = max(base_tau, d * T_CYC_S)
        if spec["d_outer"] == 2:
            eps_cat = float(spec["coinc_factor_per_tile"] * (gamma_cat ** 2) * tau_rec * T_CYC_S)
        else:
            eps_cat = float(spec["coinc_factor_per_tile"] * (gamma_cat ** 3) * (tau_rec ** 2) * T_CYC_S)
    else:
        raise ValueError(f"Unsupported outer distance: {spec['d_outer']}")

    eps_burst = eps_loc + eps_cat
    return float(eps_base + eps_burst), eps_base, eps_burst, tau_rec


def solve_ftqc_ceiling(
    T_env_K: float,
    P_env_W: float,
    total_flux_cm2_s: float,
    tier: str,
    cooling_model: str,
    pa: Dict,
    code_name: str = "xu_4_1_2",
    eta_cat: float = 1.0,
    p_fail_loc_fn: Optional[Callable[[int], float]] = None,
    tau_rec_override_s: Optional[float] = None,
    tau_rec_scale: float = 1.0,
    mitigation_factor: float = WILLOW_MITIGATION_FACTOR,
    qubit_pitch_mm: float = 1.0,
    eps_tot_budget: float = EPS_TOT,
    k_active: int = K_ACTIVE_DEFAULT,
    duration_s: float = YEAR_S,
) -> Dict:
    """
    Maximize 1-year reliable non-Clifford T-gate budget N_T^max over odd d = 3..199
    enforcing exact integer module parallelism n_par = floor(P_env_W / P_min(d)) >= 1.
    """
    cryo = compute_cryostat_power_per_qubit(T_env_K, tier=tier, cooling_model=cooling_model, t_cyc_s=T_CYC_S)
    p_1q = float(cryo.total_power_W_per_q)
    spec = modular_code_spec(code_name)
    m_mod = float(spec["m_mod"])
    n_max_q = int(P_env_W // max(p_1q, 1e-300))

    best = {
        "C_T_continuous": 0.0, "d_opt": 0, "thermally_feasible": False,
        "limiting_regime": "Thermally_Infeasible", "P_1q_W": p_1q, "N_max_qubits": n_max_q,
        "N_min_opt": 0, "P_min_opt_W": 0.0, "n_parallel_modules": 0,
        "tau_rec_opt_us": 0.0,
        "eps_tile_opt": 1.0, "eps_base_opt": 1.0, "eps_burst_opt": 0.0,
    }

    for d in range(3, 200, 2):
        n_min = int(round(m_mod * 2 * k_active * d * d))
        p_min = n_min * p_1q
        if p_min > P_env_W:
            break
        n_par = int(P_env_W // p_min)  # Exact integer parallel factory-processor clusters >= 1
        t_dist_s = LITINSKI_T_CYCLES_COEFF * d * T_CYC_S
        c_energy = (n_par * duration_s) / t_dist_s
        eps_tot, eps_b, eps_r, tau_s = tile_error_rate_per_cycle(
            d, total_flux_cm2_s, pa, code_name=code_name,
            eta_cat=eta_cat, p_fail_loc_fn=p_fail_loc_fn,
            tau_rec_override_s=tau_rec_override_s, tau_rec_scale=tau_rec_scale,
            mitigation_factor=mitigation_factor, qubit_pitch_mm=qubit_pitch_mm,
        )
        c_rel = eps_tot_budget / (k_active * LITINSKI_T_CYCLES_COEFF * d * eps_tot)
        c_val = min(c_energy, c_rel)
        if c_val > best["C_T_continuous"]:
            regime = "Radiation_Limited" if (c_rel < c_energy and eps_r > eps_b) else (
                "Baseline_QEC_Limited" if c_rel < c_energy else "Power_Limited"
            )
            best = {
                "C_T_continuous": float(c_val), "d_opt": d, "thermally_feasible": c_val >= 1.0,
                "limiting_regime": regime, "P_1q_W": p_1q, "N_max_qubits": n_max_q,
                "N_min_opt": n_min, "P_min_opt_W": p_min, "n_parallel_modules": n_par,
                "tau_rec_opt_us": round(tau_s * 1e6, 1),
                "eps_tile_opt": eps_tot, "eps_base_opt": eps_b, "eps_burst_opt": eps_r,
            }
    return best


def run_all_v2_phase_diagrams(companion_json: Optional[Path] = None) -> Dict:
    project_root = Path(__file__).resolve().parent.parent
    env_override = os.environ.get("COMPANION_STIM_JSON")
    if companion_json is not None:
        paper_a_json = Path(companion_json)
    elif env_override:
        paper_a_json = Path(env_override)
    else:
        paper_a_json = project_root / "data" / "companion_stim_calibration.json"
    pa = load_paper_a_stim_curves(paper_a_json)

    loc_blind_fn = make_log_interpolator({d: v["blind"] for d, v in pa["z_phase_198us_pts"].items()})
    loc_bayes_fn = make_log_interpolator({d: v["bayes_conv"] for d, v in pa["z_phase_198us_pts"].items()})
    loc_hard_fn = make_log_interpolator({d: v["hard_erasure"] for d, v in pa["z_phase_198us_pts"].items()})

    sites = get_site_benchmarks()

    # 1. Equal-Power (1 MW AND 10 MW) Lockout Matrices across BOTH SS-Coax & NbTi Interconnects
    def _build_lockout_table(p_env_w: float) -> List[Dict]:
        rows_out = []
        for s in sites:
            if s.key == "space_1au":
                continue
            for rp_key, rp_info in INTERNAL_RADIOPURITY_BENCHMARKS.items():
                phi_tot = s.total_flux_cm2_s(rp_info["flux_cm2_s"])
                row = {
                    "site_key": s.key, "site_label": s.short_label, "overburden_mwe": s.overburden_mwe,
                    "radiopurity_key": rp_key, "phi_ext": s.phi_ext_cm2_s, "phi_int": rp_info["flux_cm2_s"],
                    "phi_total": phi_tot, "P_env_W": p_env_w, "results": {},
                }
                for cm in ("engineering", "carnot_20pct"):
                    tiers_eval = (
                        ("B_cryocmos_4K", "B_sfq_4K", "B_cryocmos_4K_nbti", "B_sfq_4K_nbti")
                        if cm == "engineering" else ("B_cryocmos_4K", "B_sfq_4K")
                    )
                    for tier in tiers_eval:
                        for code in ("monolithic", "xu_4_1_2", "xu_7_1_3", "even_4_2_2", "even_12_10_2"):
                            r = solve_ftqc_ceiling(
                                s.T_env_K, p_env_w, phi_tot, tier, cm, pa,
                                code_name=code, eta_cat=1.0, p_fail_loc_fn=loc_bayes_fn,
                            )
                            row["results"][f"{cm}__{tier}__{code}"] = {
                                "C_T": r["C_T_continuous"], "d_opt": r["d_opt"],
                                "regime": r["limiting_regime"], "N_max": r["N_max_qubits"],
                                "n_par": r["n_parallel_modules"], "tau_rec_us": r["tau_rec_opt_us"],
                            }
                rows_out.append(row)
        return rows_out

    lockout_table_1mw = _build_lockout_table(1.0e6)
    lockout_table_10mw = _build_lockout_table(1.0e7)

    # 2. Continuous 2D Radiopurity/Stress Lockout Phase Grid (Phi_ext in [1e-9, 1e-1], Phi_int in [1e-7, 3.16e-2])
    phi_ext_grid = np.logspace(-9, -1, 33)
    phi_int_grid = np.logspace(-7, -1.5, 29)
    grid_xu412_eng_cryo_ss_10mw = []
    grid_xu412_eng_sfq_ss_10mw = []
    grid_xu412_eng_cryo_nbti_1mw = []
    grid_xu412_carnot_sfq_1mw = []
    for p_int in phi_int_grid:
        row_ec, row_es, row_nb, row_cs = [], [], [], []
        for p_ext in phi_ext_grid:
            ft = float(p_ext + p_int)
            row_ec.append(solve_ftqc_ceiling(290.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", pa, "xu_4_1_2", 1.0)["C_T_continuous"])
            row_es.append(solve_ftqc_ceiling(290.0, 1.0e7, ft, "B_sfq_4K", "engineering", pa, "xu_4_1_2", 1.0)["C_T_continuous"])
            row_nb.append(solve_ftqc_ceiling(290.0, 1.0e6, ft, "B_cryocmos_4K_nbti", "engineering", pa, "xu_4_1_2", 1.0)["C_T_continuous"])
            row_cs.append(solve_ftqc_ceiling(290.0, 1.0e6, ft, "B_sfq_4K", "carnot_20pct", pa, "xu_4_1_2", 1.0)["C_T_continuous"])
        grid_xu412_eng_cryo_ss_10mw.append(row_ec)
        grid_xu412_eng_sfq_ss_10mw.append(row_es)
        grid_xu412_eng_cryo_nbti_1mw.append(row_nb)
        grid_xu412_carnot_sfq_1mw.append(row_cs)

    # 3. Micro-Macro Catastrophic Branching Bifurcation (eta_cat in [0, 1], Surface + Pb/Cu & Unshielded, 10 MW Eng Cryo-CMOS)
    eta_grid = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    bifurcation = []
    surf_unsh = next(s for s in sites if s.key == "surface_unshielded")
    surf_pb = next(s for s in sites if s.key == "surface_pb_cu")
    phi_pcb = INTERNAL_RADIOPURITY_BENCHMARKS["pcb_standard"]["flux_cm2_s"]
    for s in (surf_unsh, surf_pb):
        ft = s.total_flux_cm2_s(phi_pcb)
        for eta in eta_grid:
            b_blind = solve_ftqc_ceiling(300.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", pa, "monolithic", eta, loc_blind_fn)
            b_bayes = solve_ftqc_ceiling(300.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", pa, "monolithic", eta, loc_bayes_fn)
            b_hard = solve_ftqc_ceiling(300.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", pa, "monolithic", eta, loc_hard_fn)
            b_xu = solve_ftqc_ceiling(300.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", pa, "xu_4_1_2", eta, loc_bayes_fn)
            b_even12 = solve_ftqc_ceiling(300.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", pa, "even_12_10_2", eta, loc_bayes_fn)
            bifurcation.append({
                "site": s.key, "eta_cat": eta, "P_env_W": 1.0e7,
                "mono_blind": b_blind["C_T_continuous"], "mono_bayes": b_bayes["C_T_continuous"],
                "mono_hard_erasure": b_hard["C_T_continuous"],
                "xu_4_1_2": b_xu["C_T_continuous"], "even_12_10_2": b_even12["C_T_continuous"],
                "d_opt_mono_bayes": b_bayes["d_opt"], "d_opt_xu4": b_xu["d_opt"],
            })

    # 4. Recovery Window Sensitivity tau_rec in [25, 100, 270, 500, 1000, 1500, 2500] us + default tau_rec(d)
    tau_scan = []
    lngs = next(s for s in sites if s.key == "deep_lngs")
    for s_obj, rp_key in [(surf_pb, "pcb_standard"), (lngs, "pcb_standard"), (lngs, "no_pcb_switch")]:
        ft = s_obj.total_flux_cm2_s(INTERNAL_RADIOPURITY_BENCHMARKS[rp_key]["flux_cm2_s"])
        for tau_us in [25.0, 100.0, 270.0, 500.0, 1000.0, 1500.0, 2500.0]:
            r_xu4 = solve_ftqc_ceiling(s_obj.T_env_K, 1.0e7, ft, "B_sfq_4K", "engineering", pa, "xu_4_1_2", 1.0, tau_rec_override_s=tau_us*1e-6)
            r_xu7 = solve_ftqc_ceiling(s_obj.T_env_K, 1.0e7, ft, "B_sfq_4K", "engineering", pa, "xu_7_1_3", 1.0, tau_rec_override_s=tau_us*1e-6)
            r_e12 = solve_ftqc_ceiling(s_obj.T_env_K, 1.0e7, ft, "B_sfq_4K", "engineering", pa, "even_12_10_2", 1.0, tau_rec_override_s=tau_us*1e-6)
            tau_scan.append({
                "site": s_obj.key, "radiopurity": rp_key, "tau_rec_us": tau_us, "P_env_W": 1.0e7,
                "xu_4_1_2": r_xu4["C_T_continuous"], "xu_7_1_3": r_xu7["C_T_continuous"], "even_12_10_2": r_e12["C_T_continuous"],
            })

    # 5. Parametric Power & Temperature Scaling (P_env in [1e2, 1e8] W & T_env in [20, 300] K)
    p_env_grid = [float(x) for x in np.logspace(2, 8, 25)]
    power_curves = {}
    for label, s_obj, rp_key in [
        ("surface_pb_stdpcb", surf_pb, "pcb_standard"),
        ("lngs_stdpcb", lngs, "pcb_standard"),
        ("lngs_nopcb", lngs, "no_pcb_switch"),
    ]:
        ft = s_obj.total_flux_cm2_s(INTERNAL_RADIOPURITY_BENCHMARKS[rp_key]["flux_cm2_s"])
        for cm, tier, code in [
            ("carnot_20pct", "B_sfq_4K", "xu_4_1_2"),
            ("engineering", "B_sfq_4K_nbti", "xu_4_1_2"),
            ("engineering", "B_cryocmos_4K_nbti", "xu_4_1_2"),
            ("engineering", "B_sfq_4K", "xu_4_1_2"),
            ("engineering", "B_cryocmos_4K", "even_12_10_2"),
            ("engineering", "B_cryocmos_4K", "xu_4_1_2"),
        ]:
            key = f"{label}__{cm}__{tier}__{code}"
            power_curves[key] = [
                solve_ftqc_ceiling(s_obj.T_env_K, p_w, ft, tier, cm, pa, code, 1.0)["C_T_continuous"]
                for p_w in p_env_grid
            ]

    t_env_grid = [20.0, 30.0, 50.0, 77.0, 100.0, 150.0, 200.0, 250.0, 275.0, 300.0]
    cryo_table = []
    for T in t_env_grid:
        entry = {"T_env_K": T, "rad_flux_W_m2": radiative_flux_W_m2(T, 0.90)}
        for cm in COOLING_MODELS:
            entry[cm] = {
                tier: compute_cryostat_power_per_qubit(T, tier, cm).total_power_W_per_q
                for tier in HARDWARE_TIERS
            }
        cryo_table.append(entry)

    # 6. Five-Parameter Tornado Sensitivity Analysis (10 MW Eng. SFQ, Xu [[4,1,2]], Deep LNGS Std PCB vs No-PCB)
    ft_lngs_pcb = lngs.total_flux_cm2_s(INTERNAL_RADIOPURITY_BENCHMARKS["pcb_standard"]["flux_cm2_s"])
    ft_lngs_nopcb = lngs.total_flux_cm2_s(INTERNAL_RADIOPURITY_BENCHMARKS["no_pcb_switch"]["flux_cm2_s"])
    ft_surf_pcb = surf_pb.total_flux_cm2_s(INTERNAL_RADIOPURITY_BENCHMARKS["pcb_standard"]["flux_cm2_s"])

    def _eval_pair(**kw) -> Dict:
        r_surf = solve_ftqc_ceiling(300.0, 1.0e7, ft_surf_pcb, "B_sfq_4K", "engineering", pa, "xu_4_1_2", p_fail_loc_fn=loc_bayes_fn, **kw)
        r_pcb = solve_ftqc_ceiling(lngs.T_env_K, 1.0e7, ft_lngs_pcb, "B_sfq_4K", "engineering", pa, "xu_4_1_2", p_fail_loc_fn=loc_bayes_fn, **kw)
        r_clean = solve_ftqc_ceiling(lngs.T_env_K, 1.0e7, ft_lngs_nopcb, "B_sfq_4K", "engineering", pa, "xu_4_1_2", p_fail_loc_fn=loc_bayes_fn, **kw)
        return {
            "surface_pb_pcb": r_surf["C_T_continuous"],
            "lngs_pcb": r_pcb["C_T_continuous"],
            "lngs_nopcb": r_clean["C_T_continuous"],
            "lngs_vs_surface_pcb_ratio": r_pcb["C_T_continuous"] / max(r_surf["C_T_continuous"], 1e-12),
            "nopcb_vs_pcb_lngs_ratio": r_clean["C_T_continuous"] / max(r_pcb["C_T_continuous"], 1e-12),
        }

    base_sens = _eval_pair(eta_cat=1.0)
    sensitivity_rows = [
        {
            "param": "eta_cat",
            "label": r"Chip-erasure fraction $\eta_{\mathrm{cat}}$ ($0.1 \leftrightarrow 1.0$)",
            "favorable_desc": "eta_cat = 0.1",
            "adverse_desc": "eta_cat = 1.0 (baseline)",
            "favorable": _eval_pair(eta_cat=0.1),
            "baseline": base_sens,
            "adverse": base_sens,
            "extra_eta_0p01": _eval_pair(eta_cat=0.01),
        },
        {
            "param": "f_hw",
            "label": r"Burst conversion $f_{\mathrm{hw}}$ ($0.1\times \leftrightarrow 10\times$)",
            "favorable_desc": "0.1x f_hw (2.8e-4)",
            "adverse_desc": "10x f_hw (2.8e-2)",
            "favorable": _eval_pair(eta_cat=1.0, mitigation_factor=0.1 * WILLOW_MITIGATION_FACTOR),
            "baseline": base_sens,
            "adverse": _eval_pair(eta_cat=1.0, mitigation_factor=10.0 * WILLOW_MITIGATION_FACTOR),
        },
        {
            "param": "qubit_pitch",
            "label": r"Qubit pitch $a_{\mathrm{pitch}}$ ($0.5\,\mathrm{mm} \leftrightarrow 2.0\,\mathrm{mm}$)",
            "favorable_desc": "0.5 mm (0.25x area)",
            "adverse_desc": "2.0 mm (4x area)",
            "favorable": _eval_pair(eta_cat=1.0, qubit_pitch_mm=0.5),
            "baseline": base_sens,
            "adverse": _eval_pair(eta_cat=1.0, qubit_pitch_mm=2.0),
        },
        {
            "param": "tau_rec_scale",
            "label": r"Recovery window $\tau_{\mathrm{rec}}$ ($0.25\times \leftrightarrow 2.0\times$)",
            "favorable_desc": "0.25x (Knill/parallel)",
            "adverse_desc": "2.0x slower links",
            "favorable": _eval_pair(eta_cat=1.0, tau_rec_scale=0.25),
            "baseline": base_sens,
            "adverse": _eval_pair(eta_cat=1.0, tau_rec_scale=2.0),
        },
        {
            "param": "eps_tot",
            "label": r"Target failure budget $\varepsilon_{\mathrm{tot}}$ ($10^{-1} \leftrightarrow 10^{-3}$)",
            "favorable_desc": "eps_tot = 1e-1",
            "adverse_desc": "eps_tot = 1e-3",
            "favorable": _eval_pair(eta_cat=1.0, eps_tot_budget=1.0e-1),
            "baseline": base_sens,
            "adverse": _eval_pair(eta_cat=1.0, eps_tot_budget=1.0e-3),
        },
    ]

    payload = {
        "metadata": {
            "paper": "Coupled Radiopurity/Stress, Modular Erasure, and Cryogenic Bounds for Superconducting FTQC",
            "version": "2.2.0",
            "paper_a_stim_anchor": pa,
            "baseline_mode": "dual_basis_X_plus_Z",
            "parallelism_mode": "exact_integer_floor",
            "xu_model": "ancilla_inclusive_coincidence_and_SM_Table_S1_tau_rec_of_d",
            "k_active_default": K_ACTIVE_DEFAULT,
        },
        "lockout_table_1MW": lockout_table_1mw,
        "lockout_table_10MW": lockout_table_10mw,
        "phase_grid_2d": {
            "phi_ext_grid": [float(x) for x in phi_ext_grid],
            "phi_int_grid": [float(x) for x in phi_int_grid],
            "P_env_eng_W": 1.0e7,
            "P_env_nbti_W": 1.0e6,
            "P_env_carnot_W": 1.0e6,
            "xu412_eng_cryo_10mw": grid_xu412_eng_cryo_ss_10mw,
            "xu412_eng_sfq_10mw": grid_xu412_eng_sfq_ss_10mw,
            "xu412_eng_cryo_nbti_1mw": grid_xu412_eng_cryo_nbti_1mw,
            "xu412_carnot_sfq_1mw": grid_xu412_carnot_sfq_1mw,
        },
        "catastrophic_bifurcation": bifurcation,
        "tau_rec_sensitivity": tau_scan,
        "power_scaling": {"P_env_grid_W": p_env_grid, "curves": power_curves},
        "cryostat_dual_envelope": cryo_table,
        "parameter_sensitivity": sensitivity_rows,
    }
    out_path = project_root / "data" / "coupled_ftqc_v2_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Paper B v2.2 coupled phase diagrams -> {out_path}")
    return payload


if __name__ == "__main__":
    run_all_v2_phase_diagrams()
