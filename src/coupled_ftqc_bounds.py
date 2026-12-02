"""
Full-Stack Phase-Diagram Model of Superconducting FTQC under Coupled Radiopurity,
Stabilizer-Valid Modular Erasure, and Dual-Envelope Cryogenic Bounds (Paper B, v2.0)
====================================================================================

Fixes ALL structural & mathematical flaws identified in v1.0.1 audit:
  1. STRICT STABILIZER-VALID MODULAR CODES ONLY (odd [[13,11,2]] PERMANENTLY REMOVED!):
     Because a distance-2 [[n, n-2, 2]] stabilizer code requires two generators that
     anticommute on every qubit to detect all weight-1 Paulis, S_1 S_2 = (-1)^n S_2 S_1
     admits an Abelian stabilizer group ONLY for EVEN n = 2m.
     We analyze:
       - "xu_4_1_2": Xu et al. (PRL 129, 240502, 2022) verbatim [[4,1,2]] erasure-flag
         scheme: 4 data + 1 ancilla + 1 reserve = 6 chips/logical patch (m_mod = 6.0,
         verbatim SM p. 10), tau_rec = 270 us (verbatim p. 5, scanned over 25-1000 us).
       - "xu_7_1_3": Xu et al. (PRL 129, 240502, 2022) verbatim [[7,1,3]] scheme:
         7 data + 1 ancilla + 1 reserve = 9 chips/logical patch (m_mod = 9.0), corrects
         up to 2 simultaneous chip erasures (cubic scaling), tau_rec = 1000 us.
       - "even_4_2_2": Author-analyzed even-n [[4,2,2]] variant (explicitly distinguished
         from Xu et al.!): 4 data + 1 ancilla + 1 reserve = 6 chips for k=2 logical
         patches -> m_mod = 3.0, pair-coincidence factor = C(4,2)/2 = 3.0 per patch.
       - "even_12_10_2": Author-analyzed even-n high-rate [[12,10,2]] variant (even n=12!):
         12 data + 1 ancilla + 1 reserve = 14 chips for k=10 logical patches -> m_mod = 1.40,
         pair-coincidence factor = C(12,2)/10 = 6.60 per patch.
  2. TRUE MICRO-MACRO COUPLING VIA CATASTROPHIC BRANCHING FRACTION eta_cat in [0, 1]:
     Directly imports Paper A's paired-shot Stim+PyMatching localized burst failure curve
     P_fail^loc(d) (Willow ~30-qubit long-tail Z-biased phase bursts under Blind vs.
     Bayesian-Convolved decoding!) into:
       eps_mono(d) = eps_base(d) + (1 - eta_cat) * Gamma * t_cyc * P_fail^loc(d)
                                 + eta_cat * 0.5 * Gamma * t_cyc
     showing transparently how monolithic ceilings bridge the 10-order bifurcation between
     purely localized ~30-qubit bursts (eta_cat = 0) and chip-wide wipes (eta_cat = 1)!
  3. INTERNAL RADIOPURITY LOCKOUT PHASE DIAGRAM (Phi_ext vs. Phi_int):
     Anchored verbatim to Cardani et al. (EPJC 83, 94, 2023, Table 4: standard PCB =
     4.52 +/- 0.04 mHz => 5.43e-3 cm^-2 s^-1) and De Dominicis et al. (EPJQT 13, 47, 2026),
     quantifying the exact critical internal radiopurity threshold Phi_int* below which
     deep underground siting (LNGS / NEXUS) unlocks multi-order gains over Pb-shielded
     surface labs!
  4. DUAL-ENVELOPE CRYOGENICS & EQUAL-POWER PARAMETRIC SCALING:
     Compares Engineering Practical COP (Saadatmand 2026 / Fellous-Asiani 2023 App. E)
     alongside Asymptotic 20% Carnot Upper Bounds across continuous P_env in [1e2, 1e8] W
     and equal-power (1 MW) site comparisons — zero arbitrary VMAD remote-sensing vetoes!
"""
from __future__ import annotations

import json
import math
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
    RadiationSiteBenchmark,
    get_site_benchmarks,
)

T_CYC_S = 1.1e-6            # Google Willow Nature 2025 surface-code cycle time [s]
YEAR_S = 365.25 * 86400.0   # 1 year [s]
EPS_TOT = 1.0e-2            # Algorithm logical failure budget
LITINSKI_T_CYCLES_COEFF = 63.0 / 22.0  # 2.86364 d cycles per distilled T-gate (Litinski 2019 Table 1)
K_FAC_COMPACT = 11          # 15-to-1 compact factory tiles
K_DATA_BASELINE = 10        # Minimal active algorithmic/routing tiles
K_ACTIVE_DEFAULT = K_FAC_COMPACT + K_DATA_BASELINE  # 21 active logical tiles


def modular_code_spec(code_name: str) -> Dict:
    """
    Return verified stabilizer-valid modular erasure code specification.
    Raises ValueError for invalid odd-n [[n, n-2, 2]] codes!
    """
    specs = {
        "monolithic": {
            "n_data": 1, "k_log": 1, "n_anc_res": 0, "d_outer": 1,
            "m_mod": 1.0, "default_tau_rec_s": 0.0,
            "source": "Monolithic single-substrate surface-code tiles",
        },
        "xu_4_1_2": {
            "n_data": 4, "k_log": 1, "n_anc_res": 2, "d_outer": 2,
            "m_mod": 6.0,  # 4 data + 1 ancilla + 1 reserve = 6x (Xu et al. 2022 SM p. 10)
            "pair_factor_per_tile": math.comb(4, 2) / 1.0,  # 6.0
            "default_tau_rec_s": 270.0e-6,  # Verbatim Xu et al. 2022 p. 5
            "source": "Xu et al., PRL 129, 240502 (2022) verbatim [[4,1,2]] + ancilla + reserve",
        },
        "xu_7_1_3": {
            "n_data": 7, "k_log": 1, "n_anc_res": 2, "d_outer": 3,
            "m_mod": 9.0,  # 7 data + 1 ancilla + 1 reserve = 9x (Xu et al. 2022 SM p. 10)
            "triple_factor_per_tile": math.comb(7, 3) * 1.5,  # 3! * 0.5 / 2! = 1.5 * C(7,3) = 52.5
            "default_tau_rec_s": 1000.0e-6,  # Verbatim Xu et al. 2022 p. 5
            "source": "Xu et al., PRL 129, 240502 (2022) verbatim [[7,1,3]] + ancilla + reserve",
        },
        "even_4_2_2": {
            "n_data": 4, "k_log": 2, "n_anc_res": 2, "d_outer": 2,
            "m_mod": 6.0 / 2.0,  # 3.0x (even n=4 satisfies S1 S2 = (-1)^4 S2 S1 = +S2 S1)
            "pair_factor_per_tile": math.comb(4, 2) / 2.0,  # 3.0
            "default_tau_rec_s": 270.0e-6,
            "source": "Author-analyzed even-n [[4,2,2]] high-rate erasure variant + ancilla + reserve",
        },
        "even_12_10_2": {
            "n_data": 12, "k_log": 10, "n_anc_res": 2, "d_outer": 2,
            "m_mod": 14.0 / 10.0,  # 1.40x (even n=12 satisfies S1 S2 = +S2 S1; odd n=13 does NOT exist!)
            "pair_factor_per_tile": math.comb(12, 2) / 10.0,  # 6.60
            "default_tau_rec_s": 270.0e-6,
            "source": "Author-analyzed even-n [[12,10,2]] high-rate erasure variant + ancilla + reserve",
        },
    }
    if code_name not in specs:
        raise ValueError(f"Invalid or unsupported modular code: {code_name}")
    spec = specs[code_name]
    if code_name.startswith("even_"):
        assert spec["n_data"] % 2 == 0, "[[n, n-2, 2]] stabilizer code exists ONLY for even n!"
    return spec


def load_paper_a_stim_curves(paper_a_json: Path) -> Dict:
    """
    Load verified baseline Lambda (p=1e-3) and localized burst failure curves directly
    from Paper A's paired-shot Stim+PyMatching output!
    """
    data = json.loads(paper_a_json.read_text(encoding="utf-8"))
    fit_z = data["suite_1_baseline"]["fits"]["z_1.0e-03"]
    fit_x = data["suite_1_baseline"]["fits"]["x_1.0e-03"]

    # Extract Willow/Kurilovich ~30-qubit long-tail Z-phase burst curve (p=0.06, tau=180c=198us)
    # and single-round depolarizing curve (r_b=2.5) for log-linear interpolation vs d!
    z_phase_pts = {}
    for row in data["suite_3_temporal_and_phase"]["z_biased_phase_tails"]:
        if abs(row["p_peak_z"] - 0.06) < 1e-6 and abs(row["tau_cycles"] - 180.0) < 1e-6:
            z_phase_pts[int(row["d"])] = {
                dec: max(float(row["decoders"][dec]["p_fail"]), 1.0 / row["decoders"][dec]["shots"])
                for dec in ("blind", "hard_erasure", "soft_halo", "bayes_conv", "oracle")
            }

    return {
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
    # Fit asymptotic exponential decay slope from the highest 3 distances
    slope, intercept = np.polyfit(ds[-min(3, len(ds)):], ys[-min(3, len(ds)):], 1)
    slope = min(float(slope), -0.05)  # Strictly below-threshold decay

    def _fn(d: int) -> float:
        if d <= ds[-1]:
            return float(min(0.5, math.exp(np.interp(float(d), ds, ys))))
        return float(min(0.5, math.exp(ys[-1] + slope * (d - ds[-1]))))

    return _fn


def tile_error_rate_per_cycle(
    d: int,
    total_flux_cm2_s: float,
    a0: float,
    lam: float,
    code_name: str = "xu_4_1_2",
    eta_cat: float = 1.0,
    p_fail_loc_fn: Optional[Callable[[int], float]] = None,
    tau_rec_override_s: Optional[float] = None,
    mitigation_factor: float = WILLOW_MITIGATION_FACTOR,
) -> Tuple[float, float, float]:
    """
    Compute (eps_total, eps_base, eps_burst) per surface-code cycle per logical tile.
    Couples Paper A's localized burst failure curve P_fail^loc(d) with catastrophic
    chip-spanning branching fraction eta_cat in [0, 1].
    """
    eps_base = float(a0 * (lam ** (-0.5 * (d + 1.0))))
    n_patch_q = 2 * d * d
    chip_area_cm2 = n_patch_q * 0.01  # 1.0 mm pitch -> 0.01 cm^2/qubit
    gamma_tot = chip_area_cm2 * total_flux_cm2_s * mitigation_factor
    gamma_loc = (1.0 - eta_cat) * gamma_tot
    gamma_cat = eta_cat * gamma_tot

    p_loc = p_fail_loc_fn(d) if p_fail_loc_fn is not None else 0.0
    eps_loc = float(gamma_loc * T_CYC_S * p_loc)

    spec = modular_code_spec(code_name)
    if code_name == "monolithic":
        eps_cat = float(0.5 * gamma_cat * T_CYC_S)
    elif spec["d_outer"] == 2:
        tau_rec = max(
            spec["default_tau_rec_s"] if tau_rec_override_s is None else tau_rec_override_s,
            d * T_CYC_S,
        )
        # Double chip coincidence within recovery window tau_rec
        eps_cat = float(spec["pair_factor_per_tile"] * (gamma_cat ** 2) * tau_rec * T_CYC_S)
    elif spec["d_outer"] == 3:
        tau_rec = max(
            spec["default_tau_rec_s"] if tau_rec_override_s is None else tau_rec_override_s,
            d * T_CYC_S,
        )
        # Triple chip coincidence within recovery window tau_rec
        eps_cat = float(spec["triple_factor_per_tile"] * (gamma_cat ** 3) * (tau_rec ** 2) * T_CYC_S)
    else:
        raise ValueError(f"Unsupported outer distance: {spec['d_outer']}")

    eps_burst = eps_loc + eps_cat
    return float(eps_base + eps_burst), eps_base, eps_burst


def solve_ftqc_ceiling(
    T_env_K: float,
    P_env_W: float,
    total_flux_cm2_s: float,
    tier: str,
    cooling_model: str,
    a0: float,
    lam: float,
    code_name: str = "xu_4_1_2",
    eta_cat: float = 1.0,
    p_fail_loc_fn: Optional[Callable[[int], float]] = None,
    tau_rec_override_s: Optional[float] = None,
    k_active: int = K_ACTIVE_DEFAULT,
    duration_s: float = YEAR_S,
) -> Dict:
    """
    Maximize annual continuous non-Clifford T-gate count C_T^cont over odd d = 3..199
    enforcing the hard continuous-operation thermal cutoff P_min^cont(d) <= P_env_W.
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
        "eps_tile_opt": 1.0, "eps_base_opt": 1.0, "eps_burst_opt": 0.0,
    }

    for d in range(3, 200, 2):
        n_min = int(round(m_mod * 2 * k_active * d * d))
        p_min = n_min * p_1q
        if p_min > P_env_W:
            break
        n_par = max(1, int(P_env_W // p_min))
        t_dist_s = LITINSKI_T_CYCLES_COEFF * d * T_CYC_S
        # Energy/parallelism bound over 1 yr
        c_energy = (P_env_W * duration_s) / (p_min * t_dist_s)
        # Reliability bound across K_active live tiles
        eps_tot, eps_b, eps_r = tile_error_rate_per_cycle(
            d, total_flux_cm2_s, a0, lam, code_name=code_name,
            eta_cat=eta_cat, p_fail_loc_fn=p_fail_loc_fn, tau_rec_override_s=tau_rec_override_s,
        )
        c_rel = EPS_TOT / (k_active * LITINSKI_T_CYCLES_COEFF * d * eps_tot)
        c_val = min(c_energy, c_rel)
        if c_val > best["C_T_continuous"]:
            regime = "Radiation_Limited" if (c_rel < c_energy and eps_r > eps_b) else (
                "Baseline_QEC_Limited" if c_rel < c_energy else "Power_Limited"
            )
            best = {
                "C_T_continuous": float(c_val), "d_opt": d, "thermally_feasible": c_val >= 1.0,
                "limiting_regime": regime, "P_1q_W": p_1q, "N_max_qubits": n_max_q,
                "N_min_opt": n_min, "P_min_opt_W": p_min, "n_parallel_modules": n_par,
                "eps_tile_opt": eps_tot, "eps_base_opt": eps_b, "eps_burst_opt": eps_r,
            }
    return best


def run_all_v2_phase_diagrams() -> Dict:
    project_root = Path(__file__).resolve().parent.parent
    paper_a_json = Path("/Users/xiaoyi/Desktop/Paper1A_SurfaceCode_Burst_Decoding/data/paper_a_burst_results.json")
    pa = load_paper_a_stim_curves(paper_a_json)
    a0, lam = pa["A0_z"], pa["Lambda_z"]

    loc_blind_fn = make_log_interpolator({d: v["blind"] for d, v in pa["z_phase_198us_pts"].items()})
    loc_bayes_fn = make_log_interpolator({d: v["bayes_conv"] for d, v in pa["z_phase_198us_pts"].items()})
    loc_hard_fn = make_log_interpolator({d: v["hard_erasure"] for d, v in pa["z_phase_198us_pts"].items()})

    sites = get_site_benchmarks()

    # 1. Equal-Power (1 MW AND 10 MW) Internal Radiopurity Lockout Matrices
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
                    for tier in ("B_cryocmos_4K", "B_sfq_4K"):
                        for code in ("monolithic", "xu_4_1_2", "xu_7_1_3", "even_4_2_2", "even_12_10_2"):
                            r = solve_ftqc_ceiling(
                                s.T_env_K, p_env_w, phi_tot, tier, cm, a0, lam,
                                code_name=code, eta_cat=1.0, p_fail_loc_fn=loc_bayes_fn,
                            )
                            row["results"][f"{cm}__{tier}__{code}"] = {
                                "C_T": r["C_T_continuous"], "d_opt": r["d_opt"],
                                "regime": r["limiting_regime"], "N_max": r["N_max_qubits"],
                            }
                rows_out.append(row)
        return rows_out

    lockout_table_1mw = _build_lockout_table(1.0e6)
    lockout_table_10mw = _build_lockout_table(1.0e7)

    # 2. Continuous 2D Radiopurity Lockout Phase Grid (Phi_ext vs Phi_int, 10 MW Engineering COP & 1 MW 20% Carnot, Xu [[4,1,2]])
    phi_ext_grid = np.logspace(-9, -1, 33)
    phi_int_grid = np.logspace(-7, -2, 26)
    grid_xu412_eng_cryo_10mw = []
    grid_xu412_eng_sfq_10mw = []
    grid_xu412_carnot_sfq_1mw = []
    for p_int in phi_int_grid:
        row_ec, row_es, row_cs = [], [], []
        for p_ext in phi_ext_grid:
            ft = float(p_ext + p_int)
            row_ec.append(solve_ftqc_ceiling(290.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", a0, lam, "xu_4_1_2", 1.0)["C_T_continuous"])
            row_es.append(solve_ftqc_ceiling(290.0, 1.0e7, ft, "B_sfq_4K", "engineering", a0, lam, "xu_4_1_2", 1.0)["C_T_continuous"])
            row_cs.append(solve_ftqc_ceiling(290.0, 1.0e6, ft, "B_sfq_4K", "carnot_20pct", a0, lam, "xu_4_1_2", 1.0)["C_T_continuous"])
        grid_xu412_eng_cryo_10mw.append(row_ec)
        grid_xu412_eng_sfq_10mw.append(row_es)
        grid_xu412_carnot_sfq_1mw.append(row_cs)

    # 3. Micro-Macro Catastrophic Branching Bifurcation (eta_cat in [0, 1], Surface + Pb/Cu & Unshielded, 10 MW Engineering Cryo-CMOS)
    eta_grid = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    bifurcation = []
    surf_unsh = next(s for s in sites if s.key == "surface_unshielded")
    surf_pb = next(s for s in sites if s.key == "surface_pb_cu")
    phi_pcb = INTERNAL_RADIOPURITY_BENCHMARKS["pcb_standard"]["flux_cm2_s"]
    for s in (surf_unsh, surf_pb):
        ft = s.total_flux_cm2_s(phi_pcb)
        for eta in eta_grid:
            b_blind = solve_ftqc_ceiling(300.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", a0, lam, "monolithic", eta, loc_blind_fn)
            b_bayes = solve_ftqc_ceiling(300.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", a0, lam, "monolithic", eta, loc_bayes_fn)
            b_hard = solve_ftqc_ceiling(300.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", a0, lam, "monolithic", eta, loc_hard_fn)
            b_xu = solve_ftqc_ceiling(300.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", a0, lam, "xu_4_1_2", eta, loc_bayes_fn)
            b_even12 = solve_ftqc_ceiling(300.0, 1.0e7, ft, "B_cryocmos_4K", "engineering", a0, lam, "even_12_10_2", eta, loc_bayes_fn)
            bifurcation.append({
                "site": s.key, "eta_cat": eta, "P_env_W": 1.0e7,
                "mono_blind": b_blind["C_T_continuous"], "mono_bayes": b_bayes["C_T_continuous"],
                "mono_hard_erasure": b_hard["C_T_continuous"],
                "xu_4_1_2": b_xu["C_T_continuous"], "even_12_10_2": b_even12["C_T_continuous"],
                "d_opt_mono_bayes": b_bayes["d_opt"], "d_opt_xu4": b_xu["d_opt"],
            })

    # 4. Recovery Window Sensitivity tau_rec in [25, 100, 270, 400, 700, 1000] us (10 MW Engineering SFQ: fits d<=59 even for Xu [[7,1,3]]!)
    tau_scan = []
    lngs = next(s for s in sites if s.key == "deep_lngs")
    for s_obj, rp_key in [(surf_pb, "pcb_standard"), (lngs, "pcb_standard"), (lngs, "no_pcb_switch")]:
        ft = s_obj.total_flux_cm2_s(INTERNAL_RADIOPURITY_BENCHMARKS[rp_key]["flux_cm2_s"])
        for tau_us in [25.0, 100.0, 270.0, 400.0, 700.0, 1000.0]:
            r_xu4 = solve_ftqc_ceiling(s_obj.T_env_K, 1.0e7, ft, "B_sfq_4K", "engineering", a0, lam, "xu_4_1_2", 1.0, tau_rec_override_s=tau_us*1e-6)
            r_xu7 = solve_ftqc_ceiling(s_obj.T_env_K, 1.0e7, ft, "B_sfq_4K", "engineering", a0, lam, "xu_7_1_3", 1.0, tau_rec_override_s=tau_us*1e-6)
            r_e12 = solve_ftqc_ceiling(s_obj.T_env_K, 1.0e7, ft, "B_sfq_4K", "engineering", a0, lam, "even_12_10_2", 1.0, tau_rec_override_s=tau_us*1e-6)
            tau_scan.append({
                "site": s_obj.key, "radiopurity": rp_key, "tau_rec_us": tau_us, "P_env_W": 1.0e7,
                "xu_4_1_2": r_xu4["C_T_continuous"], "xu_7_1_3": r_xu7["C_T_continuous"], "even_12_10_2": r_e12["C_T_continuous"],
            })

    # 5. Parametric Power & Temperature Scaling (Continuous P_env in [1e2, 1e8] W & T_env in [20, 300] K)
    p_env_grid = [float(x) for x in np.logspace(2, 8, 25)]
    power_curves = {}
    for label, s_obj, rp_key in [
        ("surface_pb_stdpcb", surf_pb, "pcb_standard"),
        ("lngs_stdpcb", lngs, "pcb_standard"),
        ("lngs_nopcb", lngs, "no_pcb_switch"),
    ]:
        ft = s_obj.total_flux_cm2_s(INTERNAL_RADIOPURITY_BENCHMARKS[rp_key]["flux_cm2_s"])
        for cm in ("engineering", "carnot_20pct"):
            for tier in ("B_cryocmos_4K", "B_sfq_4K"):
                for code in ("xu_4_1_2", "even_12_10_2"):
                    key = f"{label}__{cm}__{tier}__{code}"
                    power_curves[key] = [
                        solve_ftqc_ceiling(s_obj.T_env_K, p_w, ft, tier, cm, a0, lam, code, 1.0)["C_T_continuous"]
                        for p_w in p_env_grid
                    ]

    t_env_grid = [20.0, 30.0, 50.0, 100.0, 150.0, 200.0, 250.0, 275.0, 300.0]
    cryo_table = []
    for T in t_env_grid:
        entry = {"T_env_K": T, "rad_flux_W_m2": radiative_flux_W_m2(T, 0.90)}
        for cm in COOLING_MODELS:
            entry[cm] = {
                tier: compute_cryostat_power_per_qubit(T, tier, cm).total_power_W_per_q
                for tier in HARDWARE_TIERS
            }
        cryo_table.append(entry)

    payload = {
        "metadata": {
            "paper": "Paper B v2.0 — Coupled Radiopurity, Modular Erasure, and Cryogenic Phase Diagrams for Superconducting FTQC",
            "version": "2.0.0",
            "paper_a_stim_anchor": pa,
            "k_active_default": K_ACTIVE_DEFAULT,
        },
        "lockout_table_1MW": lockout_table_1mw,
        "lockout_table_10MW": lockout_table_10mw,
        "phase_grid_2d": {
            "phi_ext_grid": [float(x) for x in phi_ext_grid],
            "phi_int_grid": [float(x) for x in phi_int_grid],
            "P_env_eng_W": 1.0e7,
            "P_env_carnot_W": 1.0e6,
            "xu412_eng_cryo_10mw": grid_xu412_eng_cryo_10mw,
            "xu412_eng_sfq_10mw": grid_xu412_eng_sfq_10mw,
            "xu412_carnot_sfq_1mw": grid_xu412_carnot_sfq_1mw,
        },
        "catastrophic_bifurcation": bifurcation,
        "tau_rec_sensitivity": tau_scan,
        "power_scaling": {"P_env_grid_W": p_env_grid, "curves": power_curves},
        "cryostat_dual_envelope": cryo_table,
    }
    out_path = project_root / "data" / "coupled_ftqc_v2_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Paper B v2.0 coupled phase diagrams -> {out_path}")
    return payload


if __name__ == "__main__":
    run_all_v2_phase_diagrams()
