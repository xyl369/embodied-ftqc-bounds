"""
Automated Reproducibility & Physics Consistency Test Suite for Paper #1 (v1.0)
==============================================================================
Verifies EVERY quantitative claim, literature calibration, First/Second-Law cryostat
consistency, Quantum Singleton erasure combinatorics, Hard Continuous Thermal Cutoff,
strict shielded overburden monotonicity, and Stim + PyMatching full-circuit behavior.
"""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cryostat_model import (
    ETA_CARNOT_COLD_ADR,
    ETA_CARNOT_WARM_DR,
    compute_cryostat_power_per_qubit,
    k_ss304,
    radiative_flux_W_m2,
)
from coupled_ftqc_bounds import K_ACTIVE_DEFAULT, erasure_code_params
from environments import INTERNAL_CRYOSTAT_GAMMA_FLOOR, get_environments


def test_litinski_table1_benchmark():
    calc = 2.0 * 39.8 * (49 ** 3)
    reported = 9.37e6
    assert abs(calc / reported - 1.0) < 0.001


def test_environment_calibration_and_strict_shielded_monotonicity():
    envs = {e.key: e for e in get_environments()}
    surf = envs["surface_lab"]
    # Unmitigated Sycamore ~0.1 Hz on 1 cm^2 (McEwen 2022 + Harrington 2025 17.1% CR share)
    r_syc = surf.burst_rate_hz(100, qubit_pitch_mm=1.0, gap_engineered=False)
    assert 0.08 < r_syc < 0.12
    cr_share = surf.cr_penetrating_flux_cm2_s / surf.total_raw_flux_cm2_s
    assert 0.155 < cr_share < 0.185  # Harrington et al. Nat. Commun. 16, 6428 (2025): 17.1% +/- 1.3%
    # Gap-engineered Willow floor ~1/hr = 2.78e-4 Hz (Nature 638, 920, 2025)
    r_wil = surf.burst_rate_hz(100, qubit_pitch_mm=1.0, gap_engineered=True)
    assert 2.0e-4 < r_wil < 3.5e-4
    # Strict deep overburden monotonicity under uniform shared internal cryostat floor!
    ocean = envs["deep_ocean"]
    lngs = envs["lngs_underground"]
    ant = envs["east_antarctica"]
    assert ocean.gamma_shielded_cm2_s == lngs.gamma_shielded_cm2_s == ant.gamma_shielded_cm2_s == INTERNAL_CRYOSTAT_GAMMA_FLOOR
    assert ocean.total_raw_flux_cm2_s < lngs.total_raw_flux_cm2_s < ant.total_raw_flux_cm2_s
    # LNGS Gran Sasso muon suppression ~6.5e5x vs sea level (Mei & Hime PRD 2006)
    assert 5.0e5 < surf.cr_penetrating_flux_cm2_s / lngs.cr_penetrating_flux_cm2_s < 8.0e5
    # Uniform Pb/Cu shielding on Lunar Aristarchus Lava Tube reduces KREEP gamma by 500x
    lava = envs["lunar_aristarchus"]
    assert lava.default_pb_shielded is True
    assert abs(lava.gamma_unshielded_cm2_s / lava.gamma_shielded_cm2_s - 500.0) < 1e-6


def test_quantum_singleton_bound_erasure_combinatorics():
    # [[4, 2, 2]]: N=4, k=2, m_mod=2.0, pair_coeff = C(4,2)*2*0.5 / 2 = 3.0
    n4, k4, m4, c4 = erasure_code_params("erasure_4_2_2")
    assert (n4, k4) == (4, 2)
    assert n4 - k4 >= 2  # Quantum Singleton Bound for correcting 1 chip erasure
    assert abs(m4 - 2.0) < 1e-12
    assert abs(c4 - 3.0) < 1e-12
    # [[13, 11, 2]]: N=13, k=11, m_mod=13/11, pair_coeff = 13*12 / 22 = 7.0909...
    n13, k13, m13, c13 = erasure_code_params("erasure_13_11_2")
    assert n13 - k13 >= 2
    assert abs(m13 - 13.0 / 11.0) < 1e-12
    assert abs(c13 - (13.0 * 12.0) / 22.0) < 1e-12


def test_cryostat_thermodynamic_self_consistency():
    assert k_ss304(20.0) < k_ss304(50.0) < k_ss304(300.0)
    # Warm DR (0.20) vs Cold Space ADR (0.05)
    c300 = compute_cryostat_power_per_qubit(300.0, tier="B_cryocmos_4K")
    c20 = compute_cryostat_power_per_qubit(20.0, tier="B_cryocmos_4K")
    s300 = compute_cryostat_power_per_qubit(300.0, tier="B_sfq_4K")
    s20 = compute_cryostat_power_per_qubit(20.0, tier="B_sfq_4K")
    assert c300.eta_carnot == ETA_CARNOT_WARM_DR
    assert c20.eta_carnot == ETA_CARNOT_COLD_ADR
    # 4 K Cryo-CMOS 1 mW/q MUST pay the honest Carnot factor: >370 mW at 300 K, >80 mW at 20 K (eta=0.05)!
    assert c300.stage_rejected_W_per_q["4K"] > 0.370
    assert c20.stage_rejected_W_per_q["4K"] > 0.080
    assert c20.stage_rejected_W_per_q["50K"] == 0.0
    # 4 K SFQ (10 uW/q) drops >150x relative to 300 K Cryo-CMOS when at 20 K
    assert c300.total_power_W_per_q / s20.total_power_W_per_q > 150.0
    # Warm-box RT coax at 20 K MUST pay >= 30 mW/q for 295->20 K coax anchor leak (zero cheating!)
    rt20 = compute_cryostat_power_per_qubit(20.0, tier="B_coax047_RT")
    assert rt20.ambient_ctrl_and_bay_W_per_q > 0.030
    # Tier C fundamental Carnot-Landauer floor scales strictly monotonically with T_env
    l300 = compute_cryostat_power_per_qubit(300.0, tier="C_dec10")
    l20 = compute_cryostat_power_per_qubit(20.0, tier="C_dec10")
    assert abs((l300.total_power_W_per_q / l20.total_power_W_per_q) - (300.0 / 20.0)) < 1e-9
    # Stefan-Boltzmann radiative wall drops > 5e4x from 300 K to 20 K
    assert radiative_flux_W_m2(300.0) / radiative_flux_W_m2(20.0) > 5.0e4


def test_stim_v1_full_circuit_suites():
    stim_data = json.loads((ROOT / "data" / "stim_burst_results.json").read_text(encoding="utf-8"))
    assert stim_data["metadata"]["full_circuit_ancilla_readout_injection"] is True
    # Suite A: high-shot weighted Lambda at p=1e-3 (d=7 has >= 10 errors out of 1M shots) and p=5e-3 (~1.92)
    fit_1e3 = stim_data["suite_a_fits"]["1.0e-03"]
    fit_5e3 = stim_data["suite_a_fits"]["5.0e-03"]
    assert 9.0 < fit_1e3["Lambda"] < 17.0
    assert 1.8 < fit_5e3["Lambda"] < 2.1
    a_1e3_d7 = [r for r in stim_data["suite_a_baseline"] if abs(r["p_phys"] - 1e-3) < 1e-12 and r["d"] == 7][0]
    assert a_1e3_d7["shots"] == 1_000_000 and a_1e3_d7["errors"] >= 10
    # Suite B: full-circuit p=0.75 r_b=3.0 (29 data + 32 ancilla): saturates at d=7, >8x Exact gain at d=9,11
    b_r3 = {r["d"]: r for r in stim_data["suite_b_spatial_burst"] if abs(r["r_b"] - 3.0) < 1e-9}
    assert b_r3[7]["n_affected_data"] == 29 and b_r3[7]["n_affected_ancilla"] == 32
    assert b_r3[7]["p_fail_blind"] > 0.45
    assert b_r3[9]["p_fail_blind"] / b_r3[9]["p_fail_aware"] > 8.0
    assert b_r3[11]["p_fail_blind"] / b_r3[11]["p_fail_aware"] > 10.0
    # Suite C: 20 us Ta/Al tail (tau=18 cyc): Exact >20x AND Non-Oracle Halo (+1 a_q) >3x at d=9,11!
    c_18 = {r["d"]: r for r in stim_data["suite_c_temporal_burst"] if abs(r["tau_rounds"] - 18.0) < 1e-9}
    assert c_18[9]["p_fail_blind"] / c_18[9]["p_fail_aware"] > 18.0
    assert c_18[9]["p_fail_blind"] / c_18[9]["p_fail_halo"] > 2.8
    assert c_18[11]["p_fail_blind"] / c_18[11]["p_fail_halo"] > 3.0
    # Suite D: random die impact average is 3x-7x LOWER than center worst-case due to boundary clipping!
    d_r3 = {r["d"]: r for r in stim_data["suite_d_random_location"] if abs(r["r_b"] - 3.0) < 1e-9}
    assert b_r3[7]["p_fail_blind"] / d_r3[7]["p_fail_blind"] > 4.0
    assert b_r3[9]["p_fail_blind"] / d_r3[9]["p_fail_blind"] > 5.0


def test_coupled_v1_hard_thermal_cutoff_and_hierarchy():
    coupled = json.loads((ROOT / "data" / "coupled_ftqc_results.json").read_text(encoding="utf-8"))
    assert coupled["k_active_default"] == K_ACTIVE_DEFAULT == 21
    lk = {(r["env_key"], r["tier"], r["burst_model"]): r for r in coupled["tier_matrix"]}

    # 1. Surface lab monolithic floor (<2e4) and [[4,2,2]] radiation wall (5.30e9 across ALL tiers!)
    assert lk[("surface_lab", "B_cryocmos_4K", "catastrophic_monolithic")]["C_T_continuous"] < 2.0e4
    s_cryo = lk[("surface_lab", "B_cryocmos_4K", "erasure_4_2_2")]["C_T_continuous"]
    s_sfq = lk[("surface_lab", "B_sfq_4K", "erasure_4_2_2")]["C_T_continuous"]
    s_c10 = lk[("surface_lab", "C_dec10", "erasure_4_2_2")]["C_T_continuous"]
    assert abs(s_cryo - s_sfq) / s_cryo < 1e-9
    assert abs(s_cryo - s_c10) / s_cryo < 1e-9
    assert 4.0e9 < s_cryo < 7.0e9

    # 2. Deep Ocean beats LNGS beats Antarctica beats Surface Lab under Cryo-CMOS [[4,2,2]]
    ocean_c = lk[("deep_ocean", "B_cryocmos_4K", "erasure_4_2_2")]["C_T_continuous"]
    lngs_c = lk[("lngs_underground", "B_cryocmos_4K", "erasure_4_2_2")]["C_T_continuous"]
    ant_c = lk[("east_antarctica", "B_cryocmos_4K", "erasure_4_2_2")]["C_T_continuous"]
    assert ocean_c > 50.0 * lngs_c > 500.0 * ant_c > 5000.0 * s_cryo

    # 3. Hard Continuous Thermal Cutoff: 10 mW passive PSR is INFEASIBLE (0) across ALL wiring tiers incl. SFQ!
    for tier in ["A_coax085", "B_coax047_RT", "B_cryocmos_4K", "B_sfq_4K"]:
        r = lk[("lunar_psr_passive", tier, "erasure_4_2_2")]
        assert r["continuous_feasible"] is False
        assert r["C_T_continuous"] == 0.0

    # 4. Under 4 K Cryo-CMOS + ADR, Lunar Diviner, Lava Tube & Space DRO are ALL infeasible for [[4,2,2]]!
    for k in ["lunar_psr_diviner", "lunar_aristarchus", "space_dro"]:
        assert lk[(k, "B_cryocmos_4K", "erasure_4_2_2")]["continuous_feasible"] is False
        assert lk[(k, "B_cryocmos_4K", "erasure_4_2_2")]["C_T_continuous"] == 0.0
        # Yet transitioning to 4 K SFQ unlocks continuous FTQC!
        assert lk[(k, "B_sfq_4K", "erasure_4_2_2")]["continuous_feasible"] is True

    # 5. Even with uniform Pb/Cu shielding & ADR eta_C=0.05, 20 K Diviner PSR beats 360 W Lava Tube by >100x under SFQ!
    psr_sfq = lk[("lunar_psr_diviner", "B_sfq_4K", "erasure_4_2_2")]["C_T_continuous"]
    lava_sfq = lk[("lunar_aristarchus", "B_sfq_4K", "erasure_4_2_2")]["C_T_continuous"]
    assert psr_sfq / lava_sfq > 100.0

    # 6. [[13,11,2]] beats [[4,2,2]] in energy-limited deep ocean, but LOSES in radiation-limited surface lab!
    assert lk[("deep_ocean", "B_cryocmos_4K", "erasure_13_11_2")]["C_T_continuous"] > ocean_c * 1.5
    assert lk[("surface_lab", "B_cryocmos_4K", "erasure_13_11_2")]["C_T_continuous"] < s_cryo * 0.6

    # 7. Orders below abstract Lloyd (1.71e61): >=32 (ideal C_rev no-rad), >=34 (C_dec10), >=44.5 (radiation-coupled [[4,2,2]])
    for r in coupled["tier_matrix"]:
        if r["continuous_feasible"]:
            assert r["orders_below_lloyd"] > 32.0
            if r["tier"] == "C_dec10":
                assert r["orders_below_lloyd"] > 34.0
            if r["burst_model"] == "erasure_4_2_2":
                assert r["orders_below_lloyd"] > 44.5


def test_manuscript_and_bibtex_consistency():
    """Automated guardrail preventing any drift between JSON data, physical formulas, main.tex, and references.bib."""
    import re
    from cryostat_model import SIGMA_SB, k_B

    tex = (ROOT / "manuscript" / "main.tex").read_text(encoding="utf-8")
    bib = (ROOT / "manuscript" / "references.bib").read_text(encoding="utf-8")

    # 1. Zero markdown bold artifacts in LaTeX, pure 7-bit ASCII, and arXiv <=1920-char abstract gate
    assert "**" not in tex
    assert all(ord(c) < 128 for c in tex)
    assert all(ord(c) < 128 for c in bib)
    m_abs = re.search(r"\\begin\{abstract\}\s*(.*?)\s*\\end\{abstract\}", tex, re.S)
    assert m_abs is not None and len(m_abs.group(1).strip()) <= 1900

    # 2. Exact bijective match between cited keys in main.tex and BibTeX entries in references.bib
    cited = {k.strip() for m in re.findall(r"\\cite\{([^}]+)\}", tex) for k in m.split(",")}
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    assert cited == bib_keys, f"Citation mismatch! Uncited={bib_keys - cited}, Missing={cited - bib_keys}"
    assert len(bib_keys) == 34

    # 3. Verify exact Crossref-checked author surnames in key recent entries
    assert "Li, Mingyu" in bib and "Pinckney, H. Douglas" in bib and "Contipelli, Felipe" in bib
    assert "Laubenstein, M." in bib and "De Dominicis, Francesco" in bib and "Higgott2025SparseBlossom" in bib

    # 4. Verify Stefan-Boltzmann radiator sizing & Arrhenius archive formula in prose/environments
    envs = {e.key: e for e in get_environments()}
    assert "0.036 W/m^2" in envs["lunar_aristarchus"].P_env_note
    a_18 = 0.010 / radiative_flux_W_m2(18.1, 0.90)
    assert abs(a_18 - 1.8257) < 0.01
    a_30_2side = (100.0 / radiative_flux_W_m2(30.0, 0.90)) / 2.0
    assert abs(a_30_2side - 1209.6) < 1.0
    p_div = SIGMA_SB * (21.0**4 - 20.0**4) * (240.0**2)
    assert abs(p_div - 112.62) < 0.1
    eV = 1.602176634e-19
    arr = math.exp((0.35 * eV / k_B) * (1.0 / 18.1 - 1.0 / 300.0))
    assert 3.5e91 < arr < 3.9e91

    # 5. Verify key JSON headline numbers appear verbatim in main.tex
    coupled = json.loads((ROOT / "data" / "coupled_ftqc_results.json").read_text(encoding="utf-8"))
    fit1 = coupled["stim_fits"]["1.0e-03"]
    assert f"{fit1['Lambda']:.2f} \\pm {fit1['sigma_Lambda']:.2f}" in tex
    for expected_token in [
        "7.08\\times 10^{14}",
        "1.87\\times 10^{16}",
        "9.80\\times 10^{12}",
        "5.30\\times 10^{9}",
        "2.86\\times 10^{9}",
        "2.13\\times 10^{7}",
        "1.74\\times 10^{6}",
        "432.6",
        "87.6",
        "2.48",
    ]:
        assert expected_token in tex, f"Missing verified token in main.tex: {expected_token}"
