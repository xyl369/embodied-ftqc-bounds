"""
Automated Regression & Consistency Guard Suite for Paper B v2.0
===============================================================
Verifies stabilizer-valid modular codes (rejecting odd-n [[13,11,2]]), Cardani Table 4
internal PCB calibration, dual-envelope monotonic cryostat physics (no 50 K jump),
micro-macro Paper A Stim coupling, and BibTeX/manuscript hygiene.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.coupled_ftqc_bounds import (
    LITINSKI_T_CYCLES_COEFF,
    modular_code_spec,
)
from src.cryostat_model import (
    compute_cryostat_power_per_qubit,
    stage_work_factor,
)
from src.environments import (
    CARDANI_CHIP_AREA_CM2,
    INTERNAL_RADIOPURITY_BENCHMARKS,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "coupled_ftqc_v2_results.json"
TEX_PATH = ROOT / "manuscript" / "main.tex"
BIB_PATH = ROOT / "manuscript" / "references.bib"


def test_stabilizer_valid_modular_codes_only():
    # Odd-n [[13,11,2]] MUST NOT exist
    with pytest.raises(ValueError):
        modular_code_spec("erasure_13_11_2")

    # Xu et al. (PRL 2022) verbatim specs
    s4 = modular_code_spec("xu_4_1_2")
    assert s4["m_mod"] == 6.0 and abs(s4["default_tau_rec_s"] - 270e-6) < 1e-12
    s7 = modular_code_spec("xu_7_1_3")
    assert s7["m_mod"] == 9.0 and abs(s7["default_tau_rec_s"] - 1000e-6) < 1e-12

    # Even-n variants strictly even
    for cname in ("even_4_2_2", "even_12_10_2"):
        sp = modular_code_spec(cname)
        assert sp["n_data"] % 2 == 0


def test_cardani_table4_pcb_calibration():
    # Cardani EPJC 2023 Table 4: 4.52 mHz on 11.9 x 7 mm^2 = 0.833 cm^2
    assert abs(CARDANI_CHIP_AREA_CM2 - 0.833) < 1e-6
    pcb = INTERNAL_RADIOPURITY_BENCHMARKS["pcb_standard"]["flux_cm2_s"]
    assert abs(pcb - (4.52e-3 / 0.833)) < 1e-8
    assert 5.4e-3 < pcb < 5.5e-3


def test_dual_envelope_cryostat_monotonic_and_anchored():
    # Fellous-Asiani 2023 App. E at 20 mK: 3.24e5 * (1 - 0.02/300) / 0.02^2 = 8.10e8 W/W
    w_mxc = stage_work_factor(300.0, 0.020, "engineering")
    assert 8.05e8 < w_mxc < 8.15e8
    # Saadatmand 2026 at 4 K: 1000 W/W
    assert abs(stage_work_factor(300.0, 4.0, "engineering") - 1000.0) < 1e-6

    # Strict monotonicity in T_env across [20 K, 300 K] (ZERO 50 K jump!)
    Ts = [20.0, 30.0, 45.0, 50.0, 55.0, 100.0, 200.0, 300.0]
    for cm in ("engineering", "carnot_20pct"):
        for tier in ("B_cryocmos_4K", "B_sfq_4K"):
            ps = [compute_cryostat_power_per_qubit(T, tier, cm).total_power_W_per_q for T in Ts]
            assert all(ps[i] <= ps[i + 1] for i in range(len(ps) - 1)), f"Non-monotonic {cm}/{tier}: {ps}"


def test_litinski_table1_anchor():
    # Litinski 2019 Table 1: 22 d^2 * 2.86364 d = 63 d^3; 15-to-1 check
    assert abs(LITINSKI_T_CYCLES_COEFF - 63.0 / 22.0) < 1e-12


def test_radiopurity_lockout_and_bifurcation_results():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    tab1 = data["lockout_table_1MW"]
    tab10 = data["lockout_table_10MW"]

    def _get(tab, site, rp, key):
        return [r for r in tab if r["site_key"] == site and r["radiopurity_key"] == rp][0]["results"][key]

    # 1. 1 MW Engineering Power Wall: Xu [[4,1,2]] (m_mod=6) Cryo-CMOS is trapped at d<=13 (<1e4 T-gates),
    #    whereas high-rate even-n [[12,10,2]] (m_mod=1.4) breaks past the wall (>1e8 T-gates)!
    xu1 = _get(tab1, "deep_lngs", "no_pcb_switch", "engineering__B_cryocmos_4K__xu_4_1_2")
    e12_1 = _get(tab1, "deep_lngs", "no_pcb_switch", "engineering__B_cryocmos_4K__even_12_10_2")
    assert xu1["d_opt"] <= 13 and xu1["C_T"] < 1e4
    assert e12_1["d_opt"] >= 25 and e12_1["C_T"] > 1e8

    # 2. Radiopurity Lockout: Standard Cardani PCB locks LNGS within <20x of Surface+Pb;
    #    removing PCB unlocks >50x at 10 MW Eng SFQ (reaching Power-Limited wall!) and >1000x at 1 MW 20% Carnot!
    c_surf_pcb = _get(tab10, "surface_pb_cu", "pcb_standard", "engineering__B_sfq_4K__xu_4_1_2")["C_T"]
    c_lngs_pcb = _get(tab10, "deep_lngs", "pcb_standard", "engineering__B_sfq_4K__xu_4_1_2")["C_T"]
    c_lngs_nopcb = _get(tab10, "deep_lngs", "no_pcb_switch", "engineering__B_sfq_4K__xu_4_1_2")["C_T"]
    assert c_lngs_pcb / c_surf_pcb < 20.0, "Standard PCB must lock out deep underground gain!"
    assert c_lngs_nopcb / c_lngs_pcb > 50.0, "Removing PCB must unlock LNGS to the 10 MW Power-Limited wall!"

    c_car_pcb = _get(tab1, "deep_lngs", "pcb_standard", "carnot_20pct__B_sfq_4K__xu_4_1_2")["C_T"]
    c_car_nopcb = _get(tab1, "deep_lngs", "no_pcb_switch", "carnot_20pct__B_sfq_4K__xu_4_1_2")["C_T"]
    assert c_car_nopcb / c_car_pcb > 1000.0, "Under 20% Carnot envelope, PCB removal must unlock >1000x gain!"


def test_manuscript_and_bibtex_hygiene():
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    assert all(ord(c) < 128 for c in tex), "Non-ASCII char in Paper B main.tex"
    assert all(ord(c) < 128 for c in bib), "Non-ASCII char in Paper B references.bib"

    # Zero carryover VMAD / invalid code / hype tokens
    for banned in ("VMAD", "vmad", "[[13,11,2]]", "[[13, 11, 2]]", "ICESat", "Diviner", "Lloyd", "crushes", "200\\times"):
        assert banned not in tex, f"Found banned token {banned!r} in Paper B v2.0 main.tex"
    cleaned = re.sub(r"\\!|[a-zA-Z0-9]+(?:![a-zA-Z0-9]+)+|\{!\}", "", tex)
    assert "!" not in cleaned, "Found exclamation mark in Paper B prose"

    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited_keys = set()
    for m in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex):
        cited_keys.update(k.strip() for k in m.split(","))
    assert cited_keys == bib_keys, f"Mismatch cited vs bib: missing={cited_keys-bib_keys}, unused={bib_keys-cited_keys}"

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert m_abs is not None
    assert len(m_abs.group(1).strip()) <= 1900
