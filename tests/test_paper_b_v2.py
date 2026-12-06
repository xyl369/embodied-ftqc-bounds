"""
Automated Regression & Consistency Guard Suite for Paper B v2.2.0
=================================================================
Verifies stabilizer-valid modular codes, Xu et al. (2022) p. 3 ancilla-inclusive coincidence
prefactors & SM p. 9 Table S1 tau_rec(d) scaling, Cardani + mechanical stress benchmarks
(without unshielded PCB double-counting), sub-4K interconnect split (Krinner SS coax vs.
Saadatmand NbTi), 5-parameter sensitivity analysis, and clean Physical Review prose / BibTeX hygiene.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from src.coupled_ftqc_bounds import (
    LITINSKI_T_CYCLES_COEFF,
    compute_tau_rec_s,
    modular_code_spec,
)
from src.cryostat_model import (
    HARDWARE_TIERS,
    compute_cryostat_power_per_qubit,
    stage_work_factor,
)
from src.environments import (
    CARDANI_CHIP_AREA_CM2,
    INTERNAL_RADIOPURITY_BENCHMARKS,
    get_site_benchmarks,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "coupled_ftqc_v2_results.json"
TEX_PATH = ROOT / "manuscript" / "main.tex"
BIB_PATH = ROOT / "manuscript" / "references.bib"


def test_stabilizer_valid_modular_codes_and_xu_table_s1():
    with pytest.raises(ValueError):
        modular_code_spec("erasure_13_11_2")

    s4 = modular_code_spec("xu_4_1_2")
    s7 = modular_code_spec("xu_7_1_3")
    assert s4["m_mod"] == 6.0 and abs(s4["coinc_factor_per_tile"] - 20.0) < 1e-12
    assert s7["m_mod"] == 9.0 and abs(s7["coinc_factor_per_tile"] - 224.0) < 1e-12

    lifetime_4_hr = 1.0 / (s4["coinc_factor_per_tile"] * (0.1 ** 2) * 270e-6) / 3600.0
    lifetime_7_days = 1.0 / (s7["coinc_factor_per_tile"] * (0.1 ** 3) * (1000e-6 ** 2)) / 86400.0
    assert 5.0 < lifetime_4_hr < 5.3
    assert 51.0 < lifetime_7_days < 52.5

    assert abs(compute_tau_rec_s("xu_4_1_2", 10, t_cyc_s=0.6e-6, t_ncx_s=0.3e-6) - 264e-6) < 1e-9
    assert abs(compute_tau_rec_s("xu_7_1_3", 10, t_cyc_s=0.6e-6, t_ncx_s=0.3e-6) - 1014e-6) < 1e-9
    assert abs(compute_tau_rec_s("xu_4_1_2", 30) / compute_tau_rec_s("xu_4_1_2", 10) - 3.0) < 1e-12

    for cname in ("even_4_2_2", "even_12_10_2"):
        sp = modular_code_spec(cname)
        assert sp["n_data"] % 2 == 0


def test_cardani_and_unshielded_de_duplication():
    assert abs(CARDANI_CHIP_AREA_CM2 - 0.833) < 1e-6
    pcb = INTERNAL_RADIOPURITY_BENCHMARKS["pcb_standard"]["flux_cm2_s"]
    stress = INTERNAL_RADIOPURITY_BENCHMARKS["unisolated_mech_stress"]["flux_cm2_s"]
    assert 5.4e-3 < pcb < 5.5e-3
    assert 1.19e-2 < stress < 1.21e-2

    # Unshielded surface external flux + standard PCB internal flux reproduces Harrington total (1.67e-2 / 0.171)
    surf = next(s for s in get_site_benchmarks() if s.key == "surface_unshielded")
    assert abs(surf.total_flux_cm2_s(pcb) - (1.67e-2 / 0.171)) < 1e-6


def test_dual_envelope_and_nbti_interconnect_physics():
    w_mxc = stage_work_factor(300.0, 0.020, "engineering")
    assert 8.05e8 < w_mxc < 8.15e8
    assert abs(stage_work_factor(300.0, 4.0, "engineering") - 1000.0) < 1e-6

    p_cryo_ss = compute_cryostat_power_per_qubit(300.0, "B_cryocmos_4K", "engineering").total_power_W_per_q
    p_cryo_nbti = compute_cryostat_power_per_qubit(300.0, "B_cryocmos_4K_nbti", "engineering").total_power_W_per_q
    p_sfq_ss = compute_cryostat_power_per_qubit(300.0, "B_sfq_4K", "engineering").total_power_W_per_q
    p_sfq_nbti = compute_cryostat_power_per_qubit(300.0, "B_sfq_4K_nbti", "engineering").total_power_W_per_q
    assert p_cryo_ss / p_cryo_nbti > 12.0
    assert p_sfq_ss / p_sfq_nbti > 9.0

    Ts = [20.0, 30.0, 45.0, 50.0, 77.0, 100.0, 200.0, 300.0]
    for cm in ("engineering", "carnot_20pct"):
        for tier in ("B_cryocmos_4K", "B_sfq_4K", "B_cryocmos_4K_nbti", "B_sfq_4K_nbti"):
            assert tier in HARDWARE_TIERS
            ps = [compute_cryostat_power_per_qubit(T, tier, cm).total_power_W_per_q for T in Ts]
            assert all(ps[i] <= ps[i + 1] for i in range(len(ps) - 1)), f"Non-monotonic {cm}/{tier}: {ps}"


def test_litinski_table1_anchor():
    assert abs(LITINSKI_T_CYCLES_COEFF - 63.0 / 22.0) < 1e-12


def test_lockout_and_parameter_sensitivity():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    assert data["metadata"]["version"] == "2.2.0"
    assert len(data["parameter_sensitivity"]) == 5

    tab1 = data["lockout_table_1MW"]
    tab10 = data["lockout_table_10MW"]

    def _get(tab, site, rp, key):
        return [r for r in tab if r["site_key"] == site and r["radiopurity_key"] == rp][0]["results"][key]

    xu1_ss = _get(tab1, "deep_lngs", "no_pcb_switch", "engineering__B_cryocmos_4K__xu_4_1_2")
    e12_1_ss = _get(tab1, "deep_lngs", "no_pcb_switch", "engineering__B_cryocmos_4K__even_12_10_2")
    xu1_nbti = _get(tab1, "deep_lngs", "no_pcb_switch", "engineering__B_cryocmos_4K_nbti__xu_4_1_2")
    assert xu1_ss["d_opt"] <= 13 and xu1_ss["C_T"] < 1e4
    assert e12_1_ss["d_opt"] >= 25 and e12_1_ss["C_T"] > 5e7
    assert xu1_nbti["d_opt"] >= 33 and xu1_nbti["C_T"] > 5e10

    c_surf_pcb = _get(tab10, "surface_pb_cu", "pcb_standard", "engineering__B_sfq_4K__xu_4_1_2")["C_T"]
    c_lngs_pcb = _get(tab10, "deep_lngs", "pcb_standard", "engineering__B_sfq_4K__xu_4_1_2")["C_T"]
    c_lngs_stress = _get(tab10, "deep_lngs", "unisolated_mech_stress", "engineering__B_sfq_4K__xu_4_1_2")["C_T"]
    c_lngs_nopcb = _get(tab10, "deep_lngs", "no_pcb_switch", "engineering__B_sfq_4K__xu_4_1_2")["C_T"]
    assert c_lngs_pcb / c_surf_pcb < 20.0
    assert c_lngs_nopcb / c_lngs_pcb > 200.0
    assert c_lngs_nopcb / c_lngs_stress > 500.0


def test_manuscript_and_bibtex_hygiene():
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    assert all(ord(c) < 128 for c in tex), "Non-ASCII char in Paper B main.tex"
    assert all(ord(c) < 128 for c in bib), "Non-ASCII char in Paper B references.bib"

    for banned in (
        "VMAD", "vmad", "[[13,11,2]]", "[[13, 11, 2]]", "ICESat", "Diviner", "Lloyd",
        "crushes", "200\\times", "Paper~B", "Paper B", "v2.1", "v2.2", "50\\,\\mathrm{K} jump",
        "50\\,\\mathrm{K} step", "B\\_cryocmos", "B\\_sfq", "Crucially", "forensic", "crisp",
        "verbatim", "T-gates/yr",
    ):
        assert banned not in tex, f"Found banned/imprecise token {banned!r} in Paper B main.tex"

    cleaned = re.sub(r"\\!|[a-zA-Z0-9]+(?:![a-zA-Z0-9]+)+|\{!\}|(?:\)|[0-9])!", "", tex)
    assert "!" not in cleaned, "Found exclamation mark in Paper B prose"
    assert re.search(r"(?<!`)`[^`'\n]+`(?!')", tex) is None, "Found stray markdown code span in Paper B main.tex"

    assert "021025" in bib and "Kono2024NatComm" in bib and "AnthonyPetersen2024" in bib

    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited_keys = set()
    for m in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex):
        cited_keys.update(k.strip() for k in m.split(","))
    assert cited_keys == bib_keys, f"Mismatch cited vs bib: missing={cited_keys-bib_keys}, unused={bib_keys-cited_keys}"

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert m_abs is not None
    assert len(m_abs.group(1).strip()) <= 1850


def test_repository_metadata_and_release_integrity():
    zenodo_meta = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert zenodo_meta["version"] == "2.2.0"
    assert zenodo_meta["license"] == "MIT"

    cff_txt = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert 'version: "2.2.0"' in cff_txt
    assert 'doi: "10.5281/zenodo.24885016"' in cff_txt
    assert "https://github.com/xyl369/embodied-ftqc-bounds" in cff_txt

    # Ensure zero machine-specific hardcoded paths in src/ (cross-machine reproducibility)
    for py_file in sorted((ROOT / "src").glob("*.py")):
        src_txt = py_file.read_text(encoding="utf-8")
        assert "/Users/" not in src_txt and "/home/" not in src_txt, f"Hardcoded local path in {py_file.name}"

    assert (ROOT / "data" / "companion_stim_calibration.json").exists()

    sums_path = ROOT / "dist" / "SHA256SUMS.txt"
    if sums_path.exists():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected_hash, filename = line.split(None, 1)
            target = ROOT / "dist" / filename.strip()
            assert target.exists(), f"Missing release artifact: {filename}"
            actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            assert actual_hash == expected_hash, f"SHA-256 mismatch for {filename}"
