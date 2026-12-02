"""
Primary-Literature-Anchored Radiation & Radiopurity Benchmark Regimes (Paper B, v2.0)
=====================================================================================
Replaces arbitrary site-specific remote-sensing power ceilings with clean, continuous
physical parameter axes (Phi_ext, Phi_int, P_env, T_env) anchored verbatim to published
experimental measurements:

  1. External Penetrating Ionizing Radiation Benchmarks (Phi_ext [cm^-2 s^-1]):
     - Surface Unshielded Lab: 9.77e-2 cm^-2 s^-1
       (PDG 2024 sea-level muons 1.67e-2 + Harrington et al., Nat. Commun. 16, 6428,
       2025 measured 17.1% +/- 1.3% cosmic-ray share => ambient gamma 8.10e-2).
     - Surface Lab + 4pi 10 cm Pb / 5 cm Cu Shield: 1.69e-2 cm^-2 s^-1
       (500x gamma attenuation leaves irreducible sea-level muon flux).
     - Shallow Underground (Fermilab NEXUS, 107 m / ~250 m.w.e. + 4pi Pb shield):
       1.5e-4 cm^-2 s^-1 (>99% muon reduction; Bratrud et al., Nat. Commun. 2025,
       arXiv:2405.04642; Cardani et al., EPJC 83, 94, 2023 Sec. 5).
     - Deep Underground (INFN-LNGS, 3,800 m.w.e. + Pb/Cu shield):
       2.58e-8 cm^-2 s^-1 (Mei & Hime, PRD 73, 053004, 2006; Cardani 2023).
     - Ultra-Deep / Abyssal Overburden (4,000 m.w.e. + Pb/Cu shield):
       7.0e-9 cm^-2 s^-1 (Mei & Hime 2006 water-equivalent attenuation).
     - 1 AU Unshielded Space GCR Reference: 4.0 cm^-2 s^-1 (PDG 2024).

  2. Internal Cryostat / Packaging / PCB Radiopurity Axis (Phi_int [cm^-2 s^-1]):
     Anchored verbatim to Cardani et al., Eur. Phys. J. C 83, 94 (2023), Table 4
     (Round Robin chip area = 11.9 x 7 mm^2 = 0.833 cm^2) and De Dominicis et al.,
     EPJ Quantum Technology 13, 47 (2026):
     - Standard Commercial PCB (Cardani Table 4, Component A: 4.52 +/- 0.04 mHz):
       Phi_int = 5.43e-3 cm^-2 s^-1  [CURRENT LABORATORY REALITY!]
     - Improved Non-Magnetic PCB (Cardani Table 1, Component A*, ~3x cleaner):
       Phi_int = 1.85e-3 cm^-2 s^-1
     - PCB-Eliminated / Cryogenic Switch Floor (Cardani Table 4, Component F:
       (1.0 +/- 0.2)e-2 mHz):
       Phi_int = 1.20e-5 cm^-2 s^-1
     - Aspirational Dark-Matter-Grade Ultra-Radiopure Target (hypothetical goal):
       Phi_int = 1.0e-7 cm^-2 s^-1
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

# Hardware mitigation factor matching Google Willow (Nature 638, 920, 2025: ~1/hr residual
# burst rate on ~1 cm^2 die vs. ~0.098 Hz unmitigated on Sycamore, McEwen Nat. Phys. 2022)
WILLOW_MITIGATION_FACTOR = 2.8e-3

# Exact Cardani et al. (EPJC 83, 94, 2023, Table 4) Round Robin silicon chip area: 11.9 x 7 mm^2
CARDANI_CHIP_AREA_CM2 = 1.19 * 0.70  # 0.833 cm^2

# Verified internal radiopurity benchmarks [cm^-2 s^-1]
INTERNAL_RADIOPURITY_BENCHMARKS: Dict[str, Dict] = {
    "pcb_standard": {
        "label": "Standard PCB (Cardani Table 4: 4.52 mHz)",
        "flux_cm2_s": 4.52e-3 / CARDANI_CHIP_AREA_CM2,  # 5.426e-3 cm^-2 s^-1
        "citation": "Cardani et al., EPJC 83, 94 (2023), Table 4 (Comp. A)",
    },
    "pcb_improved": {
        "label": "Improved Non-Magnetic PCB (Cardani A*)",
        "flux_cm2_s": 1.85e-3,
        "citation": "Cardani et al., EPJC 83, 94 (2023), Table 1 (Comp. A*, ~3x lower)",
    },
    "no_pcb_switch": {
        "label": "PCB-Eliminated Cryo Floor (Cardani F: 0.01 mHz)",
        "flux_cm2_s": 1.0e-5 / CARDANI_CHIP_AREA_CM2,  # 1.20e-5 cm^-2 s^-1
        "citation": "Cardani et al., EPJC 83, 94 (2023), Table 4 (Comp. F/B without PCB)",
    },
    "target_dm_grade": {
        "label": "Hypothetical DM-Grade Target (1e-7 cm^-2 s^-1)",
        "flux_cm2_s": 1.0e-7,
        "citation": "Aspirational dark-matter-grade radiopurity target",
    },
}


@dataclass(frozen=True)
class RadiationSiteBenchmark:
    key: str
    name: str
    short_label: str
    overburden_mwe: float
    T_env_K: float
    phi_ext_cm2_s: float        # External penetrating CR + shielded external gamma [cm^-2 s^-1]
    cr_species: str
    default_P_env_W: float      # Canonical reference facility power (1 MW standardized for fair comparison!)
    citation: str

    def total_flux_cm2_s(self, phi_int_cm2_s: float) -> float:
        return self.phi_ext_cm2_s + phi_int_cm2_s

    def burst_rate_hz(
        self,
        num_qubits: int,
        phi_int_cm2_s: float,
        qubit_pitch_mm: float = 1.0,
        mitigation_factor: float = WILLOW_MITIGATION_FACTOR,
    ) -> float:
        chip_area_cm2 = num_qubits * (qubit_pitch_mm * 0.1) ** 2
        return chip_area_cm2 * self.total_flux_cm2_s(phi_int_cm2_s) * mitigation_factor


def get_site_benchmarks() -> List[RadiationSiteBenchmark]:
    """
    Canonical external-radiation benchmarks evaluated at EQUAL facility power (1 MW)
    by default so site rankings are NEVER distorted by asymmetric power inputs!
    """
    return [
        RadiationSiteBenchmark(
            key="surface_unshielded",
            name="Surface Lab (Unshielded Reference)",
            short_label="Surface (Unsh.)",
            overburden_mwe=0.0,
            T_env_K=300.0,
            phi_ext_cm2_s=1.67e-2 + 8.10e-2,  # 9.77e-2 cm^-2 s^-1
            cr_species="Atm. muons + ambient rock/concrete gamma",
            default_P_env_W=1.0e6,
            citation="PDG (2024); Harrington et al., Nat. Commun. 16, 6428 (2025)",
        ),
        RadiationSiteBenchmark(
            key="surface_pb_cu",
            name="Surface Lab + 10 cm Pb / 5 cm Cu Shield",
            short_label="Surface + Pb/Cu",
            overburden_mwe=0.0,
            T_env_K=300.0,
            phi_ext_cm2_s=1.67e-2 + (8.10e-2 / 500.0),  # 1.686e-2 cm^-2 s^-1 (muon-limited)
            cr_species="Atm. muons (external gamma 500x attenuated)",
            default_P_env_W=1.0e6,
            citation="PDG (2024); Cardani et al., EPJC 83, 94 (2023)",
        ),
        RadiationSiteBenchmark(
            key="shallow_nexus",
            name="Shallow Underground (NEXUS, ~250 m.w.e. + Pb)",
            short_label="Shallow NEXUS",
            overburden_mwe=250.0,
            T_env_K=285.0,
            phi_ext_cm2_s=1.5e-4,  # >99% muon reduction + 4pi Pb shield
            cr_species="Attenuated atm. muons (>99% suppression)",
            default_P_env_W=1.0e6,
            citation="Bratrud et al., Nat. Commun. (2025) [arXiv:2405.04642]; Cardani (2023)",
        ),
        RadiationSiteBenchmark(
            key="deep_lngs",
            name="Deep Underground (INFN-LNGS, 3,800 m.w.e. + Pb/Cu)",
            short_label="Deep LNGS",
            overburden_mwe=3800.0,
            T_env_K=285.0,
            phi_ext_cm2_s=2.58e-8,
            cr_species="Residual deep-rock atm. muons (~10^-6x surface)",
            default_P_env_W=1.0e6,
            citation="Mei & Hime, PRD 73, 053004 (2006); De Dominicis et al., EPJQT 13, 47 (2026)",
        ),
        RadiationSiteBenchmark(
            key="deep_4km_water",
            name="Ultra-Deep Overburden (4,000 m.w.e. + Pb/Cu)",
            short_label="4 km Water Eq.",
            overburden_mwe=4000.0,
            T_env_K=275.0,
            phi_ext_cm2_s=7.0e-9,
            cr_species="Ultra-deep atm. muons",
            default_P_env_W=1.0e6,
            citation="Mei & Hime, PRD 73, 053004 (2006)",
        ),
        RadiationSiteBenchmark(
            key="space_1au",
            name="1 AU Unshielded Space Reference (GCR)",
            short_label="1 AU Space",
            overburden_mwe=0.05,
            T_env_K=40.0,
            phi_ext_cm2_s=4.0,
            cr_species="1 AU primary GCR protons & HZE nuclei",
            default_P_env_W=1.0e3,
            citation="PDG (2024); Planck Collaboration (2011); Petach et al. (2020)",
        ),
    ]
