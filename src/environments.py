"""
Primary-Literature-Anchored Radiation, Radiopurity & Non-Ionizing Stress Benchmarks (Paper B, v2.1.0)
=====================================================================================================
Models the total effective burst-inducing flux as:
    Phi_tot = Phi_ext + Phi_int,    where   Phi_int = Phi_int,rad + Phi_mech,eq

  1. External Penetrating Ionizing Radiation Benchmarks (Phi_ext [cm^-2 s^-1]):
     - Surface Unshielded Lab: 9.77e-2 cm^-2 s^-1
       (PDG 2024 sea-level muons 1.67e-2 + Harrington et al., Nat. Commun. 16, 6428,
       2025 measured 17.1% +/- 1.3% cosmic-ray share => ambient gamma 8.10e-2).
     - Surface Lab + 4pi 10 cm Pb / 5 cm Cu Shield: 1.69e-2 cm^-2 s^-1
       (attenuates external gamma while leaving sea-level muons).
     - Shallow Underground (Fermilab NEXUS, 107 m / ~250 m.w.e. + 4pi Pb shield):
       1.5e-4 cm^-2 s^-1 (>99% muon reduction; Bratrud et al., Nat. Commun. 16, 2025).
     - Deep Underground + Cryostat Cu/Pb Shield (De Dominicis et al., EPJQT 13, 47,
       2026 Table 1: GEANT4 simulated residual lab gamma 1.3 mHz on 0.5625 cm^2 -> 2.31e-3 cm^-2 s^-1,
       vs. full multi-layer Pb/Cu deep shield at INFN-LNGS 1.4 km / ~3,800 m.w.e.
       approaching the muon floor 2.58e-8 cm^-2 s^-1, Mei & Hime 2006; Cardani 2023).
     - Ultra-Deep / Abyssal Overburden (4,000 m.w.e. + full gamma shield):
       7.0e-9 cm^-2 s^-1 (rounded from 6.77e-9 Eq. 4 fit, Mei & Hime 2006).
     - 1 AU Unshielded Space GCR Reference: 4.0 cm^-2 s^-1 (PDG 2024).

  2. Generalized Internal Cryostat Burst Axis (Phi_int = Phi_int,rad + Phi_mech,eq [cm^-2 s^-1]):
     Anchored to Cardani et al., Eur. Phys. J. C 83, 94 (2023) Table 4 (GEANT4 sim on 0.833 cm^2 Si chip),
     De Dominicis et al., EPJQT 13, 47 (2026) Table 1, Kono et al.,
     Nat. Commun. 15, 3950 (2024), and Anthony-Petersen et al., Nat. Commun. 15, 6444 (2024):
     - Unisolated Mechanical / Thermal-Stress Phonon Floor (10 mHz phonon-only bursts on
       0.833 cm^2 from pulse-tube vibrations [Kono 2024] & holder/film stress relaxation
       [Anthony-Petersen 2024]): Phi_int = 1.20e-2 cm^-2 s^-1 (insensitive to overburden
       AND radiopurity!).
     - Standard Commercial PCB (Cardani Table 4, Comp. A FR408HR: 4.52 +/- 0.04 mHz; corroborated
       by De Dominicis Table 1 PCB-dominated setup rate: 2.7 mHz on 0.5625 cm^2 = 4.80e-3):
       Phi_int = 5.43e-3 cm^-2 s^-1  [CURRENT LABORATORY REALITY]
     - Improved Non-Magnetic PCB (Cardani Table 1, Comp. A*):
       Phi_int = 1.85e-3 cm^-2 s^-1
     - PCB-Eliminated + Vibration/Stress-Isolated Cryo Floor (Cardani Table 4, Comp. F:
       (1.0 +/- 0.2)e-2 mHz cryogenic switch):
       Phi_int = 1.20e-5 cm^-2 s^-1
     - Aspirational Dark-Matter-Grade + Stress-Free Target:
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

# Verified internal radiogenic + non-ionizing mechanical/stress benchmarks [cm^-2 s^-1]
INTERNAL_RADIOPURITY_BENCHMARKS: Dict[str, Dict] = {
    "unisolated_mech_stress": {
        "label": "Unisolated Mech./Stress Floor (10 mHz eq., Kono/Anthony-Petersen)",
        "flux_cm2_s": 10.0e-3 / CARDANI_CHIP_AREA_CM2,  # 1.200e-2 cm^-2 s^-1
        "citation": "Kono et al., Nat. Commun. 15, 3950 (2024); Anthony-Petersen et al., arXiv:2208.02790",
    },
    "pcb_standard": {
        "label": "Standard PCB (Cardani Table 4: 4.52 mHz)",
        "flux_cm2_s": 4.52e-3 / CARDANI_CHIP_AREA_CM2,  # 5.426e-3 cm^-2 s^-1
        "citation": "Cardani et al., EPJC 83, 94 (2023), Table 4 (Comp. A); De Dominicis (2026) Table I",
    },
    "pcb_improved": {
        "label": "Improved Non-Magnetic PCB (Cardani A*)",
        "flux_cm2_s": 1.85e-3,
        "citation": "Cardani et al., EPJC 83, 94 (2023), Table 1 (Comp. A*, ~3x lower)",
    },
    "no_pcb_switch": {
        "label": "PCB-Removed + Stress-Isolated Floor (Cardani F: 0.01 mHz)",
        "flux_cm2_s": 1.0e-5 / CARDANI_CHIP_AREA_CM2,  # 1.200e-5 cm^-2 s^-1
        "citation": "Cardani et al., EPJC 83, 94 (2023), Table 4 (Comp. F without PCB, vibration-isolated)",
    },
    "target_dm_grade": {
        "label": "Hypothetical DM-Grade + Stress-Free Target (1e-7 cm^-2 s^-1)",
        "flux_cm2_s": 1.0e-7,
        "citation": "Aspirational dark-matter-grade radiopurity + stress-free mounting target",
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
    default_P_env_W: float      # Standardized equal facility power (1 MW reference)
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
    """Canonical external-radiation benchmarks evaluated at equal facility power."""
    return [
        RadiationSiteBenchmark(
            key="surface_unshielded",
            name="Surface Lab (Unshielded Reference)",
            short_label="Surface (Unsh.)",
            overburden_mwe=0.0,
            T_env_K=300.0,
            # Subtract standard PCB internal background (5.426e-3) from total unshielded rate (9.766e-2)
            # so Phi_ext + Phi_int,PCB = 9.766e-2 reproduces Harrington (2025) 17.1% muon share without double-counting
            phi_ext_cm2_s=(1.67e-2 / 0.171) - (4.52e-3 / CARDANI_CHIP_AREA_CM2),  # 9.224e-2 cm^-2 s^-1
            cr_species="Atm. muons + external rock/concrete gamma",
            default_P_env_W=1.0e6,
            citation="PDG (2024); Harrington et al., Nat. Commun. 16, 6428 (2025)",
        ),
        RadiationSiteBenchmark(
            key="surface_pb_cu",
            name="Surface Lab + 4pi Pb/Cu Gamma Shield",
            short_label="Surface + Pb/Cu",
            overburden_mwe=0.0,
            T_env_K=300.0,
            phi_ext_cm2_s=1.67e-2 + (8.10e-2 / 250.0),  # 1.702e-2 cm^-2 s^-1 (muon-limited)
            cr_species="Atm. muons (external gamma 250x attenuated incl. buildup)",
            default_P_env_W=1.0e6,
            citation="PDG (2024); Cardani et al. (2023); De Dominicis et al. (2026)",
        ),
        RadiationSiteBenchmark(
            key="shallow_nexus",
            name="Shallow Underground (NEXUS, ~250 m.w.e. + 4pi Pb)",
            short_label="Shallow NEXUS",
            overburden_mwe=250.0,
            T_env_K=285.0,
            phi_ext_cm2_s=1.5e-4,
            cr_species="Attenuated atm. muons (>99% suppression)",
            default_P_env_W=1.0e6,
            citation="Bratrud et al., Nat. Commun. 16 (2025); Cardani (2023)",
        ),
        RadiationSiteBenchmark(
            key="deep_lngs_partial_pb",
            name="Deep LNGS + 10 cm Pb Shield (De Dominicis Table I)",
            short_label="LNGS (10cm Pb)",
            overburden_mwe=3800.0,
            T_env_K=285.0,
            phi_ext_cm2_s=1.3e-3 / (0.75 * 0.75),  # 2.311e-3 cm^-2 s^-1 residual cavern gamma!
            cr_species="Residual 208Tl cavern gamma penetrating 10 cm Pb",
            default_P_env_W=1.0e6,
            citation="De Dominicis et al., EPJQT 13, 47 (2026), Table I (1.3 mHz on 7.5x7.5 mm^2)",
        ),
        RadiationSiteBenchmark(
            key="deep_lngs",
            name="Deep LNGS (3,800 m.w.e. + Full >25 cm Pb/Cu Shield)",
            short_label="Deep LNGS",
            overburden_mwe=3800.0,
            T_env_K=285.0,
            phi_ext_cm2_s=2.58e-8,
            cr_species="Residual deep-rock atm. muons (~10^-6x surface)",
            default_P_env_W=1.0e6,
            citation="Mei & Hime, PRD 73, 053004 (2006); Cardani et al., EPJC 83, 94 (2023)",
        ),
        RadiationSiteBenchmark(
            key="deep_4km_water",
            name="Ultra-Deep Overburden (4,000 m.w.e. + Full Gamma Shield)",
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
