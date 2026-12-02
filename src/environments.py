"""
Primary-Literature-Anchored Physical Environments & Radiation Fluxes (Paper #1, v1.0)
=====================================================================================
Every environmental parameter is traced directly to peer-reviewed experimental
literature with zero speculative new physics:
  - Muon depth-intensity & underground fluxes: PDG (2024); Mei & Hime,
    Phys. Rev. D 73, 053004 (2006), Table I.
  - Terrestrial superconducting burst rates & cosmic-ray fraction:
      * McEwen et al., Nat. Phys. 18, 107 (2022) [~0.1 Hz unmitigated on ~1 cm^2 Sycamore]
      * Google Quantum AI (Willow), Nature 638, 920 (2025) [~1/hr residual burst floor]
      * Harrington et al., Nat. Commun. 16, 6428 (2025) [17.1% +/- 1.3% cosmic-ray share unshielded]
      * Li et al., Nat. Commun. 16, 4677 (2025) [21 +/- 2 us and 36 +/- 3 us Ta/Al QP recovery]
      * Cardani et al., Nat. Commun. 12, 2733 (2021) & Eur. Phys. J. C 83, 94 (2023)
        [disentangling external rock gamma vs internal PCB/cryostat material radioactivity]
      * De Dominicis et al., EPJ Quantum Technology (2026) [above vs underground transmons]
  - Planetary thermal ceilings & radiometric bounds: LRO Diviner (Paige et al.,
    Science 2010); ICESat-2 / East Antarctica; hydrothermal vents; NIST cryogenics.

v1.0 Shielding Fairness & Astro-Particle Physics Upgrades:
  1. Distinguishes exact penetrating cosmic-ray species (`cr_penetrating_flux_cm2_s`:
     atmospheric muons on Earth; shallow lunar GCR secondary hadrons/neutrons at 10 m.w.e.;
     penetrating GCR prompt/decay muons at 150 m.w.e. lunar basalt; primary 1 AU GCR in space).
  2. Applies a UNIFORM local radiopure cryostat shield (4pi 10 cm Pb + 5 cm OFHC Cu, ~200 kg,
     ~500x attenuation of 1.46-2.61 MeV external gammas, floored at the shared internal
     cryostat/PCB radioactivity limit Phi_gamma_int = 1.0e-5 cm^-2 s^-1 per Cardani EPJC 2023)
     across all enclosed planetary/subterranean sites, while explicitly storing
     `gamma_unshielded_cm2_s` for apples-to-apples shielded vs. unshielded contrasts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


# Calibration anchor check against Sycamore (McEwen 2022), Harrington (2025), and Willow (2025):
# - Surface lab: sea-level atmospheric muon flux = 1.67e-2 cm^-2 s^-1 (~1 cm^-2 min^-1, PDG 2024).
# - Harrington et al. (Nat. Commun. 16, 6428, 2025) measured cosmic-ray fraction = 17.1% +/- 1.3%
#   of unshielded correlated events => unshielded ambient lab gamma contribution ~ 4.85x muon flux
#   = 8.10e-2 cm^-2 s^-1 (total raw = 9.77e-2 cm^-2 s^-1). On a ~1 cm^2 Sycamore die, raw rate is
#   0.0977 Hz (1 every ~10.2 s), matching McEwen et al. (Nat. Phys. 18, 107, 2022: ~1 every 10 s).
# - On Willow (Nature 638, 920, 2025; ~1 cm^2 die, gap-engineered + phonon-mitigated), rare
#   correlated error bursts occur ~1/hr = 2.78e-4 Hz => hardware mitigation factor f_hw = 2.8e-3.
WILLOW_MITIGATION_FACTOR = 2.8e-3

# Shared internal cryostat/PCB radiopurity floor inside a 4pi 10 cm Pb + 5 cm OFHC Cu shield
# (Cardani et al., Eur. Phys. J. C 83, 94, 2023; De Dominicis et al., EPJQT 2026).
INTERNAL_CRYOSTAT_GAMMA_FLOOR = 1.0e-5  # cm^-2 s^-1
PB_CU_GAMMA_ATTENUATION = 500.0         # ~10 cm Pb + 5 cm OFHC Cu (~200 kg) for 1.5-2.6 MeV gammas


@dataclass(frozen=True)
class PhysicalEnvironment:
    key: str
    name: str
    short_label: str
    T_env_K: float                      # Ambient thermal sink temperature [K]
    P_env_W: float                      # Background-consistent steady-state thermal rejection [W]
    P_env_note: str                     # Explicit physical sizing / veto basis
    overburden_mwe: float               # Overburden shielding [m.w.e.]
    cr_penetrating_flux_cm2_s: float    # Penetrating cosmic-ray / secondary particle flux [cm^-2 s^-1]
    cr_species: str                     # Physical particle species (never mislabel lunar/space as atm. muons)
    gamma_unshielded_cm2_s: float       # Unshielded ambient rock/concrete/regolith gamma flux [cm^-2 s^-1]
    gamma_shielded_cm2_s: float         # Residual gamma flux inside uniform 10 cm Pb + 5 cm Cu cryostat shield
    default_pb_shielded: bool           # True for enclosed shielded deployments; False for unshielded Willow lab ref
    mitigated_chip_factor: float        # Hardware burst-rate suppression (gap-eng/phonon traps -> Willow ~360x)
    radiative_vacuum: bool              # True if heat rejection is Stefan-Boltzmann radiation limited
    citation: str

    def active_gamma_flux_cm2_s(self, pb_shielded: bool | None = None) -> float:
        use_shield = self.default_pb_shielded if pb_shielded is None else pb_shielded
        return self.gamma_shielded_cm2_s if use_shield else self.gamma_unshielded_cm2_s

    def total_raw_flux_cm2_s_mode(self, pb_shielded: bool | None = None) -> float:
        """Total unmitigated substrate ionizing impact rate per cm^2 [cm^-2 s^-1]."""
        return self.cr_penetrating_flux_cm2_s + self.active_gamma_flux_cm2_s(pb_shielded)

    @property
    def total_raw_flux_cm2_s(self) -> float:
        """Default active total ionizing impact flux [cm^-2 s^-1]."""
        return self.total_raw_flux_cm2_s_mode(None)

    def burst_rate_hz(
        self,
        num_qubits: int,
        qubit_pitch_mm: float = 1.0,
        gap_engineered: bool = True,
        pb_shielded: bool | None = None,
    ) -> float:
        """
        Expected correlated burst rate [Hz] on a monolithic chip of `num_qubits`
        with 2D lattice pitch `qubit_pitch_mm` (Sycamore/Willow ~ 1.0 mm pitch -> 0.01 cm^2/qubit).
        """
        chip_area_cm2 = num_qubits * (qubit_pitch_mm * 0.1) ** 2
        raw_rate = chip_area_cm2 * self.total_raw_flux_cm2_s_mode(pb_shielded)
        return raw_rate * (self.mitigated_chip_factor if gap_engineered else 1.0)


def _shielded_gamma(unshielded: float, space_bremsstrahlung: bool = False) -> float:
    """Apply uniform 10 cm Pb + 5 cm Cu attenuation floored at shared internal cryostat radiopurity."""
    if space_bremsstrahlung:
        # In unshielded 1 AU GCR, heavy Pb generates secondary spallation showers; kept at thin Al baseline
        return unshielded
    return max(INTERNAL_CRYOSTAT_GAMMA_FLOOR, unshielded / PB_CU_GAMMA_ATTENUATION)


def get_environments() -> List[PhysicalEnvironment]:
    """Return the 8 primary-literature-anchored physical environments (v1.0 uniform shielding)."""
    return [
        PhysicalEnvironment(
            key="surface_lab",
            name="Terrestrial Surface Lab (300 K, Unshielded Ref.)",
            short_label="Surface Lab\n(10 MW, 300 K)",
            T_env_K=300.0,
            P_env_W=1.0e7,
            P_env_note="10 MW datacenter chiller (Fellous-Asiani 2023)",
            overburden_mwe=0.0,
            cr_penetrating_flux_cm2_s=1.67e-2,
            cr_species="Sea-level atmospheric muons (PDG 2024)",
            gamma_unshielded_cm2_s=8.10e-2,
            gamma_shielded_cm2_s=_shielded_gamma(8.10e-2),   # 1.62e-4 cm^-2 s^-1 (muons still dominate 100:1!)
            default_pb_shielded=False,                       # Experimental Sycamore/Willow surface lab anchor
            mitigated_chip_factor=WILLOW_MITIGATION_FACTOR,
            radiative_vacuum=False,
            citation="PDG 2024; McEwen 2022; Willow 2025; Harrington 2025",
        ),
        PhysicalEnvironment(
            key="lngs_underground",
            name="Deep Underground Lab — LNGS (285 K, 3.8 km.w.e.)",
            short_label="Underground LNGS\n(1 MW, 285 K)",
            T_env_K=285.0,
            P_env_W=1.0e6,
            P_env_note="1 MW cavern water cooling + 4pi Pb/Cu radiopure shield",
            overburden_mwe=3800.0,
            cr_penetrating_flux_cm2_s=2.58e-8,
            cr_species="Underground atmospheric muons (Mei & Hime 2006, Table I)",
            gamma_unshielded_cm2_s=8.0e-2,
            gamma_shielded_cm2_s=INTERNAL_CRYOSTAT_GAMMA_FLOOR,  # 1.0e-5 shared cryostat/PCB floor (Cardani EPJC 2023)
            default_pb_shielded=True,
            mitigated_chip_factor=WILLOW_MITIGATION_FACTOR,
            radiative_vacuum=False,
            citation="Mei & Hime PRD 2006; Cardani 2021, 2023; De Dominicis 2026",
        ),
        PhysicalEnvironment(
            key="deep_ocean",
            name="Earth Abyssal Deep Ocean (275 K, 4.0 km.w.e.)",
            short_label="Deep Ocean 4 km\n(100 MW, 275 K)",
            T_env_K=275.0,
            P_env_W=1.0e8,
            P_env_note="100 MW convective abyssal sink (238 kg/s/MW at dT=1 K)",
            overburden_mwe=4000.0,
            cr_penetrating_flux_cm2_s=7.0e-9,
            cr_species="Abyssal atmospheric muons (Mei & Hime 2006 at 4.0 km.w.e.)",
            gamma_unshielded_cm2_s=5.0e-3,
            gamma_shielded_cm2_s=INTERNAL_CRYOSTAT_GAMMA_FLOOR,  # 1.0e-5 shared cryostat/PCB floor
            default_pb_shielded=True,
            mitigated_chip_factor=WILLOW_MITIGATION_FACTOR,
            radiative_vacuum=False,
            citation="Mei & Hime PRD 2006 (4 km.w.e.); Cardani EPJC 2023",
        ),
        PhysicalEnvironment(
            key="east_antarctica",
            name="East Antarctic Ice Craton (263 K, 2.0 km.w.e.)",
            short_label="East Antarctica\n(32 kW, 263 K)",
            T_env_K=263.0,
            P_env_W=3.2e4,
            P_env_note="32 kW cold-base zero-melt ceiling (0.032 W/m^2 x 1 km^2; ICESat-2 veto)",
            overburden_mwe=2000.0,
            cr_penetrating_flux_cm2_s=1.6e-7,
            cr_species="Sub-glacial atmospheric muons (Mei & Hime 2006 at 2.0 km.w.e.)",
            gamma_unshielded_cm2_s=INTERNAL_CRYOSTAT_GAMMA_FLOOR,  # Ultra-pure glacial ice; internal PCB floor remains!
            gamma_shielded_cm2_s=INTERNAL_CRYOSTAT_GAMMA_FLOOR,    # Same 1.0e-5 shared cryostat/PCB floor (strict monotonicity!)
            default_pb_shielded=True,
            mitigated_chip_factor=WILLOW_MITIGATION_FACTOR,
            radiative_vacuum=False,
            citation="Mei & Hime PRD 2006 (2 km.w.e.); Cardani EPJC 2023; ICESat-2",
        ),
        PhysicalEnvironment(
            key="lunar_aristarchus",
            name="Lunar Aristarchus Lava Tube (250 K, 150 m.w.e. + Pb/Cu)",
            short_label="Lunar Lava Tube\n(360 W, 250 K)",
            T_env_K=250.0,
            P_env_W=360.0,
            P_env_note="360 W PKT geothermal-matched floor (0.036 W/m^2 x 10^4 m^2)",
            overburden_mwe=150.0,
            cr_penetrating_flux_cm2_s=1.5e-4,
            cr_species="Lunar GCR prompt/decay muons under 50 m basalt (150 m.w.e.)",
            gamma_unshielded_cm2_s=2.5e-1,                         # Unshielded KREEP Th/U/K bedrock (~3x lab concrete)
            gamma_shielded_cm2_s=_shielded_gamma(2.5e-1),          # 5.0e-4 with uniform 10 cm Pb/Cu shield (~500x)
            default_pb_shielded=True,                              # Apples-to-apples uniform cryostat shield!
            mitigated_chip_factor=WILLOW_MITIGATION_FACTOR,
            radiative_vacuum=False,
            citation="Lunar Prospector KREEP Th/U; 150 m.w.e. basalt GCR attenuation",
        ),
        PhysicalEnvironment(
            key="lunar_psr_passive",
            name="Lunar South Pole PSR (18.1 K Passive Plate, 10 m.w.e.)",
            short_label="Lunar PSR Passive\n(10 mW, 18.1 K)",
            T_env_K=18.1,
            P_env_W=0.010,
            P_env_note="10 mW passive 18.1 K plate (1.83 m^2, eps=0.90; shallow vault + heat pipe)",
            overburden_mwe=10.0,
            cr_penetrating_flux_cm2_s=2.0e-2,
            cr_species="Shallow lunar GCR secondary neutrons/hadrons (10 m.w.e. regolith)",
            gamma_unshielded_cm2_s=2.0e-2,
            gamma_shielded_cm2_s=_shielded_gamma(2.0e-2),          # 4.0e-5 (negligible vs shallow GCR secondaries)
            default_pb_shielded=True,
            mitigated_chip_factor=WILLOW_MITIGATION_FACTOR,
            radiative_vacuum=True,
            citation="LRO Diviner (Paige et al. Science 2010); 18.1 K radiative limit",
        ),
        PhysicalEnvironment(
            key="lunar_psr_diviner",
            name="Lunar South Pole PSR (20 K Diviner +1 K Cap, 10 m.w.e.)",
            short_label="Lunar PSR Diviner\n(113 W, 20 K)",
            T_env_K=20.0,
            P_env_W=112.6,
            P_env_note="112.6 W LRO Diviner 240 m pixel +1 K cap (eps_IR=1.0 regolith; shallow vault + heat pipe)",
            overburden_mwe=10.0,
            cr_penetrating_flux_cm2_s=2.0e-2,
            cr_species="Shallow lunar GCR secondary neutrons/hadrons (10 m.w.e. regolith)",
            gamma_unshielded_cm2_s=2.0e-2,
            gamma_shielded_cm2_s=_shielded_gamma(2.0e-2),          # 4.0e-5
            default_pb_shielded=True,
            mitigated_chip_factor=WILLOW_MITIGATION_FACTOR,
            radiative_vacuum=True,
            citation="LRO Diviner (Paige et al. Science 2010); highland radiopurity",
        ),
        PhysicalEnvironment(
            key="space_dro",
            name="Sun-Earth L4/L5 & Lunar DRO (30 K Wing, 1 AU GCR)",
            short_label="Space L4/L5 DRO\n(100 W, 30 K)",
            T_env_K=30.0,
            P_env_W=100.0,
            P_env_note="100 W passive 30 K two-sided wing (1,210 m^2 wing, 2,419 m^2 radiating area at eps=0.90)",
            overburden_mwe=0.05,
            cr_penetrating_flux_cm2_s=4.0,
            cr_species="Unshielded 1 AU primary GCR protons/He/HZE (PDG 2024)",
            gamma_unshielded_cm2_s=5.0e-3,
            gamma_shielded_cm2_s=_shielded_gamma(5.0e-3, space_bremsstrahlung=True),
            default_pb_shielded=False,
            mitigated_chip_factor=WILLOW_MITIGATION_FACTOR,
            radiative_vacuum=True,
            citation="PDG 2024 1 AU GCR solar-minimum flux; 30 K radiative equilibrium",
        ),
    ]
