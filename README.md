# Internal Background Limits, Modular Erasure Overhead, and Cryogenic Power Trade-offs in Superconducting Fault-Tolerant Quantum Computation

**Author:** Xiaoyi Li (Independent Researcher, ORCID: [0009-0000-0482-2376](https://orcid.org/0009-0000-0482-2376))  
**Version:** `2.2.0` (2026-12-03)  
**Repository:** [https://github.com/xyl369/embodied-ftqc-bounds](https://github.com/xyl369/embodied-ftqc-bounds)  
**Zenodo DOI (`v2.2.0`):** [10.5281/zenodo.24885016](https://doi.org/10.5281/zenodo.24885016) (Concept DOI: [10.5281/zenodo.24734478](https://doi.org/10.5281/zenodo.24734478))  
**Preprint PDF:** [manuscript/main.pdf](manuscript/main.pdf)  
**Companion Decoding Study:** [surface-code-burst-decoding (`v1.3.0`)](https://github.com/xyl369/surface-code-burst-decoding) ([Zenodo DOI: 10.5281/zenodo.24884881](https://doi.org/10.5281/zenodo.24884881))  
**License:** MIT

## Key Findings at a Glance

- **Internal PCB radioactivity and mechanical stress cap deep-underground FTQC:** In the chip-erasure limit ($\eta_{\mathrm{cat}} = 1$), commercial FR408HR PCBs restrict a $10\,\mathrm{MW}$ deep-underground `[[4,1,2]]` processor to $1.64\times 10^9$ $T$-gates/yr (`661x` below the $1.08\times 10^{12}$ power-limited ceiling), and unisolated $10\,\mathrm{mHz}$ stress bursts cap it at $4.29\times 10^8$.
- **All-superconducting sub-4 K wiring removes the 1 MW conduction wall:** Replacing stainless-steel coaxial lines (`23.34 W/q` Cryo-CMOS, `7.61 W/q` SFQ at $300\,\mathrm{K}$) with NbTi links (`1.69 / 0.66 W/q`) lowers modular turn-on power from `0.3–1 MW` to `10–30 kW`.
- **Stabilizer-valid even-block-length outer erasure codes:** Binary `[[n, n-2, 2]]` distance-2 erasure codes require even $n$ ($S_1 S_2 = (-1)^n S_2 S_1$), modeled with ancilla-inclusive $(n+1)\lambda$ coincidence and linear $\tau_{\mathrm{rec}}(d)$.

![Internal Radiopurity Lockout and Overburden Phase Diagram](figures/fig1_radiopurity_lockout_phase.png)
*Figure 1: One-year reliable $T$-gate throughput ($N_T^{\max}$ at $\varepsilon_{\mathrm{tot}} = 10^{-2}$) across shielding depths and internal PCB / mechanical-stress backgrounds.*

![Dual-Envelope Cryogenic Power and Five-Parameter Sensitivity](figures/fig3_dual_envelope_cryostat.png)
*Figure 3: Sub-4 K stainless-steel vs. NbTi cryogenic wiring power budgets and five-parameter tornado sensitivity analysis.*

## Overview

Reproducible resource-estimation code, numerical datasets, vector figures, automated consistency tests, and LaTeX manuscript for *Internal Background Limits, Modular Erasure Overhead, and Cryogenic Power Trade-offs in Superconducting Fault-Tolerant Quantum Computation*.

This repository couples published ionizing and mechanical-stress burst benchmarks, stabilizer-valid outer modular erasure codes, dual-basis ($X+Z$) Stim/PyMatching surface-code calibrations, and five-stage dilution-refrigerator heat loads to estimate the maximum reliable non-Clifford $T$-gate count $N_T^{\max}$ executable within a one-year horizon at total logical failure probability $\varepsilon_{\mathrm{tot}} = 10^{-2}$:

- **External and internal burst backgrounds (`src/environments.py`):** Combines overburden/shielding benchmarks (surface unshielded with internal PCB background subtracted, $4\pi$ Pb/Cu surface shielding, shallow NEXUS at $107\,\mathrm{m}$, and deep INFN-LNGS at $1.4\,\mathrm{km}$ with cryostat Cu/Pb shielding vs. full multi-layer Pb/Cu shielding) with Cardani *et al.* (2023) / De Dominicis *et al.* (2026) PCB radioassay values and Kono *et al.* (2024) / Anthony-Petersen *et al.* (2024) mechanical/stress burst floors.
- **Modular outer erasure scaling (`src/coupled_ftqc_bounds.py`):** Implements ancilla-inclusive $(n+1)\lambda$ coincidence rates and linear distance-dependent sequential recovery windows $\tau_{\mathrm{rec}}(d)$ from Xu *et al.* (*PRL* 2022, p. 3 and SM Table S1) for $[[4,1,2]]$ and $[[7,1,3]]$, alongside $5 t_{\mathrm{SQ}} + 2n t_{\mathrm{NSCX}}$ extrapolations for even-$n$ $[[4,2,2]]$ and $[[12,10,2]]$ stabilizer codes.
- **Sub-$4\,\mathrm{K}$ cryogenic wiring comparison (`src/cryostat_model.py`):** Contrasts dissipative stainless-steel coaxial lines below $4\,\mathrm{K}$ ($23.34\,\mathrm{W/qubit}$ for $4\,\mathrm{K}$ Cryo-CMOS, $7.61\,\mathrm{W/qubit}$ for SFQ at $300\,\mathrm{K}$) against all-superconducting sub-$4\,\mathrm{K}$ links such as NbTi ($1.69\,\mathrm{W/qubit}$ Cryo-CMOS, $0.66\,\mathrm{W/qubit}$ SFQ; Saadatmand *et al.*, *Phys. Rev. Appl.* 2026).
- **Chip-erasure fraction $\eta_{\mathrm{cat}}$ and five-parameter tornado sensitivity (`Fig. 2`, `Fig. 3b`):** Separates worst-case chip-erasure bounds ($\eta_{\mathrm{cat}} = 1$) from localized post-gap-engineering bursts ($\eta_{\mathrm{cat}} \in [0, 1]$, including $\eta_{\mathrm{cat}} = 0.01$ in text) and sweeps burst conversion $f_{\mathrm{hw}} \times [0.1, 10]$, qubit pitch $a_{\mathrm{pitch}} \in [0.5, 2.0]\,\mathrm{mm}$, chip-erasure fraction $\eta_{\mathrm{cat}} \in [0.1, 1.0]$ in the tornado bars, recovery duration $\tau_{\mathrm{rec}} \times [0.25, 2.0]$, and target failure budget $\varepsilon_{\mathrm{tot}} \in [10^{-3}, 10^{-1}]$.

## Reproducing the Results

The entire numerical dataset, all four publication figures, automated regression tests, and release checksums can be independently reproduced from scratch in under 15 seconds on any standard laptop:

```bash
# 1. Create the locked Python 3.12 environment
uv sync --frozen

# 2. Recompute all coupled phase diagrams & sensitivity sweeps (< 5 s)
.venv/bin/python src/coupled_ftqc_bounds.py

# 3. Regenerate all 4 vector PDF/PNG figures (< 5 s)
.venv/bin/python src/generate_figures.py

# 4. Run the automated physics, metadata, and manuscript consistency tests (< 1 s)
.venv/bin/pytest -v

# 5. Verify SHA-256 digests of the released PDF, arXiv tarball, and Zenodo archive
(cd dist && shasum -a 256 -c SHA256SUMS.txt)
```

## Repository Layout

- `src/cryostat_model.py` — Five-stage dilution-refrigerator COP and sub-$4\,\mathrm{K}$ wiring models.
- `src/environments.py` — External radiation and internal packaging/stress flux benchmarks.
- `src/coupled_ftqc_bounds.py` — Coupled $N_T^{\max}$ optimizer and five-parameter sensitivity sweeps (`v2.2.0`).
- `src/generate_figures.py` — Generator for vector PDF and 300-DPI PNG figures (`fig1`--`fig4`).
- `data/coupled_ftqc_v2_results.json` — Complete generated numerical dataset.
- `manuscript/` — LaTeX source (`main.tex`), bibliography (`references.bib`, 43 entries), and compiled 12-page `main.pdf`.
- `tests/test_paper_b_v2.py` — Automated physics, metadata, and manuscript hygiene tests.
- `dist/` — Verified release PDF, arXiv source tarball, Zenodo archive, SHA-256 checksums, and peer-review submission kit (`dist/peer_review/`).

## Companion Study Scope Separation

This system-level study models **facility shielding, packaging radiopurity, multi-chip outer erasure architectures, and multi-stage dilution-refrigerator power scaling**. The single-patch surface-code baselines ($\Lambda_X, \Lambda_Z$) and localized post-gap-engineering $Z$-phase burst failure probabilities are calibrated in a separate, self-contained decoding study (*Soft-Halo and Bayesian-Marginalized Decoding of Spatiotemporally Correlated Error Bursts under Imperfect Localization in Rotated Surface Codes*, [Zenodo DOI: 10.5281/zenodo.24884881](https://doi.org/10.5281/zenodo.24884881)).

## Declarations

- **Funding:** This research received no external funding.
- **Competing Interests:** The author declares no competing financial or non-financial interests.
- **License & Data Availability:** All code, numerical outputs, and manuscript files are publicly released under the MIT License at GitHub and Zenodo (`10.5281/zenodo.24885016`, Concept DOI `10.5281/zenodo.24734478`).
