# Internal Background Limits, Modular Erasure Overhead, and Cryogenic Power Trade-offs in Superconducting Fault-Tolerant Quantum Computation

**Author:** Xiaoyi Li (Independent Researcher, ORCID: [0009-0000-0482-2376](https://orcid.org/0009-0000-0482-2376))  
**Zenodo Concept DOI:** [10.5281/zenodo.24734478](https://doi.org/10.5281/zenodo.24734478)  
**Version:** `2.2.0` (2026-12-02)  
**License:** MIT

## Overview

Reproducible resource-estimation code, numerical datasets, vector figures, regression tests, and LaTeX manuscript for *Internal Background Limits, Modular Erasure Overhead, and Cryogenic Power Trade-offs in Superconducting Fault-Tolerant Quantum Computation*.

This repository couples published ionizing and mechanical-stress burst benchmarks, stabilizer-valid outer modular erasure codes, dual-basis ($X+Z$) Stim/PyMatching surface-code calibrations, and five-stage dilution-refrigerator heat loads to estimate the maximum reliable non-Clifford $T$-gate count $N_T^{\max}$ executable within a one-year horizon at total logical failure probability $\varepsilon_{\mathrm{tot}} = 10^{-2}$:

- **External and internal burst backgrounds (`src/environments.py`):** Combines overburden/shielding benchmarks (surface unshielded with internal PCB background subtracted, $4\pi$ Pb/Cu surface shielding, shallow NEXUS, and deep INFN-LNGS with partial $10\,\mathrm{cm}$ vs.\ full $>25\,\mathrm{cm}$ Pb shielding) with Cardani *et al.* (2023) / De Dominicis *et al.* (2026) PCB radioassay values and Kono *et al.* (2024) / Anthony-Petersen *et al.* (2024) mechanical/stress burst floors.
- **Modular outer erasure scaling (`src/coupled_ftqc_bounds.py`):** Implements ancilla-inclusive $(n+1)\lambda$ coincidence rates and linear distance-dependent sequential recovery windows $\tau_{\mathrm{rec}}(d)$ from Xu *et al.* (*PRL* 2022, p. 3 and SM Table S1) for $[[4,1,2]]$ and $[[7,1,3]]$, alongside $5 t_{\mathrm{SQ}} + 2n t_{\mathrm{NSCX}}$ extrapolations for even-$n$ $[[4,2,2]]$ and $[[12,10,2]]$ stabilizer codes.
- **Sub-$4\,\mathrm{K}$ cryogenic wiring comparison (`src/cryostat_model.py`):** Contrasts dissipative stainless-steel coaxial lines below $4\,\mathrm{K}$ ($23.34\,\mathrm{W/qubit}$ for $4\,\mathrm{K}$ Cryo-CMOS, $7.61\,\mathrm{W/qubit}$ for SFQ at $300\,\mathrm{K}$) against superconducting NbTi links ($1.69\,\mathrm{W/qubit}$ Cryo-CMOS, $0.66\,\mathrm{W/qubit}$ SFQ; Saadatmand *et al.*, *Phys. Rev. Appl.* 2026).
- **Chip-erasure fraction $\eta_{\mathrm{cat}}$ and five-parameter tornado sensitivity (`Fig. 2`, `Fig. 3b`):** Separates worst-case chip-erasure bounds ($\eta_{\mathrm{cat}} = 1$) from localized post-gap-engineering bursts ($\eta_{\mathrm{cat}} \ll 1$) and sweeps burst conversion $f_{\mathrm{hw}} \times [0.1, 10]$, qubit pitch $a_{\mathrm{pitch}} \in [0.5, 2.0]\,\mathrm{mm}$, $\eta_{\mathrm{cat}} \in [0.01, 1.0]$, recovery duration $\tau_{\mathrm{rec}} \times [0.25, 2.0]$, and target failure budget $\varepsilon_{\mathrm{tot}} \in [10^{-3}, 10^{-1}]$.

## Repository Layout

- `src/cryostat_model.py` — Five-stage dilution-refrigerator COP and sub-$4\,\mathrm{K}$ wiring models.
- `src/environments.py` — External radiation and internal packaging/stress flux benchmarks.
- `src/coupled_ftqc_bounds.py` — Coupled $N_T^{\max}$ optimizer and sensitivity sweeps (`v2.2.0`).
- `src/generate_figures.py` — Generator for vector PDF and 300-DPI PNG figures (`fig1`--`fig4`).
- `data/coupled_ftqc_v2_results.json` — Complete generated numerical dataset.
- `manuscript/` — LaTeX source (`main.tex`), bibliography (`references.bib`, 43 entries), and compiled 12-page `main.pdf`.
- `tests/test_paper_b_v2.py` — Automated physics, consistency, and manuscript hygiene tests.

## Reproducing Results

```bash
uv venv --python 3.12
uv pip install matplotlib numpy pymatching pytest scipy stim

.venv/bin/python src/coupled_ftqc_bounds.py
.venv/bin/python src/generate_figures.py
.venv/bin/pytest -v
```
