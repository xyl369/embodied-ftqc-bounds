# Radiopurity Lockout, Stabilizer-Valid Modular Erasure, and Dual-Envelope Cryogenic Phase Diagrams for Superconducting Fault-Tolerant Quantum Computation (`v2.0.0`)

**Author:** Xiaoyi Li (Independent Researcher, ORCID: [0009-0000-0482-2376](https://orcid.org/0009-0000-0482-2376))  
**Zenodo Concept DOI:** [10.5281/zenodo.24734478](https://doi.org/10.5281/zenodo.24734478)  
**Version:** `v2.0.0` (2026-12-02)  
**License:** MIT

## Overview (`v2.0.0` Full Architectural Rebuild)

This repository contains the reproducible code, numerical phase-diagram datasets, publication-grade vector figures, automated regression guards, and LaTeX manuscript for **`v2.0.0`** of *Radiopurity Lockout, Stabilizer-Valid Modular Erasure, and Dual-Envelope Cryogenic Phase Diagrams for Superconducting Fault-Tolerant Quantum Computation*.

Relative to `v1.0.1`, version `2.0.0` introduces four major scientific and methodological upgrades:

1. **Cardani Table 4 Internal Radiopurity Lockout Phase Diagram (`Fig. 1`):** Anchors internal cryostat/packaging radioactivity verbatim to Cardani *et al.* (*EPJC* 83, 94, 2023, Table 4: commercial PCB $= 4.52 \pm 0.04\,\mathrm{mHz}$ on $0.833\,\mathrm{cm}^2 \implies \Phi_{\mathrm{int}} = 5.43\times 10^{-3}\,\mathrm{cm}^{-2}\mathrm{s}^{-1}$). Under a standard PCB, a $10\,\mathrm{MW}$ deep-underground LNGS Xu $[[4,1,2]]$ cluster is locked within $11.4\times$ of a Pb/Cu-shielded surface lab ($2.99\times 10^{10}$ vs.\ $2.61\times 10^9$ $T$-gates/yr); eliminating the PCB to Component F ($\Phi_{\mathrm{int}} = 1.20\times 10^{-5}$) unlocks $51\times$ gain to the $1.53\times 10^{12}$ $T$-gates/yr Power-Limited wall ($1{,}993\times$ under $1\,\mathrm{MW}$ $20\%$ Carnot SFQ).
2. **Strictly Stabilizer-Valid Modular Erasure Codes (`Table 2`, `Fig. 4`):** Permanently removes non-existent odd-$n$ distance-2 encodings (since $S_1 S_2 = (-1)^n S_2 S_1$ requires even $n$) and evaluates verbatim Xu *et al.* (*PRL* 2022) $[[4,1,2]]$ ($m_{\mathrm{mod}}=6.0, \tau_{\mathrm{rec}}=270\,\mu\mathrm{s}$) and $[[7,1,3]]$ ($m_{\mathrm{mod}}=9.0, \tau_{\mathrm{rec}}=1000\,\mu\mathrm{s}$) alongside author-analyzed even-$n$ high-rate variants $[[4,2,2]]$ ($m_{\mathrm{mod}}=3.0$) and $[[12,10,2]]$ ($m_{\mathrm{mod}}=1.4$). Reveals both the $1\,\mathrm{MW}$ Engineering Cryo-CMOS power wall ($2.15\times 10^3$ for $[[4,1,2]]$ vs.\ $3.16\times 10^9$ for $[[12,10,2]]$) and $10\,\mathrm{MW}$ Engineering SFQ surface immunity of $[[7,1,3]]$ ($9.69\times 10^{11}$ even with a standard PCB).
3. **True Micro-Macro Burst Coupling (`Fig. 2`):** Directly imports paired-shot Stim/PyMatching Willow/Kurilovich $Z$-biased phase-burst failure curves from the companion decoding study via catastrophic branching fraction $\eta_{\mathrm{cat}} \in [0, 1]$, mapping an eight-order monolithic bifurcation ($2.38\times 10^{12} \to 3.47\times 10^4$ $T$-gates/yr).
4. **Smooth Dual-Envelope Cryogenics & Equal-Power Parametric Scaling (`Fig. 3`, `Fig. 4`):** Replaces single-point Carnot extrapolations and artificial $50\,\mathrm{K}$ discontinuities with continuous Engineering COP (Saadatmand 2026: $1\,\mathrm{kW/W}$ at $4\,\mathrm{K}$; Fellous-Asiani 2023 App. E: $8.10\times 10^8\,\mathrm{W/W}$ at $20\,\mathrm{mK}$) vs.\ $20\%$ Carnot upper bounds across $P_{\mathrm{env}} \in [10^2, 10^8]\,\mathrm{W}$ and $T_{\mathrm{env}} \in [20, 300]\,\mathrm{K}$.

## Repository Structure

- `src/cryostat_model.py` — Smooth dual-envelope five-stage cryostat model (`engineering`, `carnot_20pct`, `carnot_ideal`) + NIST 304-SS conductivity integrals.
- `src/environments.py` — External overburden ($\Phi_{\mathrm{ext}}$) and Cardani Table 4 internal radiopurity ($\Phi_{\mathrm{int}}$) benchmarks.
- `src/coupled_ftqc_bounds.py` — Equal-power ($1\,\mathrm{MW}$ & $10\,\mathrm{MW}$) lockout tables, 2D phase grids, $\eta_{\mathrm{cat}}$ bifurcation, $\tau_{\mathrm{rec}}$ sensitivity, and parametric power scaling.
- `src/generate_figures.py` — Deterministic generator for all 4 vector PDF + 300-DPI PNG figures.
- `data/coupled_ftqc_v2_results.json` — Complete generated phase-diagram dataset.
- `figures/` — Generated PDF and PNG figures (`fig1`--`fig4`).
- `manuscript/` — LaTeX source (`main.tex`), BibTeX (`references.bib`, 44 verified entries), compiled `main.pdf`.
- `tests/test_paper_b_v2.py` — Automated stabilizer-code, Cardani Table 4, cryostat monotonicity, lockout, and BibTeX/manuscript hygiene test suite.

## Reproducing All Results

```bash
uv venv --python 3.12
uv pip install matplotlib numpy pymatching pytest scipy stim

# 1. Regenerate full coupled phase-diagram dataset
.venv/bin/python src/coupled_ftqc_bounds.py

# 2. Regenerate all 4 vector figures
.venv/bin/python src/generate_figures.py

# 3. Verify all 6 automated physics & manuscript guards
.venv/bin/pytest -v
```
