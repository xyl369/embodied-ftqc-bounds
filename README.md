# Radiopurity Lockout, Stabilizer-Valid Modular Erasure, and Dual-Envelope Cryogenic Phase Diagrams for Superconducting Fault-Tolerant Quantum Computation (`v2.1.0`)

**Author:** Xiaoyi Li (Independent Researcher, ORCID: [0009-0000-0482-2376](https://orcid.org/0009-0000-0482-2376))  
**Zenodo Concept DOI:** [10.5281/zenodo.24734478](https://doi.org/10.5281/zenodo.24734478)  
**Version:** `v2.1.0` (2026-12-02)  
**License:** MIT

## Overview (`v2.1.0` Second-Order Coupled Architecture)

This repository contains the reproducible code, numerical phase-diagram datasets, publication-grade vector figures, automated regression guards, and LaTeX manuscript for **`v2.1.0`** of *Radiopurity Lockout, Stabilizer-Valid Modular Erasure, and Dual-Envelope Cryogenic Phase Diagrams for Superconducting Fault-Tolerant Quantum Computation*.

Building on the `v2.0.0` architectural rebuild, version **`2.1.0`** incorporates five high-precision second-order physical upgrades verified directly against primary experimental and theoretical sources:

1. **Dual Radiopurity + Mechanical-Stress Lockout Phase Diagram (`Fig. 1`, `Table 3`):** Generalizes the internal burst axis to $\Phi_{\mathrm{int}} = \Phi_{\mathrm{int,rad}} + \Phi_{\mathrm{mech,eq}}$, combining Cardani *et al.* (*EPJC* 83, 94, 2023, Table 4: commercial PCB $= 5.43\times 10^{-3}\,\mathrm{cm}^{-2}\mathrm{s}^{-1}$), De Dominicis *et al.* (*EPJ Quantum Technol.* 13, 47, 2026, Table I: $1.3\,\mathrm{mHz}$ residual cavern $\gamma$ through $10\,\mathrm{cm}$ Pb), and non-ionizing pulse-tube/thermal-stress phonon bursts (Kono *et al.*, *Nat. Commun.* 2024; Anthony-Petersen *et al.*, *Nat. Phys.* 2024: $10\,\mathrm{mHz}$ eq.\ $\to 1.20\times 10^{-2}\,\mathrm{cm}^{-2}\mathrm{s}^{-1}$). Under Xu $[[4,1,2]]$, standard PCBs cap $10\,\mathrm{MW}$ deep-underground LNGS within $10.6\times$ of shielded surface labs ($1.64\times 10^9$ vs.\ $1.54\times 10^8$ $T$-gates/yr) and $10\,\mathrm{mHz}$ stress bursts depress LNGS to $4.29\times 10^8$, whereas co-mitigation ($\Phi_{\mathrm{int}} = 1.20\times 10^{-5}$) unlocks **$659\times$ gain** to $1.08\times 10^{12}$ (**$26{,}600\times$** to $4.37\times 10^{13}$ under $1\,\mathrm{MW}$ $20\%$ Carnot SFQ).
2. **Verbatim Xu *et al.* (2022) Ancilla-Inclusive Coincidences & Table S1 $\tau_{\mathrm{rec}}(d)$ (`Table 2`, `Fig. 2b`):** Incorporates both the active ancilla-chip coincidence prefactor $n(n+1)^{d_{\mathrm{out}}-1}/[k(d_{\mathrm{out}}-1)!]$ (reproducing Xu p.\ 5 lifetimes of $5.14\,\mathrm{h}$ and $51.7\,\mathrm{d}$ verbatim) and linear distance-dependent sequential recovery windows $\tau_{\mathrm{rec}}(d) = \alpha_{\mathrm{SQ}} d t_{\mathrm{cyc}} + \alpha_{\mathrm{NSCX}} d(6 t_{\mathrm{cyc}} + t_{\mathrm{NCX}})$ (`46.9 d us` for $[[4,1,2]]$, `179.9 d us` for $[[7,1,3]]$, `60.7 d us` for even-$n$ $[[4,2,2]]$, `171.1 d us` for even-$n$ $[[12,10,2]]$), confirming that distance-3 $[[7,1,3]]$ still achieves $1.01\times 10^{11}$ $T$-gates/yr on the surface ($656\times$ above $[[4,1,2]]$) and saturates its $5.42\times 10^{11}$ Power-Limited ceiling at NEXUS/LNGS without PCB removal.
3. **Sub-$4\,\mathrm{K}$ Interconnect Split: Stainless Coax vs.\ Superconducting NbTi (`Table 4`, `Fig. 3`, `Fig. 4`):** Contrasts dissipative stainless-steel sub-$4\,\mathrm{K}$ coax (Krinner *et al.* 2019: $23.34\,\mathrm{W/q}$ Cryo-CMOS, $7.61\,\mathrm{W/q}$ SFQ at $300\,\mathrm{K}$) against Saadatmand *et al.* (*Phys. Rev. Appl.* 2026, Table II) all-superconducting NbTi sub-$4\,\mathrm{K}$ signaling with 10:1 HEMT multiplexing ($1.69\,\mathrm{W/q}$ Cryo-CMOS, $0.66\,\mathrm{W/q}$ SFQ — $13.8\times$ and $11.6\times$ lower). At $1\,\mathrm{MW}$ Cryo-CMOS, stainless coax traps $[[4,1,2]]$ at $d = 13$ ($537$ $T$-gates/yr) while $[[12,10,2]]$ reaches $2.32\times 10^8$, whereas NbTi completely lifts the $1\,\mathrm{MW}$ thermal wall to $4.17\times 10^{11}$ $T$-gates/yr ($d = 35, n_{\mathrm{par}} = 2$).
4. **Dual-Basis ($X+Z$) Stim Calibration & Integer Parallel Factories (`Fig. 2a`, `Eqs. 2, 5`):** Imports exact dual-basis $\varepsilon_{\mathrm{base}}(d) = \varepsilon_Z(d) + \varepsilon_X(d)$ and $198\,\mu\mathrm{s}$ $Z$-biased phase-burst curves from companion Paper A (`v1.1.0`, $7.625\times 10^6$ paired Stim trajectories), enforces exact integer parallel cluster count $n_{\mathrm{par}}(d) = \lfloor P_{\mathrm{env}}/P_{\min}(d)\rfloor$, and maps the eight-order $\eta_{\mathrm{cat}} \in [0, 1]$ monolithic bifurcation ($1.90\times 10^{12} \to 2.78\times 10^4$ $T$-gates/yr).
5. **Smooth Cold-Sink Radiative Scaling (`Table 4`, `Fig. 3b`):** Shows that $T_{\mathrm{env}}^4 / P_{1q}$ penalizes $20\,\mathrm{K}$ passive radiative SFQ qubit density by $\sim 2{,}800\times$--$3{,}300\times$ vs.\ $300\,\mathrm{K}$ even with superconducting NbTi wiring ($0.23$ vs.\ $629\,\mathrm{qubits/m}^2$).

## Repository Structure

- `src/cryostat_model.py` — Smooth dual-envelope five-stage cryostat model (`engineering`, `carnot_20pct`, `carnot_ideal`), NIST 304-SS conductivity integrals, and Saadatmand 2026 Table II NbTi sub-$4\,\mathrm{K}$ interconnect tiers.
- `src/environments.py` — External overburden ($\Phi_{\mathrm{ext}}$) and generalized internal radiopurity + mechanical-stress ($\Phi_{\mathrm{int}}$) benchmarks.
- `src/coupled_ftqc_bounds.py` — Dual-basis $X+Z$, integer-parallel, Xu Table S1 $\tau_{\mathrm{rec}}(d)$ phase-diagram solver (`v2.1.0`).
- `src/generate_figures.py` — Deterministic generator for all 4 vector PDF + 300-DPI PNG figures.
- `data/coupled_ftqc_v2_results.json` — Complete generated `v2.1.0` phase-diagram dataset.
- `figures/` — Generated PDF and PNG figures (`fig1`--`fig4`).
- `manuscript/` — LaTeX source (`main.tex`), BibTeX (`references.bib`, 46 verified entries), compiled 12-page `main.pdf`.
- `tests/test_paper_b_v2.py` — Automated stabilizer-code, Xu Table S1, Cardani/stress, NbTi cryostat, lockout, and BibTeX/manuscript hygiene test suite.
- `dist/` — Compile-verified arXiv submission tarball (`arxiv_paper_b_v2.1.0.tar.gz`), Zenodo archive (`zenodo_archive_v2.1.0.zip`), PDF (`Embodied_FTQC_Phase_Diagrams_v2.1.0.pdf`), and `SHA256SUMS.txt`.

## Reproducing All Results

```bash
uv venv --python 3.12
uv pip install matplotlib numpy pymatching pytest scipy stim

# 1. Regenerate full v2.1.0 coupled phase-diagram dataset
.venv/bin/python src/coupled_ftqc_bounds.py

# 2. Regenerate all 4 vector figures
.venv/bin/python src/generate_figures.py

# 3. Verify all 6 automated physics & manuscript guards
.venv/bin/pytest -v
```
