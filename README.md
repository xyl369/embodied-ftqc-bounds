# Embodied FTQC Resource Bounds under Correlated Ionizing-Radiation Bursts and Multi-Stage Cryogenic Heat Leaks (`v1.0.1`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24734479.svg)](https://doi.org/10.5281/zenodo.24734479)
[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF_(13_pp.)-b31b1b.svg)](https://zenodo.org/records/24734479/files/Embodied_FTQC_Resource_Bounds_v1.0.1.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Standalone, zero-new-physics computational physics repository accompanying the `quant-ph` preprint ([Zenodo Preprint & Archive: `10.5281/zenodo.24734479`](https://doi.org/10.5281/zenodo.24734479) · [Direct PDF](https://zenodo.org/records/24734479/files/Embodied_FTQC_Resource_Bounds_v1.0.1.pdf) · [GitHub Release `v1.0.1`](https://github.com/xyl369/embodied-ftqc-bounds/releases/tag/v1.0.1)):

> **Environmental and Thermodynamic Resource Bounds on Embodied Fault-Tolerant Quantum Computation under Correlated Ionizing-Radiation Bursts and Multi-Stage Cryogenic Heat Leaks**  
> **Xiaoyi Li** (ORCID: [0009-0000-0482-2376](https://orcid.org/0009-0000-0482-2376))

## v1.0 Referee-Proof Highlights

1. **Full-Circuit `Stim` + `PyMatching` Correlated-Burst Benchmark (`11,044,000` circuit shots across Suites A–D):**
   - **Suite A (High-Shot Baseline):** $p_{\mathrm{phys}} \in \{1.0, 1.5, 2.0, 3.0, 5.0\}\times 10^{-3}$ including $10^6$ shots at $p=10^{-3}, d=7$, exact 95% Wilson CIs & upper bounds, weighted $\Lambda(10^{-3}) = 12.83 \pm 1.75$ and $\Lambda(5\times 10^{-3}) = 1.92 \pm 0.03$ (bracketing Google Willow's $2.14 \pm 0.02$).
   - **Suite B (Full-Circuit Maximal Bursts):** `DEPOLARIZE1(0.75)` on hit data qubits + `X_ERROR(0.50)` pre-measurement readout & post-reset flips on hit ancillas, comparing **Burst-Blind**, **Exact Burst-Aware Erasure** ($8.6\times\text{--}200\times$ gain), and **Non-Oracle $+1\,a_q$ Hard-Padded Halo** MWPM.
   - **Suite C (Temporal Quasiparticle Tails):** $1.1\,\mu\mathrm{s}$ ideal traps to measured $20\text{--}33\,\mu\mathrm{s}$ Ta/Al recombination (Li *et al.*, *Nat. Commun.* 16, 4677, 2025): Exact ($21\times\text{--}42\times$) and Non-Oracle Halo ($3.1\times\text{--}5.8\times$) gains.
   - **Suite D (Random Die Impact Averaging):** 120 random 2D impact coordinates per $(d, r_b)$ proving boundary clipping reduces failure $3.7\times\text{--}6.2\times$ vs. center worst-case and demonstrating the short-burst hard-overpadding pitfall.
2. **Quantum Singleton-Compliant Multi-Chip Erasure Clusters (`[[4,2,2]]` & `[[13,11,2]]`):**
   - Replaces invalid 2-chip schemes with Xu *et al.* (*PRL* 129, 240502, 2022) `[[4, 2, 2]]` ($N=4$ chips, $k=2$ logical patches, $m_{\mathrm{mod}}=2.0$, exact $\binom{4}{2}=6$ pair-coincidence factor $3\,\Gamma^2\tau_{\mathrm{rec}}t_{\mathrm{cyc}}$) and `[[13, 11, 2]]` ($m_{\mathrm{mod}}=1.182$) across $K_{\mathrm{active}} = 21$ active logical tiles (plus $K_{\mathrm{active}} = 111$ sensitivity).
3. **First- & Second-Law Self-Consistent Multi-Stage Cryostat Model:**
   - Anchored to Krinner *et al.* (2019), Bardin *et al.* (2019), McDermott *et al.* (2018), Fellous-Asiani *et al.* (2021, 2023), and NIST 304 SS conductivity.
   - Explicitly separates industrial DR ($\eta_C=0.20$ at $\ge 50\,\mathrm{K}$) from space ADR/sorption ($\eta_C=0.05$ below $50\,\mathrm{K}$) and compares `A_coax085`, `B_coax047_RT`, `B_cryocmos_4K` (`1 mW/q` AT 4 K), `B_sfq_4K` (`10 µW/q` AT 4 K), and Carnot–Landauer `C_dec10` / `C_rev`.
4. **Uniform Local Pb/Cu Shielding & Hard Continuous-Operation Thermal Cutoff:**
   - Standardized $10\,\mathrm{cm}$ Pb / $5\,\mathrm{cm}$ Cu cryostat shield + shared internal PCB floor $\Phi_{\gamma,\mathrm{int}} = 10^{-5}\,\mathrm{cm^{-2}\,s^{-1}}$ (Cardani *EPJC* 2023), restoring strict deep overburden monotonicity (`Deep Ocean 4 km < LNGS 3.8 km < Antarctica 2 km`).
   - Strictly forbids unphysical macroscopic duty-cycling across $\sim 100\,\mu\mathrm{s}$ transmon coherence, reporting `0` (`Thermally Infeasible`) whenever $P_{\min}^{\mathrm{cont}} > P_{\mathrm{env}}$.

## One-Command Reproduction

```bash
uv sync
uv run python src/stim_burst_sim.py        # Suites A-D (11.04M circuit shots -> data/stim_burst_results.json)
uv run python src/coupled_ftqc_bounds.py   # Coupled FTQC ceilings -> data/coupled_ftqc_results.json
uv run python src/generate_figures.py      # Regenerates all 5 vector PDF + PNG figures in figures/
uv run pytest -v                           # Runs automated physics, BibTeX & manuscript suite (7/7 passed)
```

To compile the manuscript (`manuscript/main.pdf`):
```bash
cd manuscript && ../.venv/bin/tectonic -X compile main.tex
```
