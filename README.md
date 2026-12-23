# Modular quantum computing and resource estimates

**Xiaoyi Li** · Independent researcher · [ORCID](https://orcid.org/0009-0000-0482-2376)

This repository contains the [superconducting resource model v2.2.0](https://doi.org/10.5281/zenodo.24885016). A separate preprint on erasure statistics cites that model as reference [42] and has its own DOI, version history and reproduction package.

## Erasure statistics · Separate preprint v1.0.0 · 17 December 2026

**[Which erasure statistics suffice for layout and code selection in modular quantum computing?](https://doi.org/10.5281/zenodo.25320659)**

[Read the paper (PDF)](https://zenodo.org/records/25320659/files/Erasure_Statistics_for_Layout_and_Code_Selection.pdf) · [Reproduction package (ZIP)](https://zenodo.org/records/25320659/files/Erasure_Statistics_Reproducibility.zip) · [DOI 10.5281/zenodo.25320659](https://doi.org/10.5281/zenodo.25320659) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Which records of simultaneous erasures should a modular processor retain? The [seven-site example](https://xyl369.github.io/vmad-research/#code-selection) shows two synthetic erasure models with identical single-site and pair rates that favor opposite layouts of the Steane code. Theorems 6 and 7 examine a different decision. On a fixed grid of designs, selecting the code family with the lowest feasible installed power requires 16 prespecified linear means of the erasure distribution in the reference model. One suffices when inner patches fail independently and any patch fault counts as a block failure. Choosing a layout within that family can still require more information.

For this study, extract the Zenodo ZIP and open `reproduction/README.md`. From the `reproduction/` directory, run `python3 -B verify_all.py` with Python 3.10 or newer to check the reference outputs offline. The instructions below apply to the earlier resource model.

### Author contribution and AI assistance

Xiaoyi Li set the research direction and specified that the analysis should establish how many means are necessary and sufficient for code-family selection and how that number depends on the assumed fault model. As sole author, Li reviewed the manuscript and takes responsibility for the research design, mathematical analysis, computational results and their interpretation.

OpenAI Codex and Google Gemini (via Antigravity) assisted with the literature search, mathematical arguments and counterexamples, code, numerical analysis and manuscript review. Gemini helped construct the two-point example in Fig. 1. AI assistance extended to the derivation and computational testing of Theorems 6 and 7. Codex drafted and revised the English text and wrote the plotting code. [AI disclosure in the preprint, p. 25](https://zenodo.org/records/25320659/files/Erasure_Statistics_for_Layout_and_Code_Selection.pdf#page=25).

## Earlier study of superconducting resource budgets

**Preprint v2.2.0 · 3 December 2026**

[Read the paper (PDF)](manuscript/main.pdf) · [Numerical results](data/coupled_ftqc_v2_results.json) · [Model](src/coupled_ftqc_bounds.py) · [DOI 10.5281/zenodo.24885016](https://doi.org/10.5281/zenodo.24885016)

The files, GitHub release and [citation metadata](CITATION.cff) here belong to **v2.2.0**. The [model](src/coupled_ftqc_bounds.py#L281-L298) optimizes a conditional annual T-gate estimate over code distance under a power cap and a 1% budget for the errors it counts.

**Scope clarification · 16 December 2026.** The model does not separately budget residual errors in distilled magic states or verify that a matching factory schedule can deliver them. Its gate counts cannot establish that an entire computation would finish within a 1% failure budget.

## One comparison to reproduce

The following [10 MW estimates](data/coupled_ftqc_v2_results.json) use the deep LNGS shielding scenario, a `[[4,1,2]]` modular outer code, 4 K SFQ control, stainless-steel wiring below 4 K and the engineering cooling model. Every modeled burst causes a chip erasure (η<sub>cat</sub> = 1).

| PCB background assumption | Optimal distance | Modeled T gates per year |
|---|---:|---:|
| Standard FR408HR | 31 | 1.64 × 10⁹ |
| PCB term switched off, other backgrounds retained | 37 | 1.08 × 10¹² |

The ratio of about 661 compares **two background assumptions**. Switching off the PCB term is a counterfactual. At η<sub>cat</sub> = 1 the localized-burst contribution vanishes, so changing the local decoder cannot explain the difference.

A separate [cryogenic comparison](data/coupled_ftqc_v2_results.json#L20471-L20480) holds the ambient temperature at 300 K and uses 4 K Cryo-CMOS control. The stainless-steel and NbTi configurations give 23.34 W and 1.69 W per physical qubit, respectively. The [configurations](src/cryostat_model.py#L162-L201) also differ in the 4 K readout budget and lower-stage heat loads. This comparison cannot isolate the effect of cable material.

## Reproduce from a clean checkout

**Reproduction note · 14 December 2026.** The original v2.2.0 source archive expects an external calibration at a machine-specific path. Use this branch or [the self-contained code snapshot](https://github.com/xyl369/embodied-ftqc-bounds/tree/e56deb18507c0ece9e0fe8abd5869b5b4ab200ad), which includes [the calibration](data/companion_stim_calibration.json). The [v2.2.0 Zenodo description](https://doi.org/10.5281/zenodo.24885016) includes the scope and reproduction clarifications as of 17 December. The archived files are unchanged.

Run these commands in a fresh checkout using Python 3.12 and [uv](https://docs.astral.sh/uv/). The model and plotting commands overwrite generated results and figures.

```bash
uv sync --frozen
unset COMPANION_STIM_JSON
.venv/bin/python src/coupled_ftqc_bounds.py
.venv/bin/python src/generate_figures.py
.venv/bin/python -m pytest -q
```

In `lockout_table_10MW`, select `site_label = "Deep LNGS"` and compare `pcb_standard` with `no_pcb_switch` under `results.engineering__B_sfq_4K__xu_4_1_2`. The fields are `C_T` and `d_opt`. Regeneration with the bundled calibration reproduced the numerical fields of the archived results in a local check. The companion version in the output metadata changed from 1.2.0 to 1.3.0.

## Where decoding enters the model

The [surface-code simulation](https://doi.org/10.5281/zenodo.24884881) supplies baseline fits for both memory bases and selected 198 μs Z-biased phase-burst curves at distances 7, 9, 11 and 13. The [loader](src/coupled_ftqc_bounds.py#L129-L171) floors each modeled local probability at one divided by the shot count for logarithmic fitting. For example, zero observed Soft-Halo failures in 15,000 shots at distance 13 produce a modeling input of 1/15,000. This floor is not a confidence bound.

The [14 monolithic cases](data/coupled_ftqc_v2_results.json#L19312-L19481) cover two surface shielding assumptions and seven chip-erasure fractions at 10 MW with 4 K Cryo-CMOS. They compare blind, hard-erasure and Bayesian-convolved decoding. Across this grid the maximum relative change in the optimized continuous T-gate budget between Bayesian and blind decoding is below 7.53 × 10⁻⁸. Inspect `mono_bayes / mono_blind - 1` in `catastrophic_bifurcation`.

This small difference is specific to the assumed rates and budgets. The optimizer extrapolates the localized curves to distances 19–37 in these cases. End-to-end trigger errors and room-temperature decoder power are outside this comparison. The result does not establish a general lack of benefit from burst-aware decoding.

## Model components and citation

- [Backgrounds and shielding](src/environments.py) · [Cryogenic loads](src/cryostat_model.py) · [Distance optimization and outer-code recovery](src/coupled_ftqc_bounds.py)
- [Four figures](figures) · [Regression tests](tests/test_paper_b_v2.py) · [References](manuscript/references.bib)

Xiaoyi Li, *Internal Background Limits, Modular Erasure Overhead, and Cryogenic Power Trade-offs in Superconducting Fault-Tolerant Quantum Computation*, v2.2.0. [Version DOI](https://doi.org/10.5281/zenodo.24885016) · [All versions](https://doi.org/10.5281/zenodo.24734478) · [Citation metadata](CITATION.cff)

The author reports no external funding and no competing financial or non-financial interests. The repository is released under the [MIT License](LICENSE).
