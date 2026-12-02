"""
Publication-Grade Figure Generator for Paper #1, v1.0 (PDF + 220-DPI PNG)
=========================================================================
Reads exact v1.0 simulation outputs (`data/stim_burst_results.json` and
`data/coupled_ftqc_results.json`) plus `src/cryostat_model.py` and `src/environments.py`
to render 5 journal-grade vector PDF + PNG figures in `figures/`:
  - fig1_stim_burst_resilience.{pdf,png}
  - fig2_radiation_error_floor.{pdf,png}
  - fig3_multistage_cryostat_budget.{pdf,png}
  - fig4_embodied_ftqc_tiers.{pdf,png}
  - fig5_shielding_vs_cooling_pareto.{pdf,png}
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cryostat_model import compute_cryostat_power_per_qubit, radiative_flux_W_m2
from environments import get_environments

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.6,
    "axes.titlesize": 10.4,
    "axes.labelsize": 9.8,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def save_both(fig: plt.Figure, stem: str) -> None:
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)
    print(f"VERIFIED: {stem}.pdf ({pdf_p.stat().st_size:,d} B) & .png ({png_p.stat().st_size:,d} B)")


def make_fig1(stim_data: dict) -> None:
    """Figure 1: v1.0 Full-Circuit Stim + PyMatching Spatial, Random-Location & Temporal Resilience."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1))

    # Panel A: Full-circuit p_core=0.75 (data+ancilla+readout), r_b in {1.0, 2.0, 3.0} + Suite D random avg
    colors = {1.0: "#0284c7", 2.0: "#d97706", 3.0: "#b91c1c"}
    labels_r = {
        1.0: r"$r_b=1.0\,a_q$ (5d+4a)",
        2.0: r"$r_b=2.0\,a_q$ (13d+12a)",
        3.0: r"$r_b=3.0\,a_q$ (29d+32a)",
    }
    mc_floor_b = 1.5e-5
    for rb in [1.0, 2.0, 3.0]:
        pts = sorted([r for r in stim_data["suite_b_spatial_burst"] if abs(r["r_b"] - rb) < 1e-9], key=lambda x: x["d"])
        ds = np.array([p["d"] for p in pts])
        pb = np.array([max(p["p_fail_blind"], mc_floor_b) for p in pts])
        pa = np.array([max(p["p_fail_aware"], mc_floor_b) for p in pts])
        ax1.semilogy(ds, pb, marker="o", ls="--", lw=1.5, ms=5.0, color=colors[rb], alpha=0.82,
                     label=f"Center Blind: {labels_r[rb]}")
        ax1.semilogy(ds, pa, marker="s", ls="-", lw=2.0, ms=5.0, color=colors[rb],
                     label=f"Center Exact Erasure: {labels_r[rb]}")

    # Overlay Suite D spatially averaged random die impacts for r_b=3.0
    pts_d3 = sorted([r for r in stim_data["suite_d_random_location"] if abs(r["r_b"] - 3.0) < 1e-9], key=lambda x: x["d"])
    ds_d = np.array([p["d"] for p in pts_d3])
    pb_d = np.array([max(p["p_fail_blind"], mc_floor_b) for p in pts_d3])
    pa_d = np.array([max(p["p_fail_aware"], mc_floor_b) for p in pts_d3])
    ax1.semilogy(ds_d, pb_d, marker="^", ls=":", lw=1.7, ms=6.2, color="#7f1d1d", alpha=0.9,
                 label=r"Random-Loc Avg Blind ($r_b=3.0\,a_q$, 120 locs)")
    ax1.semilogy(ds_d, pa_d, marker="v", ls="-.", lw=1.8, ms=6.2, color="#0f766e",
                 label=r"Random-Loc Avg Exact ($r_b=3.0\,a_q$, 120 locs)")

    ax1.axhline(mc_floor_b, color="#64748b", ls=":", lw=0.9)
    ax1.text(14.8, 1.9e-5, r"MC floor ($<2\times 10^{-5}$, 50k shots)", fontsize=7.4, color="#475569", ha="right")
    ax1.annotate(
        "Boundary clipping lowers\n" "rand-loc avg 4×–6× vs. center",
        xy=(9, 0.0128), xytext=(10.2, 0.09),
        arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=1.0),
        fontsize=7.6, color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fef2f2", ec="#fca5a5", lw=0.8),
    )
    ax1.set_xticks([3, 5, 7, 9, 11, 13, 15])
    ax1.set_ylim(1e-5, 0.95)
    ax1.set_xlabel(r"Rotated Surface-Code Distance $d$")
    ax1.set_ylabel(r"Conditional Burst Failure $P_{\mathrm{fail}\mid\mathrm{burst}}$")
    ax1.set_title(r"A. Full-Circuit Spatial Burst ($p_{\mathrm{core}}=0.75$, Data+Ancilla+RO)", fontweight="bold")
    ax1.grid(True, which="both", ls=":", alpha=0.42)
    ax1.legend(loc="lower left", fontsize=6.7, framealpha=0.95)

    # Panel B: Temporal QP recovery tail (Suite C) showing Blind, Exact Aware, AND Non-Oracle Halo (+1 a_q)
    mc_floor_c = 2.5e-5
    t_styles = [
        (1.0, "#0f766e", "o", r"$1$ cyc ($1.1\,\mu\mathrm{s}$, ideal trap)"),
        (6.0, "#0284c7", "^", r"$\tau_{\mathrm{qp}}=6$ cyc ($6.6\,\mu\mathrm{s}$)"),
        (18.0, "#d97706", "D", r"$\tau_{\mathrm{qp}}=18$ cyc ($20\,\mu\mathrm{s}$, Ta/Al Li 2025)"),
        (30.0, "#b91c1c", "v", r"$\tau_{\mathrm{qp}}=30$ cyc ($33\,\mu\mathrm{s}$, slow tail)"),
    ]
    for tau, col, mk, lbl in t_styles:
        pts = sorted([r for r in stim_data["suite_c_temporal_burst"] if abs(r["tau_rounds"] - tau) < 1e-9], key=lambda x: x["d"])
        ds = np.array([p["d"] for p in pts])
        pb = np.array([max(p["p_fail_blind"], mc_floor_c) for p in pts])
        pa = np.array([max(p["p_fail_aware"], mc_floor_c) for p in pts])
        ph = np.array([max(p["p_fail_halo"], mc_floor_c) for p in pts])
        ax2.semilogy(ds, pb, marker=mk, ls="--", lw=1.4, ms=5.0, color=col, alpha=0.80, label=f"Blind: {lbl}")
        ax2.semilogy(ds, pa, marker=mk, ls="-", lw=2.0, ms=5.0, color=col, label=f"Exact: {lbl}")
        if tau in (18.0, 30.0):
            ax2.semilogy(ds, ph, marker="x", ls="-.", lw=1.4, ms=5.5, color=col, alpha=0.9,
                         label=rf"Non-Oracle Halo ($+1\,a_q$): $\tau={int(tau)}$ cyc")

    ax2.axhline(mc_floor_c, color="#64748b", ls=":", lw=0.9)
    ax2.text(10.95, 3.1e-5, r"MC floor ($<4\times 10^{-5}$, 25k shots)", fontsize=7.4, color="#475569", ha="right")
    ax2.annotate(
        "Long QP tails (τ = 18–30 cyc):\n" "Exact 21×–42×, Non-Oracle Halo 3×–6×",
        xy=(11, 0.0029), xytext=(7.6, 0.34),
        arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.0),
        fontsize=7.5, color="#92400e",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fffbeb", ec="#fcd34d", lw=0.8),
    )
    ax2.set_xticks([5, 7, 9, 11])
    ax2.set_ylim(1.5e-5, 0.95)
    ax2.set_xlabel(r"Rotated Surface-Code Distance $d$")
    ax2.set_ylabel(r"Conditional Burst Failure $P_{\mathrm{fail}\mid\mathrm{burst}}$")
    ax2.set_title(r"B. Temporal QP Tail ($r_b=1.5\,a_q$, $p_{\mathrm{peak}}=0.50$, Data+Ancilla)", fontweight="bold")
    ax2.grid(True, which="both", ls=":", alpha=0.42)
    ax2.legend(loc="lower left", fontsize=6.4, ncol=1, framealpha=0.95)

    fig.suptitle(r"Google Stim + PyMatching Full-Circuit Monte Carlo ($>10^7$ Shots): Spatial, Random-Location & Temporal Resilience", fontweight="bold", y=1.01)
    fig.tight_layout()
    save_both(fig, "fig1_stim_burst_resilience")


def make_fig2(coupled_data: dict) -> None:
    """Figure 2: Monolithic Floors vs Singleton-Compliant [[4, 2, 2]] Four-Chip Erasure Recovery."""
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    curves = coupled_data["error_floor_curves"]
    ds = np.array(curves["surface_lab"]["d"])
    lam = coupled_data["stim_fits"]["1.0e-03"]["Lambda"]
    slam = coupled_data["stim_fits"]["1.0e-03"]["sigma_Lambda"]

    # Uncorrelated Stim baseline
    ax.semilogy(ds, curves["surface_lab"]["baseline_no_burst"], color="#0f172a", lw=2.2, ls=":",
                label=rf"Stim Uncorrelated Baseline ($p=10^{{-3}}$, $\Lambda={lam:.2f}\pm{slam:.2f}$)")

    # Monolithic Willow-calibrated catastrophic floor curves
    specs = [
        ("space_dro", "#dc2626", "-", "o", r"Space L4/L5 DRO (Monolithic; 1 AU GCR $4.0\,\mathrm{cm}^{-2}\mathrm{s}^{-1}$)"),
        ("surface_lab", "#ea580c", "-", "s", r"Surface Lab Unshielded (Monolithic; Willow $\sim 1/\mathrm{hr}$ floor)"),
        ("lunar_psr_diviner", "#d97706", "-", "P", r"Lunar PSR $10\,\mathrm{m.w.e.}$ (Monolithic; GCR secondaries $2\times 10^{-2}$)"),
        ("lunar_aristarchus", "#9333ea", "-", "^", r"Lunar Lava Tube $150\,\mathrm{m.w.e.}$ + 10 cm Pb/Cu (Monolithic)"),
        ("deep_ocean", "#0284c7", "-", "D", r"Deep Ocean $4\,\mathrm{km}$ / LNGS / Antarctica (Monolithic; shared $10^{-5}$ PCB floor)"),
    ]
    for key, col, ls, mk, lbl in specs:
        ax.semilogy(ds, curves[key]["catastrophic_monolithic"], color=col, ls=ls, lw=1.85, marker=mk, markevery=3, ms=5.0, label=lbl)

    # Contrast: Unshielded KREEP Lava Tube
    ax.semilogy(ds, curves["lunar_aristarchus_unshielded"]["catastrophic_monolithic"],
                color="#9333ea", ls=":", lw=1.35, alpha=0.85,
                label=r"Lunar Lava Tube Unshielded KREEP (contrast: $385\times$ higher $\gamma$)")

    # Singleton-compliant [[4, 2, 2]] Four-Chip Erasure Cluster curves
    ax.semilogy(ds, curves["surface_lab"]["erasure_4_2_2"], color="#ea580c", ls="--", lw=1.85,
                label=r"Surface Lab Unshielded + $[[4,2,2]]$ Four-Chip Erasure (caps at $5.3\times 10^9$ $T$)")
    ax.semilogy(ds, curves["surface_lab_pb_shielded"]["erasure_4_2_2"], color="#c2410c", ls="-.", lw=1.55,
                label=r"Surface Lab + 10 cm Pb/Cu + $[[4,2,2]]$ (muon wall: $1.0\times 10^{11}$ $T$)")
    ax.semilogy(ds, curves["deep_ocean"]["erasure_4_2_2"], color="#0284c7", ls="--", lw=2.1,
                label=r"Deep Ocean $4\,\mathrm{km}$ / LNGS + $[[4,2,2]]$ (reaches $<10^{-20}$/cyc)")

    # Willow experimental repetition-code floor reference band (~1e-10/cycle at d=29)
    ax.axhspan(5e-11, 2e-10, color="#fed7aa", alpha=0.45, zorder=1)
    ax.annotate(
        "Google Willow (Nature 2025)\n" r"measured $d=29$ burst floor ($\sim 10^{-10}$/cyc)",
        xy=(29, 1.1e-10), xytext=(30.0, 6.0e-9),
        arrowprops=dict(arrowstyle="->", color="#9a3412", lw=1.0),
        fontsize=7.8, color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fff7ed", ec="#fdba74", lw=0.8),
    )

    ax.annotate(
        r"Utility-scale FTQC ($K_{\mathrm{active}}=21$, $10^{10}$ $T$-gates)" "\n" r"requires $\varepsilon_L^{\mathrm{tile}} \lesssim 5\times 10^{-15}$/cycle",
        xy=(25.0, 5e-15), xytext=(31.5, 4.0e-18),
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.0),
        fontsize=7.8, color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#93c5fd", lw=0.8),
    )

    ax.set_xlim(3, 49)
    ax.set_ylim(1e-23, 2e-2)
    ax.set_xlabel(r"Rotated Surface-Code Distance $d$")
    ax.set_ylabel(r"Per-Tile Logical Error Rate per Cycle $\varepsilon_L^{\mathrm{tile}}(d)$")
    ax.set_title(r"Monolithic Radiation Floors vs. Deep Overburden & Singleton-Compliant $[[4,2,2]]$ Multi-Chip Erasure", fontweight="bold")
    ax.grid(True, which="both", ls=":", alpha=0.40)
    ax.legend(loc="lower left", fontsize=6.9, framealpha=0.95)
    fig.tight_layout()
    save_both(fig, "fig2_radiation_error_floor")


def make_fig3() -> None:
    """Figure 3: v1.0 First-Law/Second-Law Cryostat Power & Space ADR Transition vs Radiative T^4 Wall."""
    # Split grid across 50 K transition so the DR (0.20) -> Space ADR (0.05) discontinuity renders cleanly!
    Ts_cold = np.geomspace(10.0, 49.9, 60)
    Ts_warm = np.geomspace(50.0, 310.0, 80)

    def _eval(ts, tier):
        return np.array([compute_cryostat_power_per_qubit(float(t), tier=tier).total_power_W_per_q for t in ts])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    tier_styles = [
        ("A_coax085", "#b91c1c", "--", 1.8, "Tier A: 0.085\" coax + 15 mW RT ctrl (Krinner 2019)"),
        ("B_coax047_RT", "#d97706", "-.", 1.9, "Tier B-Coax: 0.047\" coax + 1 mW RT ctrl (warm bay <50 K)"),
        ("B_cryocmos_4K", "#1d4ed8", "-", 2.3, "Tier B-Cryo: 4 K Cryo-CMOS (1 mW/q AT 4 K, Bardin 2019)"),
        ("B_sfq_4K", "#0f766e", "-", 2.3, "Tier B-SFQ: 4 K SFQ + optical links (10 $\\mu$W/q AT 4 K)"),
    ]
    for tkey, col, ls, lw, lbl in tier_styles:
        ax1.loglog(Ts_warm, _eval(Ts_warm, tkey) * 1e3, color=col, ls=ls, lw=lw, label=lbl)
        ax1.loglog(Ts_cold, _eval(Ts_cold, tkey) * 1e3, color=col, ls=ls, lw=lw)
        # Connect discontinuity vertically with faint dotted guide
        y_lo = compute_cryostat_power_per_qubit(49.9, tier=tkey).total_power_W_per_q * 1e3
        y_hi = compute_cryostat_power_per_qubit(50.0, tier=tkey).total_power_W_per_q * 1e3
        ax1.loglog([49.9, 50.0], [y_lo, y_hi], color=col, ls=":", lw=1.0, alpha=0.6)

    ax1.axvline(50.0, color="#475569", ls="--", lw=1.0)
    ax1.text(47.0, 5.2e3, r"Space ADR ($\eta_C=0.05$) $\leftarrow$", ha="right", fontsize=7.6, color="#334155", fontweight="bold")
    ax1.text(53.0, 5.2e3, r"$\rightarrow$ Industrial DR ($\eta_C=0.20$)", ha="left", fontsize=7.6, color="#334155", fontweight="bold")

    ax1.annotate(
        "4 K Cryo-CMOS Carnot trap:\n" r"$433\to 87.6\,\mathrm{mW/q}$ (only $4.9\times$)" "\n" r"at $20\,\mathrm{K}$ ($\eta_C=0.05$)",
        xy=(20.0, 87.6), xytext=(11.0, 620.0),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.0),
        fontsize=7.4, color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#93c5fd", lw=0.8),
    )
    ax1.annotate(
        r"4 K SFQ ($10\,\mu\mathrm{W/q}$):" "\n" r"$2.48\,\mathrm{mW/q}$ at $20\,\mathrm{K}$" "\n" r"($174\times$ below $300\,\mathrm{K}$ Cryo-CMOS)",
        xy=(20.0, 2.48), xytext=(11.2, 0.32),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0),
        fontsize=7.4, color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdfa", ec="#5eead4", lw=0.8),
    )
    ax1.set_xlim(10, 320)
    ax1.set_ylim(0.2, 1.2e4)
    ax1.set_xlabel(r"Ambient Thermal Sink Temperature $T_{\mathrm{env}}$ [K]")
    ax1.set_ylabel(r"Net Heat Rejected per Physical Qubit $P_{1q}$ [mW/q]")
    ax1.set_title("A. First-Law Cryostat & Control Power Across Architectural Tiers", fontweight="bold")
    ax1.grid(True, which="both", ls=":", alpha=0.42)
    ax1.legend(loc="lower right", fontsize=6.9, framealpha=0.96)

    # Panel B: Continuous qubit density per m^2 of passive vacuum radiator (T^4 radiative wall)
    q_cold = np.array([radiative_flux_W_m2(float(t), 0.90) for t in Ts_cold])
    q_warm = np.array([radiative_flux_W_m2(float(t), 0.90) for t in Ts_warm])
    for tkey, col, ls, lw, lbl in [
        ("B_sfq_4K", "#0f766e", "-", 2.3, "Tier B-SFQ (4 K SFQ + optical links)"),
        ("B_cryocmos_4K", "#1d4ed8", "-", 2.2, "Tier B-Cryo (4 K Cryo-CMOS, 1 mW/q)"),
        ("B_coax047_RT", "#d97706", "-.", 1.8, "Tier B-Coax (0.047\" coax + warm bay)"),
    ]:
        ax2.loglog(Ts_warm, q_warm / _eval(Ts_warm, tkey), color=col, ls=ls, lw=lw, label=lbl)
        ax2.loglog(Ts_cold, q_cold / _eval(Ts_cold, tkey), color=col, ls=ls, lw=lw)

    ax2.axvline(50.0, color="#475569", ls="--", lw=1.0)
    ax2.axhline(1.0, color="#64748b", ls=":", lw=0.9)

    for T_mark, tier_m, lbl, ox, oy, col in [
        (18.1, "B_cryocmos_4K", "18.1 K Passive PSR (Cryo-CMOS):\n0.07 q/m² → 0 qubits on 10 mW!", 22.0, 0.018, "#1d4ed8"),
        (18.1, "B_sfq_4K", "18.1 K Passive PSR (SFQ):\n2.5 q/m² → only 4 q on 10 mW!", 24.0, 12.0, "#0f766e"),
        (300.0, "B_sfq_4K", "300 K Radiator (SFQ):\n2.9×10⁴ q/m²", 88.0, 7.5e3, "#0f766e"),
    ]:
        val = radiative_flux_W_m2(T_mark, 0.90) / compute_cryostat_power_per_qubit(T_mark, tier=tier_m).total_power_W_per_q
        ax2.plot(T_mark, val, "o", color=col, ms=6.0, markeredgecolor="#0f172a", zorder=6)
        ax2.annotate(
            lbl, xy=(T_mark, val), xytext=(ox, oy),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.95),
            fontsize=7.3, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.26", fc="#ffffff", ec=col, lw=0.8),
        )

    ax2.set_xlim(10, 320)
    ax2.set_ylim(0.01, 1e5)
    ax2.set_xlabel(r"Vacuum Radiator Sink Temperature $T_{\mathrm{env}}$ [K]")
    ax2.set_ylabel(r"Continuous Qubit Density $\sigma_{\mathrm{SB}}\epsilon T_{\mathrm{env}}^4 / P_{1q}$ [qubits/m$^2$]")
    ax2.set_title(r"B. Radiative $T^4$ Wall & Space ADR Penalty in Cryogenic Vacuum", fontweight="bold")
    ax2.grid(True, which="both", ls=":", alpha=0.42)
    ax2.legend(loc="upper left", fontsize=7.1, framealpha=0.96)

    fig.suptitle("Thermodynamically Self-Consistent Multi-Stage Cryostat & Control Power Physics", fontweight="bold", y=1.01)
    fig.tight_layout()
    save_both(fig, "fig3_multistage_cryostat_budget")


def make_fig4(coupled_data: dict) -> None:
    """Figure 4: Continuous Embodied FTQC Ceilings with Hard Thermal Cutoff & [[4,2,2]] Erasure."""
    envs = get_environments()
    lookup = {(r["env_key"], r["tier"], r["burst_model"]): r for r in coupled_data["tier_matrix"]}
    order = [
        "lunar_psr_passive",
        "space_dro",
        "lunar_aristarchus",
        "lunar_psr_diviner",
        "surface_lab",
        "east_antarctica",
        "lngs_underground",
        "deep_ocean",
    ]
    env_by_key = {e.key: e for e in envs}
    labels = [env_by_key[k].short_label for k in order]
    y = np.arange(len(order))

    def _log_val(k, tier, bmod):
        r = lookup[(k, tier, bmod)]
        if not r["continuous_feasible"] or r["C_T_continuous"] < 1.0:
            return 0.0
        return math.log10(r["C_T_continuous"])

    c_norad_C10 = [_log_val(k, "C_dec10", "none") for k in order]
    c_422_C10 = [_log_val(k, "C_dec10", "erasure_4_2_2") for k in order]
    c_422_SFQ = [_log_val(k, "B_sfq_4K", "erasure_4_2_2") for k in order]
    c_422_Cryo = [_log_val(k, "B_cryocmos_4K", "erasure_4_2_2") for k in order]
    c_mono_Cryo = [_log_val(k, "B_cryocmos_4K", "catastrophic_monolithic") for k in order]

    fig, ax = plt.subplots(figsize=(11.6, 6.1))
    h = 0.155
    ax.barh(y + 2*h, c_norad_C10, height=h, color="#93c5fd", edgecolor="#1e3a8a", lw=0.6,
            label=r"Tier C ($c_{\mathrm{dec}}=10$, No Radiation): Carnot–Landauer + $K_{\mathrm{active}}=21$")
    ax.barh(y + 1*h, c_422_C10, height=h, color="#3b82f6", edgecolor="#0f172a", lw=0.6,
            label=r"Tier C ($c_{\mathrm{dec}}=10$, $[[4,2,2]]$ Radiation-Coupled)")
    ax.barh(y + 0*h, c_422_SFQ, height=h, color="#0f766e", edgecolor="#042f2e", lw=0.7,
            label=r"Tier B-SFQ ($10\,\mu\mathrm{W/q}$ 4 K SFQ + Optical, $[[4,2,2]]$ Continuous)")
    ax.barh(y - 1*h, c_422_Cryo, height=h, color="#d97706", edgecolor="#78350f", lw=0.7,
            label=r"Tier B-Cryo ($1\,\mathrm{mW/q}$ 4 K Cryo-CMOS, $[[4,2,2]]$ Continuous)")
    ax.barh(y - 2*h, c_mono_Cryo, height=h, color="#dc2626", edgecolor="#7f1d1d", lw=0.6,
            label=r"Monolithic Chip Floor (4 K Cryo-CMOS; Willow-cal. rare bursts)")

    ax.axvline(math.log10(coupled_data["lloyd_1yr"]), color="#7f1d1d", ls="--", lw=1.7,
               label=r"Abstract Lloyd Reference ($10^{61.2}$ ops/yr for $10^3\,\mathrm{kg}$)")
    ax.axvline(10.0, color="#475569", ls=":", lw=1.3, label=r"Utility-scale Shor / chemistry ($\sim 10^{10}$ $T$-gates)")

    # Explicit "THERMALLY INFEASIBLE (0 cont. T)" labels for sites blocked by Hard Continuous Thermal Cutoff!
    for idx, k in enumerate(order):
        rCryo = lookup[(k, "B_cryocmos_4K", "erasure_4_2_2")]
        rSFQ = lookup[(k, "B_sfq_4K", "erasure_4_2_2")]
        if not rCryo["continuous_feasible"]:
            if not rSFQ["continuous_feasible"]:
                ax.text(0.5, idx - 0.14, rf"Cryo-CMOS & SFQ: INFEASIBLE ($N_{{\max}}={rSFQ['N_max_qubits']}$ q)",
                        va="center", fontsize=7.2, color="#991b1b", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.18", fc="#fef2f2", ec="#fca5a5", lw=0.6))
            else:
                ax.text(0.5, idx - h - 0.03, rf"Cryo-CMOS: INFEAS ($N_{{\max}}={rCryo['N_max_qubits']:,d}$ q)",
                        va="center", fontsize=7.0, color="#b45309", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xlim(0, 64)
    ax.set_xlabel(r"Continuous $1\,\mathrm{yr}$ Non-Clifford $T$-Gate Ceiling ($K_{\mathrm{active}}=21$): $\log_{10}(\mathcal{C}_{T}^{\mathrm{cont}})$")
    ax.set_title(r"Full-Stack Continuous Embodied FTQC Ceilings ($[[4,2,2]]$ Erasure & Hard Continuous Thermal Cutoff)", fontweight="bold")
    ax.grid(axis="x", ls=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.96)
    fig.tight_layout()
    save_both(fig, "fig4_embodied_ftqc_tiers")


def make_fig5(coupled_data: dict) -> None:
    """Figure 5: Unified Radiation-Shielding vs Cryogenic-Cooling Pareto Map (SFQ4K & Cryo4K)."""
    envs = get_environments()
    lookup = {(r["env_key"], r["tier"], r["burst_model"]): r for r in coupled_data["tier_matrix"]}

    fig, ax = plt.subplots(figsize=(10.8, 5.8))

    # Plot continuous [[4,2,2]] B_sfq_4K (filled) and B_cryocmos_4K (open) connected by vertical arrows!
    # For thermally infeasible Cryo-CMOS sites, mark on the bottom "Thermally Infeasible" band!
    infeas_y = 3.0e5
    ax.axhspan(1.2e5, 8.0e5, color="#fee2e2", alpha=0.45, zorder=1)
    ax.axhline(8.0e5, color="#b91c1c", ls=":", lw=1.0)
    ax.text(4.6e-6, 1.85e5, "HARD CONTINUOUS THERMAL CUTOFF (0 cont. T)",
            fontsize=6.9, color="#991b1b", fontweight="bold")

    ann_cfg = {
        "deep_ocean": ("o", "#0284c7", (3.5e-5, 5.5e15),
                       "Deep Ocean 4 km (275 K, 100 MW)\nHIGH-THROUGHPUT OPTIMUM\nCryo-CMOS: 7.1×10¹⁴ | SFQ: 1.9×10¹⁶ T/yr"),
        "lngs_underground": ("s", "#2563eb", (5.5e-5, 1.8e13),
                             "Underground LNGS (285 K, 1 MW)\nCryo-CMOS: 9.8×10¹² | SFQ: 2.5×10¹⁴ T/yr"),
        "east_antarctica": ("^", "#0f766e", (3.8e-5, 1.2e11),
                            "East Antarctica 2 km (263 K, 32 kW)\nCryo-CMOS: 4.2×10¹¹ | SFQ: 1.1×10¹³ T/yr"),
        "surface_lab": ("D", "#ea580c", (1.8e-1, 4.5e10),
                        "Surface Lab (300 K, 10 MW)\nRADIATION-LOCKED: 5.3×10⁹ T/yr\n(All tiers identical! Pb shield → 10¹¹)"),
        "lunar_psr_diviner": ("P", "#7c3aed", (1.2e-2, 4.0e11),
                              "Lunar PSR Diviner (20 K, 113 W)\nCryo-CMOS: INFEAS (0) | SFQ: 2.9×10⁹ T/yr\n(134× above 360 W warm lava tube!)"),
        "lunar_aristarchus": ("v", "#9333ea", (2.6e-3, 4.0e7),
                              "Lunar Lava Tube + Pb/Cu (250 K, 360 W)\nCryo-CMOS: INFEAS (0) | SFQ: 2.1×10⁷ T/yr"),
        "space_dro": ("X", "#dc2626", (1.8e-1, 1.4e7),
                      "Space L4/L5 DRO (30 K, 100 W)\nDOUBLE JEOPARDY: 1 AU GCR + T⁴ wall\nCryo-CMOS: INFEAS | SFQ: 1.7×10⁶ T/yr"),
        "lunar_psr_passive": ("*", "#1d4ed8", (1.4e-3, 1.6e6),
                              "Lunar PSR Passive (18.1 K, 10 mW)\nCRYO ARCHIVE (E_a=0.35 eV: ~10⁹¹×)\nINFEASIBLE even under 4 K SFQ (4 qubits)"),
    }

    # Small multiplicative x jitter ONLY for the 3 overlapping 1e-5 deep sites so markers remain visually distinct
    x_jitter = {"deep_ocean": 0.88, "lngs_underground": 1.00, "east_antarctica": 1.15}

    for env in envs:
        x_flux = env.total_raw_flux_cm2_s * x_jitter.get(env.key, 1.0)
        r_sfq = lookup[(env.key, "B_sfq_4K", "erasure_4_2_2")]
        r_cryo = lookup[(env.key, "B_cryocmos_4K", "erasure_4_2_2")]
        y_sfq = r_sfq["C_T_continuous"] if r_sfq["continuous_feasible"] else infeas_y
        y_cryo = r_cryo["C_T_continuous"] if r_cryo["continuous_feasible"] else infeas_y

        mk, col, (tx, ty), text = ann_cfg[env.key]
        ms = 12.5 if mk == "*" else 8.8

        # Draw SFQ (filled) and Cryo-CMOS (hollow) + connecting vertical line
        ax.loglog(x_flux, y_sfq, marker=mk, markersize=ms, color=col, markeredgecolor="#0f172a", markeredgewidth=0.9, zorder=7)
        if abs(y_cryo - y_sfq) / max(y_sfq, 1.0) > 0.15:
            ax.loglog(x_flux, y_cryo, marker=mk, markersize=ms * 0.82, markerfacecolor="white",
                      markeredgecolor=col, markeredgewidth=1.5, zorder=6)
            ax.plot([x_flux, x_flux], [y_cryo, y_sfq], color=col, ls=":", lw=1.2, alpha=0.75, zorder=5)

        ax.annotate(
            text, xy=(x_flux, y_sfq), xytext=(tx, ty),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.95, alpha=0.88),
            fontsize=7.3, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.28", fc="#ffffff", ec=col, lw=0.85, alpha=0.96),
            zorder=8,
        )

    ax.axhline(1e10, color="#475569", ls="--", lw=1.1, alpha=0.8)
    ax.text(2.2e-5, 1.45e10, r"Utility-scale FTQC benchmark ($\sim 10^{10}$ $T$-gates/yr)", fontsize=7.8, color="#334155")

    # Legend proxy for Filled (4 K SFQ) vs Hollow (4 K Cryo-CMOS)
    ax.plot([], [], marker="o", ms=7.5, color="#334155", ls="none", label="Filled marker: 4 K SFQ + optical links ($10\\,\\mu\\mathrm{W/q}$)")
    ax.plot([], [], marker="o", ms=7.0, markerfacecolor="white", markeredgecolor="#334155", markeredgewidth=1.4, ls="none",
            label="Hollow marker: 4 K Cryo-CMOS ($1\\,\\mathrm{mW/q}$, space ADR $<50$ K)")

    ax.set_xlim(4.0e-6, 18.0)
    ax.set_ylim(1.2e5, 8.0e16)
    ax.set_xlabel(r"Active Environmental Ionizing Flux $\Phi_{\mathrm{CR,pen}}+\Phi_{\gamma}$ [$\mathrm{cm}^{-2}\,\mathrm{s}^{-1}$]  ($\leftarrow$ Deeper Shielding)")
    ax.set_ylabel(r"Continuous $[[4,2,2]]$ Embodied FTQC Ceiling $\mathcal{C}_{T}^{\mathrm{cont}}$ [$T$-gates/yr]")
    ax.set_title(r"Radiation-Shielding vs. Cryogenic-Control Pareto Landscape ($K_{\mathrm{active}}=21$, Uniform Pb/Cu Shielding)", fontweight="bold")
    ax.grid(True, which="both", ls=":", alpha=0.42)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.96)
    fig.tight_layout()
    save_both(fig, "fig5_shielding_vs_cooling_pareto")


if __name__ == "__main__":
    stim_data = json.loads((DATA_DIR / "stim_burst_results.json").read_text(encoding="utf-8"))
    coupled_data = json.loads((DATA_DIR / "coupled_ftqc_results.json").read_text(encoding="utf-8"))
    make_fig1(stim_data)
    make_fig2(coupled_data)
    make_fig3()
    make_fig4(coupled_data)
    make_fig5(coupled_data)
    print("\nALL 5 v1.0 PUBLICATION FIGURES GENERATED.")
