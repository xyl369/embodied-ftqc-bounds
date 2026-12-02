"""
Publication-Grade Vector Figure Generator for Paper B v2.0
==========================================================
Reads `data/coupled_ftqc_v2_results.json` and generates 4 clean phase-diagram figures:
  1. fig1_radiopurity_lockout_phase.{pdf,png}
  2. fig2_micro_macro_bifurcation.{pdf,png}
  3. fig3_dual_envelope_cryostat.{pdf,png}
  4. fig4_parametric_power_scaling.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.7,
    "lines.markersize": 5.0,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_fig1(data: dict, out_dir: Path) -> None:
    pg = data["phase_grid_2d"]
    phi_ext = np.array(pg["phi_ext_grid"])
    phi_int = np.array(pg["phi_int_grid"])
    Z = np.log10(np.maximum(np.array(pg["xu412_eng_sfq_10mw"]), 1.0))

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

    # Panel (a): 2D Lockout Heatmap (10 MW Engineering SFQ, Xu [[4,1,2]])
    ax = axes[0]
    im = ax.pcolormesh(np.log10(phi_ext), np.log10(phi_int), Z, shading="auto", cmap="viridis")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"$\log_{10}\mathcal{C}_T^{\mathrm{cont}}$ [$T$-gates/yr]")
    diag = np.linspace(-7, -2, 50)
    ax.plot(diag, diag, "w--", lw=1.2, label=r"$\Phi_{\mathrm{int}}=\Phi_{\mathrm{ext}}$")
    ax.scatter([np.log10(1.69e-2), np.log10(1.5e-4), np.log10(2.58e-8)],
               [np.log10(5.43e-3)]*3, c="#ff5555", edgecolor="black", s=55, zorder=5, label="Standard PCB (Cardani 2023)")
    ax.scatter([np.log10(2.58e-8)], [np.log10(1.20e-5)], c="#00e676", edgecolor="black", marker="D", s=60, zorder=5, label="LNGS w/o PCB (Comp. F)")
    ax.set_xlabel(r"$\log_{10}\Phi_{\mathrm{ext}}$ [$\mathrm{cm}^{-2}\mathrm{s}^{-1}$] (overburden)")
    ax.set_ylabel(r"$\log_{10}\Phi_{\mathrm{int}}$ [$\mathrm{cm}^{-2}\mathrm{s}^{-1}$] (internal PCB/package)")
    ax.set_title(r"(a) Radiopurity lockout ($10\,\mathrm{MW}$, Eng. SFQ, Xu $[[4,1,2]]$)")
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.90)

    # Panel (b): 1D Cross-sections vs Phi_int at equal 10 MW Engineering COP vs 1 MW Carnot
    ax = axes[1]
    site_refs = [
        ("Surface + Pb/Cu", 1.686e-2, "#c0392b", "--"),
        ("Shallow NEXUS", 1.5e-4, "#e67e22", "-."),
        ("Deep LNGS", 2.58e-8, "#1f618d", "-"),
    ]
    for label, pe, col, ls in site_refs:
        idx_ext = int(np.argmin(np.abs(phi_ext - pe)))
        vals = np.array(pg["xu412_eng_sfq_10mw"])[:, idx_ext]
        ax.plot(phi_int, vals, color=col, linestyle=ls, label=f"{label} (10 MW Eng. SFQ)")
    idx_lngs = int(np.argmin(np.abs(phi_ext - 2.58e-8)))
    ax.plot(phi_int, np.array(pg["xu412_eng_cryo_10mw"])[:, idx_lngs], color="#7d3c98", linestyle=":", lw=1.7, label="Deep LNGS (10 MW Eng. Cryo)")
    ax.plot(phi_int, np.array(pg["xu412_carnot_sfq_1mw"])[:, idx_lngs], color="#1e8449", linestyle=(0, (3, 1, 1, 1)), lw=1.6, label="Deep LNGS (1 MW 20% Carnot)")
    ax.axvline(5.43e-3, color="#555555", linestyle=":", lw=1.1)
    ax.text(5.43e-3 * 0.72, 1.4e10, "Standard PCB\n(Cardani 2023)", ha="left", fontsize=7.2, color="#333333")
    ax.axvline(1.20e-5, color="#1e8449", linestyle=":", lw=1.1)
    ax.text(1.20e-5 * 0.72, 6.0e10, "No-PCB\n(Comp. F)", ha="left", fontsize=7.2, color="#1e8449")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"Internal cryostat/PCB flux $\Phi_{\mathrm{int}}$ [$\mathrm{cm}^{-2}\mathrm{s}^{-1}$] (cleaner $\rightarrow$)")
    ax.set_ylabel(r"Continuous ceiling $\mathcal{C}_T^{\mathrm{cont}}$ [$T$-gates/yr]")
    ax.set_title(r"(b) Unlocking deep-underground gain via PCB removal")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig1_radiopurity_lockout_phase")


def plot_fig2(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

    # Panel (a): Micro-macro catastrophic branching bifurcation (Surface + Pb/Cu, 10 MW Engineering Cryo-CMOS)
    ax = axes[0]
    sub = [r for r in data["catastrophic_bifurcation"] if r["site"] == "surface_pb_cu"]
    etas_plot = [max(r["eta_cat"], 1e-6) for r in sub]
    for key, label, col, ls, mk in [
        ("mono_bayes", "Monolithic + Bayes-Conv. (Paper A)", "#1e8449", "-", "D"),
        ("mono_blind", "Monolithic + Burst-Blind (Paper A)", "#2980b9", "--", "o"),
        ("mono_hard_erasure", "Monolithic + Hard-Erasure (Paper A)", "#c0392b", "-.", "s"),
        ("xu_4_1_2", r"Xu et al. $[[4,1,2]]$ ($m_{\mathrm{mod}}=6$)", "#7d3c98", "-", "^"),
        ("even_12_10_2", r"Even-$n$ $[[12,10,2]]$ ($m_{\mathrm{mod}}=1.4$)", "#d35400", ":", "v"),
    ]:
        ax.plot(etas_plot, [max(r[key], 1.0) for r in sub], color=col, linestyle=ls, marker=mk, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Catastrophic branching $\eta_{\mathrm{cat}}$ ($10^{-6}$ marks $\eta_{\mathrm{cat}}=0$)")
    ax.set_ylabel(r"Continuous ceiling $\mathcal{C}_T^{\mathrm{cont}}$ [$T$-gates/yr]")
    ax.set_title(r"(a) Micro-macro bifurcation (Surface+Pb, $10\,\mathrm{MW}$ Eng. Cryo)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Recovery window tau_rec sensitivity (25 - 1000 us, 10 MW Eng SFQ)
    ax = axes[1]
    for site, rp, label_pfx, col in [
        ("surface_pb_cu", "pcb_standard", "Surface+Pb (Std PCB)", "#c0392b"),
        ("deep_lngs", "pcb_standard", "LNGS (Std PCB)", "#e67e22"),
        ("deep_lngs", "no_pcb_switch", "LNGS (No-PCB Comp. F)", "#1f618d"),
    ]:
        rows = [r for r in data["tau_rec_sensitivity"] if r["site"] == site and r["radiopurity"] == rp]
        ts = [r["tau_rec_us"] for r in rows]
        ax.plot(ts, [r["xu_4_1_2"] for r in rows], color=col, linestyle="-", marker="o", label=f"{label_pfx}: Xu $[[4,1,2]]$")
        ax.plot(ts, [r["xu_7_1_3"] for r in rows], color=col, linestyle="--", marker="^", alpha=0.82, label=f"{label_pfx}: Xu $[[7,1,3]]$")
    ax.axvline(270.0, color="#444444", linestyle=":", lw=1.0)
    ax.text(295.0, 1.4e11, r"Xu $270\,\mu\mathrm{s}$", fontsize=7.4, color="#333333")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Outer recovery window $\tau_{\mathrm{rec}}$ [$\mu\mathrm{s}$]")
    ax.set_ylabel(r"Continuous ceiling $\mathcal{C}_T^{\mathrm{cont}}$ [$T$-gates/yr]")
    ax.set_title(r"(b) Recovery-window sensitivity ($10\,\mathrm{MW}$ Eng. SFQ)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig2_micro_macro_bifurcation")


def plot_fig3(data: dict, out_dir: Path) -> None:
    ct = data["cryostat_dual_envelope"]
    Ts = [r["T_env_K"] for r in ct]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel (a): Smooth monotonic dual-envelope power per qubit vs T_env (ZERO 50 K jump)
    ax = axes[0]
    for tier, label, col in [
        ("A_coax085", r"$0.085''$ Coax + HEMT", "#7f8c8d"),
        ("B_cryocmos_4K", r"$4\,\mathrm{K}$ Cryo-CMOS ($1\,\mathrm{mW/q}$)", "#c0392b"),
        ("B_sfq_4K", r"$4\,\mathrm{K}$ SFQ ($10\,\mu\mathrm{W/q}$)", "#1f618d"),
    ]:
        y_eng = [r["engineering"][tier] for r in ct]
        y_car = [r["carnot_20pct"][tier] for r in ct]
        ax.plot(Ts, y_eng, color=col, linestyle="-", marker="o", label=f"{label} (Eng. COP)")
        ax.plot(Ts, y_car, color=col, linestyle="--", marker="s", alpha=0.75, label=f"{label} (20% Carnot)")
        ax.fill_between(Ts, y_car, y_eng, color=col, alpha=0.10)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Ambient heat-sink temperature $T_{\mathrm{env}}$ [K]")
    ax.set_ylabel(r"Heat rejected per physical qubit $P_{1q}$ [W/q]")
    ax.set_title(r"(a) Dual-envelope cryostat power (smooth, no $50\,\mathrm{K}$ cliff)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Passive vacuum radiative density (sigma eps T^4 / P_1q)
    ax = axes[1]
    for tier, label, col in [
        ("B_cryocmos_4K", r"$4\,\mathrm{K}$ Cryo-CMOS", "#c0392b"),
        ("B_sfq_4K", r"$4\,\mathrm{K}$ SFQ", "#1f618d"),
    ]:
        d_eng = [r["rad_flux_W_m2"] / r["engineering"][tier] for r in ct]
        d_car = [r["rad_flux_W_m2"] / r["carnot_20pct"][tier] for r in ct]
        ax.plot(Ts, d_eng, color=col, linestyle="-", marker="o", label=f"{label} (Eng. COP)")
        ax.plot(Ts, d_car, color=col, linestyle="--", marker="s", alpha=0.75, label=f"{label} (20% Carnot)")
        ax.fill_between(Ts, d_eng, d_car, color=col, alpha=0.12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Radiator sink temperature $T_{\mathrm{env}}$ [K]")
    ax.set_ylabel(r"Max continuous qubit density [qubits/$\mathrm{m}^2$]")
    ax.set_title(r"(b) Passive vacuum radiative density ($\epsilon=0.90$, $\propto T^4$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig3_dual_envelope_cryostat")


def plot_fig4(data: dict, out_dir: Path) -> None:
    ps = data["power_scaling"]
    P_grid = np.array(ps["P_env_grid_W"])
    curves = ps["curves"]

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    specs = [
        ("lngs_nopcb__carnot_20pct__B_sfq_4K__xu_4_1_2", r"LNGS (No-PCB) | 20% Carnot SFQ | Xu $[[4,1,2]]$", "#1e8449", "--", "^"),
        ("lngs_nopcb__engineering__B_sfq_4K__xu_4_1_2", r"LNGS (No-PCB) | Eng. COP SFQ | Xu $[[4,1,2]]$", "#1f618d", "-", "D"),
        ("lngs_nopcb__engineering__B_cryocmos_4K__even_12_10_2", r"LNGS (No-PCB) | Eng. Cryo-CMOS | Even-$n$ $[[12,10,2]]$", "#8e44ad", "-.", "P"),
        ("lngs_nopcb__engineering__B_cryocmos_4K__xu_4_1_2", r"LNGS (No-PCB) | Eng. Cryo-CMOS | Xu $[[4,1,2]]$ ($m=6$)", "#2980b9", "-", "o"),
        ("lngs_stdpcb__engineering__B_sfq_4K__xu_4_1_2", r"LNGS (Std PCB) | Eng. COP SFQ | Xu $[[4,1,2]]$", "#e67e22", "-", "s"),
        ("surface_pb_stdpcb__engineering__B_sfq_4K__xu_4_1_2", r"Surface+Pb (Std PCB) | Eng. COP SFQ | Xu $[[4,1,2]]$", "#c0392b", "--", "v"),
    ]
    for key, label, col, ls, mk in specs:
        ys = np.array(curves[key])
        mask = ys >= 1.0
        ax.plot(P_grid[mask], ys[mask], color=col, linestyle=ls, marker=mk, markersize=4.2, label=label)
    ax.axvline(1.0e6, color="#666666", linestyle=":", lw=1.0)
    ax.text(1.15e6, 2e2, r"$1\,\mathrm{MW}$", fontsize=7.6, color="#444444")
    ax.axvline(1.0e7, color="#666666", linestyle=":", lw=1.0)
    ax.text(1.15e7, 2e2, r"$10\,\mathrm{MW}$", fontsize=7.6, color="#444444")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Continuous facility heat-rejection ceiling $P_{\mathrm{env}}$ [W]")
    ax.set_ylabel(r"Continuous ceiling $\mathcal{C}_T^{\mathrm{cont}}$ [$T$-gates/yr]")
    ax.set_title(r"Facility-power scaling: thermal wall $\rightarrow$ $m_{\mathrm{mod}}$ separation $\rightarrow$ PCB lockout")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    _save(fig, out_dir, "fig4_parametric_power_scaling")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "data" / "coupled_ftqc_v2_results.json").read_text(encoding="utf-8"))
    out_dir = root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1(data, out_dir)
    plot_fig2(data, out_dir)
    plot_fig3(data, out_dir)
    plot_fig4(data, out_dir)
    print(f"Generated all 4 Paper B v2.0 vector figures in {out_dir}")


if __name__ == "__main__":
    main()
