"""
Vector Figure Generator for Coupled Superconducting FTQC Resource Study (v2.2.0)
================================================================================
Reads `data/coupled_ftqc_v2_results.json` and generates 4 vector PDF + 300-DPI PNG figures:
  1. fig1_radiopurity_lockout_phase.{pdf,png}
  2. fig2_micro_macro_bifurcation.{pdf,png}
  3. fig3_dual_envelope_cryostat.{pdf,png}  (panel b: 5-parameter tornado sensitivity)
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
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.3,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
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

    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.35))

    # Panel (a): 2D T-gate budget across (Phi_ext, Phi_int) at eta_cat = 1
    ax = axes[0]
    im = ax.pcolormesh(np.log10(phi_ext), np.log10(phi_int), Z, shading="auto", cmap="viridis")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"$\log_{10} N_T^{\max}$ [$T$-gates] ($1\,\mathrm{yr},\ \varepsilon_{\mathrm{tot}}=10^{-2}$)")
    diag = np.linspace(-7, -1.5, 50)
    ax.plot(diag, diag, "w--", lw=1.2, label=r"$\Phi_{\mathrm{int}}=\Phi_{\mathrm{ext}}$")
    ax.scatter([np.log10(1.70e-2), np.log10(1.5e-4), np.log10(2.58e-8)],
               [np.log10(5.43e-3)] * 3, c="#ff5555", edgecolor="black", s=52, zorder=5, label="Standard PCB (Cardani 2023)")
    ax.scatter([np.log10(2.58e-8)], [np.log10(1.20e-2)], c="#ffaa00", edgecolor="black", marker="s", s=52, zorder=5, label="Unisolated stress (10 mHz)")
    ax.scatter([np.log10(2.58e-8)], [np.log10(1.20e-5)], c="#00e676", edgecolor="black", marker="D", s=58, zorder=5, label="LNGS No-PCB + stress-iso.")
    ax.set_xlabel(r"$\log_{10}\Phi_{\mathrm{ext}}$ [$\mathrm{cm}^{-2}\mathrm{s}^{-1}$] (overburden + $\gamma$ shield)")
    ax.set_ylabel(r"$\log_{10}\Phi_{\mathrm{int}}$ [$\mathrm{cm}^{-2}\mathrm{s}^{-1}$] (internal rad. + stress)")
    ax.set_title(r"(a) $N_T^{\max}$ across $(\Phi_{\mathrm{ext}},\Phi_{\mathrm{int}})$ ($10\,\mathrm{MW}$ SFQ, $[[4,1,2]]$, $\eta_{\mathrm{cat}}=1$)")
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.90)

    # Panel (b): 1D Cross-sections vs Phi_int
    ax = axes[1]
    site_refs = [
        ("Surface + Pb/Cu", 1.702e-2, "#c0392b", "--"),
        ("Shallow NEXUS", 1.5e-4, "#e67e22", "-."),
        ("Deep LNGS", 2.58e-8, "#1f618d", "-"),
    ]
    for label, pe, col, ls in site_refs:
        idx_ext = int(np.argmin(np.abs(phi_ext - pe)))
        vals = np.array(pg["xu412_eng_sfq_10mw"])[:, idx_ext]
        ax.plot(phi_int, vals, color=col, linestyle=ls, label=f"{label} (10 MW SFQ SS)")
    idx_lngs = int(np.argmin(np.abs(phi_ext - 2.58e-8)))
    ax.plot(phi_int, np.array(pg["xu412_eng_cryo_nbti_1mw"])[:, idx_lngs], color="#8e44ad", linestyle=":", lw=1.7, label="Deep LNGS (1 MW Cryo NbTi)")
    ax.plot(phi_int, np.array(pg["xu412_carnot_sfq_1mw"])[:, idx_lngs], color="#1e8449", linestyle=(0, (3, 1, 1, 1)), lw=1.6, label="Deep LNGS (1 MW 20% Carnot)")
    ax.axvline(1.20e-2, color="#b9770e", linestyle=":", lw=1.0)
    ax.axvline(5.43e-3, color="#555555", linestyle=":", lw=1.0)
    ax.text(5.43e-3 * 0.70, 2.5e9, "Std PCB", ha="left", fontsize=7.0, color="#333333")
    ax.axvline(1.20e-5, color="#1e8449", linestyle=":", lw=1.0)
    ax.text(1.20e-5 * 0.70, 4.0e10, "No-PCB\n(Comp. F)", ha="left", fontsize=7.0, color="#1e8449")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"Internal rad. + mechanical stress flux $\Phi_{\mathrm{int}}$ [$\mathrm{cm}^{-2}\mathrm{s}^{-1}$] (cleaner $\rightarrow$)")
    ax.set_ylabel(r"Reliable $T$-gate budget $N_T^{\max}$ [$T$-gates]")
    ax.set_title(r"(b) $N_T^{\max}$ vs. internal background $\Phi_{\mathrm{int}}$ ($\eta_{\mathrm{cat}}=1$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig1_radiopurity_lockout_phase")


def plot_fig2(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

    # Panel (a): Sensitivity to chip-erasure fraction eta_cat
    ax = axes[0]
    sub = [r for r in data["catastrophic_bifurcation"] if r["site"] == "surface_pb_cu"]
    etas_plot = [max(r["eta_cat"], 1e-6) for r in sub]
    for key, label, col, ls, mk in [
        ("mono_bayes", "Monolithic + Bayes-Conv.", "#1e8449", "-", "D"),
        ("mono_blind", "Monolithic + Burst-Blind", "#2980b9", "--", "o"),
        ("mono_hard_erasure", "Monolithic + Hard-Erasure", "#c0392b", "-.", "s"),
        ("xu_4_1_2", r"Xu et al. $[[4,1,2]]$ ($m_{\mathrm{mod}}=6$)", "#7d3c98", "-", "^"),
        ("even_12_10_2", r"Even-$n$ $[[12,10,2]]$ ($m_{\mathrm{mod}}=1.4$)", "#d35400", ":", "v"),
    ]:
        ax.plot(etas_plot, [max(r[key], 1.0) for r in sub], color=col, linestyle=ls, marker=mk, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Chip-erasure fraction $\eta_{\mathrm{cat}}$ ($10^{-6}$ denotes $\eta_{\mathrm{cat}}=0$)")
    ax.set_ylabel(r"Reliable $T$-gate budget $N_T^{\max}$ [$T$-gates]")
    ax.set_title(r"(a) Dependence on $\eta_{\mathrm{cat}}$ (Surface+Pb, $10\,\mathrm{MW}$ Cryo-CMOS)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Outer recovery duration tau_rec sensitivity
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
    ax.axvline(270.0, color="#666666", linestyle=":", lw=1.0)
    ax.text(285.0, 1.4e11, r"$d=10$", fontsize=7.1, color="#444444")
    ax.axvline(1454.0, color="#444444", linestyle="--", lw=0.9)
    ax.text(1530.0, 2.5e10, r"Seq. $d=31$", fontsize=7.0, color="#333333")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Outer recovery duration $\tau_{\mathrm{rec}}$ [$\mu\mathrm{s}$]")
    ax.set_ylabel(r"Reliable $T$-gate budget $N_T^{\max}$ [$T$-gates]")
    ax.set_title(r"(b) Sensitivity to $\tau_{\mathrm{rec}}$ ($10\,\mathrm{MW}$ SFQ, $\eta_{\mathrm{cat}}=1$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig2_micro_macro_bifurcation")


def plot_fig3(data: dict, out_dir: Path) -> None:
    ct = data["cryostat_dual_envelope"]
    Ts = [r["T_env_K"] for r in ct]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.25))

    # Panel (a): Per-qubit cryogenic power P_1q(T_env)
    ax = axes[0]
    for tier, label, col, ls_eng in [
        ("A_coax085", r"$0.085''$ SS coax + HEMT", "#7f8c8d", "-"),
        ("B_cryocmos_4K", r"$4\,\mathrm{K}$ Cryo-CMOS (SS coax)", "#c0392b", "-"),
        ("B_sfq_4K", r"$4\,\mathrm{K}$ SFQ (SS coax)", "#1f618d", "-"),
        ("B_cryocmos_4K_nbti", r"$4\,\mathrm{K}$ Cryo-CMOS (NbTi)", "#8e44ad", "-."),
        ("B_sfq_4K_nbti", r"$4\,\mathrm{K}$ SFQ (NbTi)", "#1e8449", "-."),
    ]:
        y_eng = [r["engineering"][tier] for r in ct]
        ax.plot(Ts, y_eng, color=col, linestyle=ls_eng, marker="o", markersize=4.2, label=f"{label} [Eng.]")
    for tier, label, col in [
        ("B_cryocmos_4K", r"$4\,\mathrm{K}$ Cryo-CMOS [20% Carnot]", "#c0392b"),
        ("B_sfq_4K", r"$4\,\mathrm{K}$ SFQ [20% Carnot]", "#1f618d"),
    ]:
        y_car = [r["carnot_20pct"][tier] for r in ct]
        ax.plot(Ts, y_car, color=col, linestyle="--", marker="s", markersize=3.8, alpha=0.72, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Warm heat-rejection temperature $T_{\mathrm{env}}$ [K]")
    ax.set_ylabel(r"Refrigeration power per qubit $P_{1q}$ [W/q]")
    ax.set_title(r"(a) Per-qubit power $P_{1q}$: SS coax vs. NbTi")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): 5-Parameter Tornado Sensitivity Diagram (LNGS Std PCB vs LNGS No-PCB)
    ax = axes[1]
    sens = data["parameter_sensitivity"]
    y_pos = np.arange(len(sens))[::-1]
    short_labels = [
        r"$\eta_{\mathrm{cat}}\in[0.1,1.0]$",
        r"$f_{\mathrm{hw}}\times[0.1,10]$",
        r"$a_{\mathrm{pitch}}\in[0.5,2]\,\mathrm{mm}$",
        r"$\tau_{\mathrm{rec}}\times[0.25,2.0]$",
        r"$\varepsilon_{\mathrm{tot}}\in[10^{-3},10^{-1}]$",
    ]
    base_pcb = sens[0]["baseline"]["lngs_pcb"]
    base_clean = sens[0]["baseline"]["lngs_nopcb"]
    ax.axvline(base_pcb, color="#e67e22", linestyle="--", lw=1.1, alpha=0.85)
    ax.axvline(base_clean, color="#1f618d", linestyle="--", lw=1.1, alpha=0.85)

    h = 0.30
    for idx, row in enumerate(sens):
        yp = y_pos[idx]
        lo_p = min(row["adverse"]["lngs_pcb"], row["favorable"]["lngs_pcb"])
        hi_p = max(row["adverse"]["lngs_pcb"], row["favorable"]["lngs_pcb"])
        ax.barh(yp - h / 2, hi_p - lo_p, left=lo_p, height=h, color="#e67e22", alpha=0.82,
                edgecolor="#a04000", lw=0.7, label="LNGS (Std PCB)" if idx == 0 else None)
        ax.plot([lo_p, hi_p], [yp - h / 2, yp - h / 2], "o", color="#a04000", markersize=3.5)

        lo_c = min(row["adverse"]["lngs_nopcb"], row["favorable"]["lngs_nopcb"])
        hi_c = max(row["adverse"]["lngs_nopcb"], row["favorable"]["lngs_nopcb"])
        ax.barh(yp + h / 2, max(hi_c - lo_c, base_clean * 0.06), left=lo_c, height=h, color="#1f618d", alpha=0.82,
                edgecolor="#154360", lw=0.7, label="LNGS (No-PCB Comp. F)" if idx == 0 else None)
        ax.plot([lo_c, hi_c], [yp + h / 2, yp + h / 2], "s", color="#154360", markersize=3.5)

    ax.set_xscale("log")
    ax.set_xlim(3e6, 4e12)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_labels, fontsize=8.0)
    ax.set_xlabel(r"Reliable $T$-gate budget $N_T^{\max}$ [$T$-gates] ($10\,\mathrm{MW}$ SFQ, $[[4,1,2]]$)")
    ax.set_title(r"(b) Sensitivity to model parameters (dashed: baseline)")
    ax.grid(True, axis="x", which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=1.8)
    _save(fig, out_dir, "fig3_dual_envelope_cryostat")


def plot_fig4(data: dict, out_dir: Path) -> None:
    ps = data["power_scaling"]
    P_grid = np.array(ps["P_env_grid_W"])
    curves = ps["curves"]

    fig, ax = plt.subplots(figsize=(7.9, 4.4))
    specs = [
        ("lngs_nopcb__carnot_20pct__B_sfq_4K__xu_4_1_2", r"LNGS (No-PCB) | 20% Carnot SFQ | Xu $[[4,1,2]]$", "#1e8449", "--", "^"),
        ("lngs_nopcb__engineering__B_sfq_4K_nbti__xu_4_1_2", r"LNGS (No-PCB) | Eng. SFQ (NbTi) | Xu $[[4,1,2]]$", "#16a085", "-.", "P"),
        ("lngs_nopcb__engineering__B_cryocmos_4K_nbti__xu_4_1_2", r"LNGS (No-PCB) | Eng. Cryo (NbTi) | Xu $[[4,1,2]]$", "#8e44ad", ":", "*"),
        ("lngs_nopcb__engineering__B_sfq_4K__xu_4_1_2", r"LNGS (No-PCB) | Eng. SFQ (SS coax) | Xu $[[4,1,2]]$", "#1f618d", "-", "D"),
        ("lngs_nopcb__engineering__B_cryocmos_4K__even_12_10_2", r"LNGS (No-PCB) | Eng. Cryo (SS) | Even $[[12,10,2]]$", "#d35400", "-.", "s"),
        ("lngs_nopcb__engineering__B_cryocmos_4K__xu_4_1_2", r"LNGS (No-PCB) | Eng. Cryo (SS) | Xu $[[4,1,2]]$", "#2980b9", "-", "o"),
        ("lngs_stdpcb__engineering__B_sfq_4K__xu_4_1_2", r"LNGS (Std PCB) | Eng. SFQ (SS) | Xu $[[4,1,2]]$", "#e67e22", "-", "v"),
        ("surface_pb_stdpcb__engineering__B_sfq_4K__xu_4_1_2", r"Surface+Pb (Std PCB) | Eng. SFQ (SS) | Xu $[[4,1,2]]$", "#c0392b", "--", "<"),
    ]
    for key, label, col, ls, mk in specs:
        ys = np.array(curves[key])
        mask = ys >= 1.0
        ax.plot(P_grid[mask], ys[mask], color=col, linestyle=ls, marker=mk, markersize=4.2, label=label)
    ax.axvline(1.0e6, color="#666666", linestyle=":", lw=1.0)
    ax.text(1.12e6, 1.4e14, r"$1\,\mathrm{MW}$", fontsize=7.6, color="#333333")
    ax.axvline(1.0e7, color="#666666", linestyle=":", lw=1.0)
    ax.text(1.12e7, 1.4e14, r"$10\,\mathrm{MW}$", fontsize=7.6, color="#333333")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1.5, 4.5e14)
    ax.set_xlabel(r"Facility refrigeration power budget $P_{\mathrm{env}}$ [W]")
    ax.set_ylabel(r"Reliable $T$-gate budget $N_T^{\max}$ [$T$-gates]")
    ax.set_title(r"$N_T^{\max}$ vs. facility power $P_{\mathrm{env}}$ ($\eta_{\mathrm{cat}}=1$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.92)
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
    print(f"Generated all 4 Paper B v2.2.0 vector figures in {out_dir}")


if __name__ == "__main__":
    main()
