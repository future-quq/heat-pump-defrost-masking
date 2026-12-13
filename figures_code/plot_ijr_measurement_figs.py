"""Generate Figures 2 through 6 for the IJR manuscript directly from frozen
frozen audit CSV outputs (100% offline) (zero hardcoded data arrays).

Total subfigures across Figs 1-6: 2 + 2 + 2 + 3 + 3 + 3 = 15 (<= 25 IJR limit).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
MB_ROOT = REPO_ROOT / "measurement_boundaries"

OUT = Path(__file__).parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

P0 = MB_ROOT / "results"
P05 = MB_ROOT / "results_p05"
P1 = MB_ROOT / "results_p1_e07"

# Publication serif styling & Okabe-Ito / Tol muted colorblind-safe palette
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#222222",
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_BLUE  = "#0055A4"
C_RED   = "#C00000"
C_ORG   = "#D97706"
C_GRN   = "#1B6E3A"
C_PURP  = "#6D28D9"
C_CYAN  = "#0284C7"
C_GREY  = "#6B7280"
C_DARK  = "#1F2937"


def clean_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, color="#D1D5DB", alpha=0.85)
    ax.set_axisbelow(True)


# =============================================================================
# FIGURE 2: Raw multi-channel waveforms (a) Site 02 representative defrost;
#           (b) Site 12 ensemble pre-label thermal transition (n=212)
# =============================================================================
def make_fig2() -> None:
    case2 = pd.read_csv(P0 / "fig2a_site02_case_waveform.csv")
    t2_s = case2["offset_s"].to_numpy()
    dur_s = int(case2["duration_s"].iloc[0])
    ev_id = str(case2["event_id"].iloc[0])

    fig = plt.figure(figsize=(7.2, 3.35), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[3.5, 1])
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[:, 1])
    power = fig.add_subplot(grid[1, 0], sharex=ax1)
    power.axvspan(0, dur_s, color="#FEF3C7", alpha=0.55)
    power.step(t2_s, case2["aux_kW"].to_numpy(), where="post", color=C_PURP, lw=1.35)
    power.set_ylabel("Aux. (kW)")
    power.set_yticks([0, 5, 10])
    clean_ax(power)
    ax1.tick_params(labelbottom=False)

    # Panel (a): Site 02 representative multi-channel temperatures
    ax1.axvspan(0, dur_s, color="#FEF3C7", alpha=0.55, label="DOE mode 6")
    ax1.plot(t2_s, case2["DB_supply_3"].to_numpy(), color=C_RED, lw=1.4, label="$T_{\\mathrm{sup},3}$")
    ax1.plot(t2_s, case2["DB_supply_AVG"].to_numpy(), color=C_DARK, lw=1.5, ls="--", label="$T_{\\mathrm{sup,AVG}}$")
    ax1.plot(t2_s, case2["DB_supply_1"].to_numpy(), color=C_ORG, lw=1.2, label="$T_{\\mathrm{sup},1}$")
    ax1.plot(t2_s, case2["DB_supply_2"].to_numpy(), color="#EA580C", lw=1.0, ls=":", label="$T_{\\mathrm{sup},2}$")
    ax1.plot(t2_s, case2["DB_supply_RH"].to_numpy(), color=C_GRN, lw=1.2, ls="-.", label="$T_{\\mathrm{sup,RH}}$")
    ax1.plot(t2_s, case2["DB_return"].to_numpy(), color=C_GREY, lw=1.1, label="$T_{\\mathrm{ret}}$")
    ax1.plot(t2_s, case2["T_ref_indoor_mid"].to_numpy(), color=C_BLUE, lw=1.6, label="$T_{\\mathrm{ref,in,mid}}$")
    ax1.axvline(0, color="#111111", lw=0.8, ls="--")
    ax1.set_title(f"(a) Site 02 defrost ({ev_id})", loc="left", fontweight="bold")
    power.set_xlabel("Time relative to DOE label $t_L$ (s)")
    ax1.set_ylabel("Temperature ($^\\circ$C)")
    ax1.set_xlim(-120, 420)
    clean_ax(ax1)
    power.legend(*ax1.get_legend_handles_labels(),loc="upper center", bbox_to_anchor=(0.5, -0.82), frameon=False, ncol=3, fontsize=6.6, handlelength=1.6, columnspacing=0.9)

    # Panel (b): Site 12 ensemble median waveform (n=212) from e05b_site12_forensic_waveforms.csv
    s12 = pd.read_csv(P05 / "e05b_site12_forensic_waveforms.csv")
    g12 = s12[(s12["group"] == "Site_12") & (s12["offset_s"].between(-300, 150))]
    ax2.axvspan(-180, 0, color="#FEE2E2", alpha=0.55, label="Pre-label drop (~180 s)")
    l1, = ax2.plot(g12["offset_s"], g12["med_T_out_C"], color=C_BLUE, lw=1.7, marker="o", ms=3.2, label="Outdoor ref. $T_{\\mathrm{ref,out}}$ ($^\\circ$C)")
    ax2.axvline(0, color="#111111", lw=0.8, ls="--")
    ax2.set_title("(b) Site 12 ensemble median ($n = 212$)", loc="left", fontweight="bold")
    ax2.set_xlabel("Time relative to DOE label $t_L$ (s)")
    ax2.set_ylabel("Outdoor refrigerant temp. ($^\\circ$C)", color=C_BLUE)
    ax2.tick_params(axis="y", labelcolor=C_BLUE)
    ax2.set_xlim(-300, 150)
    ax2.set_ylim(10, 70)
    clean_ax(ax2)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    l2, = ax2r.plot(g12["offset_s"], g12["pct_aux_gt1"], color=C_RED, lw=1.5, ls="--", marker="s", ms=2.8, label="$a_i > 1$ kW (%)")
    l3, = ax2r.plot(g12["offset_s"], g12["pct_mode5"], color=C_ORG, lw=1.3, ls=":", label="DOE Mode 5 (%)")
    ax2r.set_ylabel("Event fraction (%)", color=C_RED)
    ax2r.tick_params(axis="y", labelcolor=C_RED)
    ax2r.set_ylim(0, 105)

    lines = [l1, l2, l3]
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False, ncol=2, fontsize=6.7, columnspacing=0.9)

    fig.savefig(OUT / "Fig2_waveforms.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "Fig2_waveforms.png", dpi=450, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved Fig2_waveforms.{pdf,png}")


# =============================================================================
# FIGURE 3: Independent indoor-coil refrigerant evidence (Sites 01 & 02)
# =============================================================================
def make_fig3() -> None:
    s_per = pd.read_csv(P05 / "e02b_persistence_summary.csv")
    e02 = pd.read_csv(P0 / "e02_indoor_ref_events.csv")
    e03 = pd.read_csv(P0 / "e03_e04_event_robustness.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), constrained_layout=True)

    # Panel (a): Persistence ladder (>=1, >=2 consec, >=3 consec) for Site 01 & Site 02 strata
    def row_of(gt, site, strat, season="ALL"):
        m = (s_per.group_type == gt) & (s_per.site == site) & (s_per.stratum == strat) & (s_per.season.astype(str) == str(season))
        return s_per[m].iloc[0]

    cats = [
        ("Site 01\nMasked\n(n=216)", row_of("by_stratum", 1, "masked_v1")),
        ("Site 02 S1\nMasked\n(n=247)", row_of("by_season", 2, "masked_v1", "1")),
        ("Site 02 S2\nMasked\n(n=304)", row_of("by_season", 2, "masked_v1", "2")),
        ("Site 02\nNeg. del.\n(n=931)", row_of("by_stratum", 2, "unmasked_neg_delivery")),
        ("Site 02\nPos. res.\n(n=8)", row_of("by_stratum", 2, "unmasked_pos_residual")),
    ]
    x = np.arange(len(cats))
    w = 0.25
    v1 = [r["mid_2K_ge1_pct"] for _, r in cats]
    v2 = [r["mid_2K_consec2_pct"] for _, r in cats]
    v3 = [r["mid_2K_consec3_pct"] for _, r in cats]

    b1 = ax1.bar(x - w, v1, w, color=C_BLUE, label="$\\geq 1$ sample (30 s)")
    b2 = ax1.bar(x,     v2, w, color=C_CYAN, label="$\\geq 2$ consec. (60 s)")
    b3 = ax1.bar(x + w, v3, w, color="#93C5FD", edgecolor=C_BLUE, lw=0.6, label="$\\geq 3$ consec. (90 s)")

    for bi, bars in enumerate((b1, b2, b3)):
        for ri, rect in enumerate(bars):
            h = rect.get_height()
            if h >= 5:
                ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=6.1)
            elif bi == 1 and ri == 4:
                ax1.text(rect.get_x() + rect.get_width() / 2, 2.0, "0%", ha="center", va="bottom", fontsize=6.4, color=C_GREY)

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in cats], fontsize=7.0)
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Events meeting 4-condition signature (%)")
    ax1.set_title("(a) Persistence of the four conditions", loc="left", fontweight="bold")
    clean_ax(ax1)
    ax1.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.2, columnspacing=0.6, handlelength=1.2)

    # Panel (b): Boxplots of min (T_ref_indoor_mid - T_ret) across key diagnostic subsets
    e02s = e02[e02["window"] == "strict_half_open"].merge(
        e03[["event_id", "loo_robust_masked", "v1_unmasked_flips_in", "v1_masked_flips_out"]],
        on="event_id", how="inner",
    )
    groups = [
        ("S01\nLag-90\ndisagree\n(n=214)", e02s[(e02s.site == 1) & (e02s.lag90_disagree)]["min_d_mid_K"].dropna().to_numpy()),
        ("S02\nRobust\nmasked\n(n=175)", e02s[(e02s.site == 2) & (e02s.loo_robust_masked)]["min_d_mid_K"].dropna().to_numpy()),
        ("S02\nMasked\nflips out\n(n=376)", e02s[(e02s.site == 2) & (e02s.v1_masked_flips_out)]["min_d_mid_K"].dropna().to_numpy()),
        ("S02\nUnmasked\nflips in\n(n=814)", e02s[(e02s.site == 2) & (e02s.v1_unmasked_flips_in)]["min_d_mid_K"].dropna().to_numpy()),
        ("S02\nPos. res.\ncontrol\n(n=8)", e02s[(e02s.site == 2) & (e02s.stratum == "unmasked_pos_residual")]["min_d_mid_K"].dropna().to_numpy()),
    ]
    bp = ax2.boxplot(
        [g[1] for g in groups], positions=np.arange(len(groups)), widths=0.52,
        patch_artist=True, showfliers=False,
        medianprops=dict(color=C_RED, lw=1.4),
        boxprops=dict(facecolor="#DBEAFE", edgecolor=C_BLUE, lw=0.85),
        whiskerprops=dict(color=C_DARK, lw=0.8), capprops=dict(color=C_DARK, lw=0.8),
    )
    ax2.axhline(0.0, color="#111111", lw=0.8, ls="--")
    ax2.axhline(-2.0, color=C_RED, lw=0.75, ls=":")
    ax2.text(4.42, -2.4, "$-2$ K", fontsize=6.5, color=C_RED, ha="right", va="top")
    ax2.set_xticks(np.arange(len(groups)))
    ax2.set_xticklabels([g[0] for g in groups], fontsize=6.7)
    ax2.set_ylabel("Min. $T_{\\mathrm{ref,in,mid}} - T_{\\mathrm{ret}}$ in $\\mathcal{D}$ (K)")
    ax2.set_title("(b) Local cooling potential by group", loc="left", fontweight="bold")
    clean_ax(ax2)

    fig.savefig(OUT / "Fig3_refrigerant_evidence.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "Fig3_refrigerant_evidence.png", dpi=450, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved Fig3_refrigerant_evidence.{pdf,png}")


# =============================================================================
# FIGURE 4: First Core Contribution — 3-probe stratification & 20-cell grid
# =============================================================================
def make_fig4() -> None:
    amp = pd.read_csv(P05 / "qc_probe_amplification_ratios.csv")
    dec = pd.read_csv(P05 / "e04b_full_grid_decomposition.csv")
    tau_df = pd.read_csv(P05 / "e04b_probe_sensitivity_vs_tau.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.4, 2.85), constrained_layout=True,
                                        gridspec_kw={"width_ratios": [1.05, 1.35, 0.95]})

    # Panel (a): Mode 3 (no aux) vs Mode 6 (active aux) median 3-probe spread
    sites = amp["site"].to_numpy()
    x = np.arange(len(sites))
    w = 0.36
    ax1.bar(x - w / 2, amp["mode3_no_aux"], w, color=C_CYAN, label="Mode 3 (no aux)")
    ax1.bar(x + w / 2, amp["mode6_active_aux"], w, color=C_RED, label="Mode 6 (aux > 1 kW)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(s):02d}" for s in sites], fontsize=7.0)
    ax1.set_xlabel("Site ID")
    ax1.set_ylabel("Median 3-probe spread (K)")
    ax1.set_title("(a) Supply probe spread", loc="left", fontweight="bold")
    ax1.set_ylim(0, 17.5)
    clean_ax(ax1)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.5)

    # Panel (b): Full-grid 20-cell decomposition (exact S_P, S_tau)
    order_labels = [str(s) for s in [1, 2, 4, 5, 6, 7, 8, 10, 11, 12]] + ["ALL_EVENT_WEIGHTED", "EQUAL_SITE_WEIGHTED", "LEAVE_SITE02_OUT"]
    disp_labels  = [f"{s:02d}" for s in [1, 2, 4, 5, 6, 7, 8, 10, 11, 12]] + ["All", "Eq.", "-S02"]
    sub_d = dec.set_index("site").loc[order_labels]
    xb = np.arange(len(order_labels))
    cols_stack = [
        ("always_masked_pct",   C_BLUE,   "Always masked"),
        ("always_unmasked_pct", "#CBD5E1","Always unmasked"),
        ("probe_only_pct",      C_ORG,    "Probe-only"),
        ("lag_only_pct",        C_GRN,    "Lag-only"),
        ("dual_factor_pct",     C_RED,    "Dual-factor"),
    ]
    bottom = np.zeros(len(order_labels))
    for col, color, lbl in cols_stack:
        vals = sub_d[col].to_numpy()
        ax2.bar(xb, vals, width=0.72, bottom=bottom, color=color, edgecolor="white", lw=0.35, label=lbl)
        bottom += vals
    ax2.axvline(9.5, color="#111111", lw=0.75, ls="--")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(disp_labels, fontsize=6.6, rotation=35, ha="right")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Share of defrost events (%)")
    ax2.set_title("(b) Full 20-cell (probe $\\times$ lag) breakdown", loc="left", fontweight="bold")
    clean_ax(ax2)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=6.5, handlelength=1.1, columnspacing=0.8)

    # Panel (c): Probe-sensitive % vs tau (all, equal-site, leave-Site-02-out)
    t_vals = tau_df["tau_s"].to_numpy()
    ax3.plot(t_vals, tau_df["probe_sens_all_pct"], color=C_RED, lw=1.6, marker="o", ms=4.0, label="All events")
    ax3.plot(t_vals, tau_df["probe_sens_equal_site_pct"], color=C_BLUE, lw=1.4, ls="--", marker="s", ms=3.5, label="Equal-site")
    ax3.plot(t_vals, tau_df["probe_sens_leave_site02_pct"], color=C_GRN, lw=1.4, ls="-.", marker="^", ms=3.8, label="Excl. Site 02")
    ax3.set_xticks(t_vals)
    ax3.set_xlabel("Assumed thermal lag $\\tau$ (s)")
    ax3.set_ylabel("Probe-sensitive events (%)")
    ax3.set_ylim(5, 31)
    ax3.set_title("(c) Sensitivity to $\\tau$", loc="left", fontweight="bold")
    clean_ax(ax3)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    fig.savefig(OUT / "Fig4_spatial_lag_identifiability.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / "Fig4_spatial_lag_identifiability.png", dpi=450, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved Fig4_spatial_lag_identifiability.{pdf,png}")


# =============================================================================
# FIGURE 5: Timing boundaries, negative controls, cross-logger shifts & placebo
# =============================================================================
def make_fig5() -> None:
    fg = pd.read_csv(P05 / "e05b_factorial_36_grid.csv")
    e05d = pd.read_csv(P05 / "e05d_falsification_monthly.csv")
    pl = pd.read_csv(P05 / "e05c_placebo_bootstrap.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.4, 2.85), constrained_layout=True,
                                        gridspec_kw={"width_ratios": [0.95, 1.35, 1.0]})

    # Panel (a): 36-config factorial trade-off (cond heat-mode FA vs total burden vs coverage)
    m_mode = fg[fg["gate"] == "mode"]
    m_elec = fg[fg["gate"] == "elec"]
    ax1.scatter(m_mode["fa_per_100h_heat_burden"], m_mode["coverage_pct"], c=C_BLUE, s=24, alpha=0.85, marker="o", label="Mode-gated (total)")
    ax1.scatter(m_elec["fa_per_100h_heat_burden"], m_elec["coverage_pct"], c=C_RED, s=24, alpha=0.85, marker="s", label="Elec-only (total)")
    ax1.scatter(m_elec["cond_fa_per_100h_in_heat"], m_elec["coverage_pct"], facecolors="none", edgecolors=C_GRN, s=28, lw=0.9, marker="^", label="Elec-only (in-heat)")
    ax1.scatter(m_mode["cond_fa_per_100h_in_heat"], m_mode["coverage_pct"], facecolors="none", edgecolors=C_PURP, s=22, lw=0.85, marker="D", label="Mode-gated (in-heat)")
    ax1.set_xscale("log")
    ax1.set_xticks([2, 5, 10, 20, 50])
    ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_xlim(1.6, 85)
    ax1.set_xlabel("False alarms / 100 heat-h (log)")
    ax1.set_ylabel("Defrost coverage (%)")
    ax1.set_ylim(78, 99.5)
    ax1.set_title("(a) Negative-control trade-off", loc="left", fontweight="bold")
    clean_ax(ax1)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.1, handletextpad=0.3)

    # Panel (b): Site 10 (12 winter months across S1 & S2) cross-logger vs within-logger controls
    s10 = e05d[e05d["site"] == 10].sort_values("ym").reset_index(drop=True)
    xm = np.arange(len(s10))
    ax2.plot(xm, s10["xy_startup_sub_s"], color=C_RED, lw=1.5, marker="o", ms=3.5, label="Cross: $\\Delta P^+$")
    ax2.plot(xm, s10["xy_shutdown_sub_s"], color=C_BLUE, lw=1.5, marker="s", ms=3.3, label="Cross: $\\Delta P^-$")
    ax2.plot(xm, s10["xy_wx_matched_sub_s"], color=C_ORG, lw=1.2, ls="--", marker="^", ms=3.0, label="Cross: $-2..4^\\circ$C")
    ax2.plot(xm, s10["xx_indoor_ctrl_sub_s"], color=C_GRN, lw=1.2, ls=":", label="Within-in")
    ax2.plot(xm, s10["yy_outdoor_ctrl_sub_s"], color=C_GREY, lw=1.2, ls="-.", label="Within-out")
    ax2.axvline(5.5, color="#111111", lw=0.7, ls="--")
    ax2.text(2.5, 130, "S1", fontsize=7.0, ha="center", color=C_GREY, fontweight="bold")
    ax2.text(8.5, 130, "S2", fontsize=7.0, ha="center", color=C_GREY, fontweight="bold")
    ax2.set_xticks(xm[::2])
    ax2.set_xticklabels([y[2:] for y in s10["ym"].iloc[::2]], fontsize=6.6, rotation=30, ha="right")
    ax2.set_ylim(-82, 78)
    ax2.set_ylim(-85, 145)
    ax2.set_ylabel("Estimated lag (s)")
    ax2.set_title("(b) Site 10 signal lags", loc="left", fontweight="bold")
    clean_ax(ax2)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False, fontsize=6.1, ncol=3, columnspacing=0.6, handlelength=1.2)

    # Panel (c): E05c placebo incremental aux>1kW reduction with 95% cluster bootstrap CIs
    sub_pl = pl[pl["cohort"].isin(["mode_m1_first", "elec_m1_first", "elec_m1_strongest"])].copy()
    labels_pl = [
        "Mode\nfirst -30", "Mode\nfirst -60",
        "Elec\nfirst -30", "Elec\nfirst -60",
        "Elec\nstr. -30", "Elec\nstr. -60",
    ]
    yp = np.arange(len(sub_pl))
    diffs = sub_pl["diff_vs_rand_ss_pp"].to_numpy()
    err_lo = diffs - sub_pl["ci95_lo_ss_pp"].to_numpy()
    err_hi = sub_pl["ci95_hi_ss_pp"].to_numpy() - diffs
    colors_p = [C_BLUE if o == 30 else C_RED for o in sub_pl["extra_offset_s"]]
    ax3.axvline(0.0, color="#111111", lw=0.85, ls="--")
    for i in range(len(sub_pl)):
        ax3.errorbar(diffs[i], yp[i], xerr=[[err_lo[i]], [err_hi[i]]], fmt="o",
                     color=colors_p[i], ecolor=colors_p[i], elinewidth=1.2, capsize=2.8, ms=4.2)
    ax3.set_yticks(yp)
    ax3.set_yticklabels(labels_pl, fontsize=6.6)
    ax3.invert_yaxis()
    ax3.set_xlabel("$\\Delta$ Aux > 1 kW vs rand. (pp)")
    ax3.set_title("(c) Proxy vs random placebo", loc="left", fontweight="bold")
    clean_ax(ax3)

    fig.savefig(OUT / "Fig5_timing_and_drift.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / "Fig5_timing_and_drift.png", dpi=450, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved Fig5_timing_and_drift.{pdf,png}")


# =============================================================================
# FIGURE 6: Conditional prediction (A1 cutoffs, A2/A3 placebo, C1/C2)
# =============================================================================
def make_fig6() -> None:
    e07 = pd.read_csv(P1 / "e07_all_metrics.csv")
    con = pd.read_csv(P1 / "e07_bootstrap_contrasts.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.4, 2.85), constrained_layout=True,
                                        gridspec_kw={"width_ratios": [1.15, 1.0, 1.1]})

    # Panel (a): Exp A1 cutoff ladder (Fixed-Derate vs GBDT across Zero-Shot, K=20, CrossWinter)
    a1 = e07[e07["experiment"] == "A1_fixed_ladder"]
    cuts = ["tL_0", "tL_m30", "tL_m60", "tL_m90", "tL_m120", "tL_m180"]
    xs = np.array([0, -30, -60, -90, -120, -180])

    def series(scheme, model):
        s = a1[(a1.scheme == scheme) & (a1.model == model)].set_index("cutoff").loc[cuts, "Y_MAE_ew"].to_numpy()
        return s

    ax1.axvspan(-15, 15, color="#FEE2E2", alpha=0.55)
    ax1.plot(xs, series("LOSO_ZeroShot", "GBDT-Direct"), color=C_RED, lw=1.5, marker="o", ms=3.5, label="ZS GBDT")
    ax1.plot(xs, series("LOSO_ZeroShot", "Fixed-Derate"), color=C_GREY, lw=1.3, ls="--", marker="s", ms=3.0, label="ZS Fixed")
    ax1.plot(xs, series("LOSO_K20", "Fixed-Derate (K20)"), color=C_ORG, lw=1.2, ls=":", marker="^", ms=3.2, label="K20 Fixed")
    ax1.plot(xs, series("LOSO_K20", "GBDT+Offset (K20)"), color=C_BLUE, lw=1.5, marker="D", ms=3.2, label="K20 GBDT+offset")
    ax1.plot(xs, series("CrossWinter", "GBDT-Direct"), color=C_GRN, lw=1.4, marker="v", ms=3.3, label="CW GBDT")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["0*", "-30", "-60", "-90", "-120", "-180"], fontsize=7.0)
    ax1.set_xlabel("Feature cutoff $c - t_L$ (s)")
    ax1.set_ylabel("Delivery $Y_L$ MAE (kJ)")
    ax1.set_ylim(300, 2100)
    ax1.set_title("(a) Last input sample", loc="left", fontweight="bold")
    clean_ax(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, ncol=2, fontsize=6.1, handlelength=1.3, columnspacing=0.7)

    # Panel (b): Exp A2 vs A3 placebo contrasts (GBDT & PG K20, Y & G)
    sub_c = con[
        (con["experiment"].isin(["A2_vs_A3_placebo_first", "A2_vs_A3_placebo_strong"]))
        & (con["scheme"] == "LOSO_K20")
        & (con["model"].isin(["GBDT+Offset (K20)", "PG-Decomp (K20 Branch)"]))
        & (con["target"] == "Y_kJ")
    ].copy()
    lbls = [
        "First -30\nGBDT", "First -30\nPG",
        "First -60\nGBDT", "First -60\nPG",
        "Strong -30\nGBDT", "Strong -30\nPG",
        "Strong -60\nGBDT", "Strong -60\nPG",
    ]
    yp = np.arange(len(sub_c))
    d_ew = sub_c["diff_ew"].to_numpy()
    e_lo = d_ew - sub_c["ci95_lo_ew"].to_numpy()
    e_hi = sub_c["ci95_hi_ew"].to_numpy() - d_ew
    cols_b = [C_BLUE if "GBDT" in m else C_GREY for m in sub_c["model"]]
    ax2.axvline(0.0, color="#111111", lw=0.85, ls="--")
    for i in range(len(sub_c)):
        ax2.errorbar(d_ew[i], yp[i], xerr=[[e_lo[i]], [e_hi[i]]], fmt="o",
                     color=cols_b[i], ecolor=cols_b[i], elinewidth=1.15, capsize=2.4, ms=3.8)
    ax2.set_yticks(yp)
    ax2.set_yticklabels(lbls, fontsize=6.1)
    ax2.invert_yaxis()
    ax2.set_xlabel("$\\Delta Y_L$ MAE: $t_T$ minus rand. (kJ)")
    ax2.set_title("(b) Matched leads", loc="left", fontweight="bold")
    clean_ax(ax2)

    # Panel (c): Exp C1 (input-only) vs C2 (joint indoor shift) across +-90 s
    ec = e07[e07["experiment"].isin(["C_ref_0s", "C1_input_shift_only", "C2_joint_indoor_shift"])]
    shifts = [-90, -60, -30, 0, 30, 60, 90]

    def c_series(exp_name, scheme, model):
        vals = []
        for sh in shifts:
            e_key = "C_ref_0s" if sh == 0 else exp_name
            c_key = f"shift_{sh:+d}s"
            v = ec[(ec.experiment == e_key) & (ec.cutoff == c_key) & (ec.scheme == scheme) & (ec.model == model)]["Y_MAE_ew"].iloc[0]
            vals.append(v)
        return np.array(vals)

    ax3.axvline(0, color="#111111", lw=0.75, ls="--")
    ax3.plot(shifts, c_series("C2_joint_indoor_shift", "LOSO_K20", "GBDT+Offset (K20)"), color=C_BLUE, lw=1.6, marker="o", ms=3.5, label="K20 C2 (joint)")
    ax3.plot(shifts, c_series("C1_input_shift_only",   "LOSO_K20", "GBDT+Offset (K20)"), color=C_CYAN, lw=1.2, ls="--", marker="s", ms=3.0, label="K20 C1 (input)")
    ax3.plot(shifts, c_series("C2_joint_indoor_shift", "CrossWinter", "GBDT-Direct"),    color=C_RED,  lw=1.6, marker="^", ms=3.5, label="CW C2 (joint)")
    ax3.plot(shifts, c_series("C1_input_shift_only",   "CrossWinter", "GBDT-Direct"),    color=C_ORG,  lw=1.2, ls="--", marker="v", ms=3.0, label="CW C1 (input)")
    ax3.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax3.set_xticklabels(["-90", "-60", "-30", "0", "+30", "+60", "+90"], fontsize=6.8)
    ax3.set_xlabel("Artificial indoor-logger shift (s)")
    ax3.set_ylabel("Delivery MAE (kJ)")
    ax3.set_ylim(300, 1080)
    ax3.set_title("(c) Indoor time shift", loc="left", fontweight="bold")
    clean_ax(ax3)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, ncol=2, fontsize=6.1, handlelength=1.3, columnspacing=0.7)

    fig.savefig(OUT / "Fig6_forecasting.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / "Fig6_forecasting.png", dpi=450, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved Fig6_forecasting.{pdf,png}")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
