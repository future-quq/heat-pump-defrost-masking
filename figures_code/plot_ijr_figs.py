"""Generate publication-grade IJR figures strictly from frozen Sprint 1-3 data.

Writes outputs exclusively to figures_code/figures/ so frozen results/figures/
and all Sprint 1-3 SHA-256 manifests remain untouched.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / 'data' / 'processed'
RES = ROOT / 'results'
OUT = Path(__file__).resolve().parent / 'figures'

from src.models.protocol import MODELS, ABL
from src.models.s3_strict import KS, PG, BIAS, GB, NN

# Cohesive academic palette (muted, colorblind-safe, print-ready)
NAVY  = '#1B2E40'
BLUE  = '#1F6BA6'
CORAL = '#C94A29'
TEAL  = '#167D71'
SLATE = '#697A8C'
GOLD  = '#C48B28'
GRID  = '#C8D3DC'
ZEBRA = '#F3F6F9'
BADGE_BG = '#F7F9FB'

mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8.2,
    'axes.titlesize': 8.8,
    'axes.titleweight': 'bold',
    'axes.labelsize': 8.4,
    'axes.linewidth': 0.72,
    'axes.edgecolor': NAVY,
    'text.color': NAVY,
    'axes.labelcolor': NAVY,
    'xtick.color': NAVY,
    'ytick.color': NAVY,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 3.0,
    'ytick.major.size': 3.0,
    'xtick.major.width': 0.65,
    'ytick.major.width': 0.65,
    'axes.spines.top': True,
    'axes.spines.right': True,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'legend.frameon': True,
    'legend.facecolor': 'white',
    'legend.edgecolor': '#C2CED8',
    'legend.framealpha': 0.96,
    'legend.handlelength': 2.2,
    'legend.columnspacing': 1.4,
    'axes.unicode_minus': True,
})


def style_grid(ax, axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linestyle='--', linewidth=0.5, alpha=0.75)


def badge(ax, x, y, text, ha='right', va='top', ec='#B4C4D2', fc=BADGE_BG, fontsize=7.2, color=NAVY):
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize, color=color,
        bbox=dict(boxstyle='round,pad=0.32', facecolor=fc, edgecolor=ec, linewidth=0.65, alpha=0.95),
        zorder=6,
    )


def save_fig(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', dpi=450, facecolor='white')
    if name == 'Fig1_masking':
        fig.savefig(OUT / f'{name}.svg', facecolor='white')
    fig.savefig(OUT / f'{name}.png', dpi=450 if name == 'Fig1_masking' else 260, facecolor='white')
    plt.close(fig)


def plot_fig1():
    df = pd.read_csv(DATA / 'defrost_events.csv')
    f1 = pd.read_csv(RES / 'fig1_data.csv')
    lag = pd.read_csv(RES/'sprint2_lag.csv').query("site == 'all' and window == 'defrost'").set_index('tau_s')
    tau = int(lag.estimated_tau_s.iloc[0])
    positive = df.loc[df.del_def_kW.ge(0)]
    stats = dict(included=f'{len(df):,}', tau=tau,
                 lag0=f"{100*lag.loc[0,'mask_fraction']:.2f}",
                 lag20=f"{100*lag.loc[tau,'mask_fraction']:.2f}",
                 nonneg_any_neg_pct=f"{100*positive.neg_s.gt(0).mean():.2f}")
    fig, axes = plt.subplots(
        2, 2, figsize=(7.16, 4.72), sharex=True, sharey='row',
        gridspec_kw={'height_ratios': [1.32, 1.0]},
    )
    fig.subplots_adjust(left=0.095, right=0.98, top=0.805, bottom=0.135, wspace=0.09, hspace=0.11)

    lines = [
        ('q_del_kW', 'Delivered heat ($q$)', BLUE, '-', 0),
        ('q_hp_kW', 'Air-side residual ($q - a$)', CORAL, '--', 0),
        ('p_system_kW', 'System electric input', NAVY, '-', 1),
        ('p_aux_kW', 'Estimated resistance ($a$)', TEAL, '--', 1),
    ]

    for j, group in enumerate(['low', 'high']):
        sub = df[df.compensation.eq(group)]
        med_dur_min = sub.duration_s.median() / 60.0
        sites = ', '.join(f'{s:02d}' for s in sorted(sub.site.unique()))
        noun = 'Site' if sub.site.nunique() == 1 else 'Sites'
        title = '(a) Low-compensation group' if j == 0 else '(b) High-compensation group'
        axes[0, j].set_title(title, loc='left', pad=15)
        sub_txt = (f'Site 06  ({len(sub):,} events; median span {med_dur_min:.1f} min)'
                   if j == 0 else
                   f'9 sites, excl. Site 06  ({len(sub):,} events; median span {med_dur_min:.1f} min)')
        axes[0, j].text(0.0, 1.028, sub_txt,
                        transform=axes[0, j].transAxes, fontsize=7.4, color=SLATE)

        # Shaded typical defrost window
        for i in range(2):
            axes[i, j].axvspan(0, med_dur_min, color='#EDF1F5', alpha=0.85, zorder=-4)
            axes[i, j].axvline(0, ls=':', color=NAVY, lw=0.95, zorder=2)
            axes[i, j].axhline(0, color=NAVY, lw=0.7, zorder=1)
            style_grid(axes[i, j], 'y')
            axes[i, j].set_xlim(-10, 15)
            axes[i, j].set_xticks(np.arange(-10, 16, 5))
            axes[i, j].yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))

        # Plot traces from frozen fig1_data.csv
        meds = {}
        for ch, label, col, ls, i in lines:
            ax = axes[i, j]
            tr = f1[(f1.group == group) & (f1.channel == ch)].sort_values('t_min')
            x, lo, med, hi = tr['t_min'].to_numpy(), tr['p25'].to_numpy(), tr['median'].to_numpy(), tr['p75'].to_numpy()
            meds[ch] = (x, med)
            ax.fill_between(x, lo, hi, color=col, alpha=0.14, linewidth=0, zorder=2)
            ax.plot(x, med, color=col, lw=1.65 if ls == '-' else 1.45, ls=ls, zorder=4)

        # Compare independently computed pointwise medians. Their separation
        # is neither median heater power nor the median of event means.
        if j == 1:
            x, md = meds['q_del_kW']
            _, mh = meds['q_hp_kW']
            k = np.flatnonzero(x == 2.5).item()
            axes[0, j].annotate(
                '', xy=(x[k], md[k]), xytext=(x[k], mh[k]),
                arrowprops=dict(arrowstyle='<->', color=CORAL, lw=1.0,
                                shrinkA=1.1, shrinkB=1.1),
                zorder=6,
            )
            axes[0, j].text(5.7, -5.0, 'Separation of\nmedian curves',
                            fontsize=7.3, color=CORAL, va='center', ha='left',
                            bbox=dict(facecolor='white',edgecolor='none',pad=1.2))
            # The statistic is computed across defrost-span means, never
            # inferred from the distance between the two median traces.
            event_median = sub['aux_def_kW'].median()
            badge(axes[1,j], .97, .93,
                  f'Median of event means\nResistance input  {event_median:.2f} kW',
                  ec='#A4CFC7',fc='#F6FCFB',color=TEAL,fontsize=7.2)
        else:
            high = int(sub['aux_def_kW'].gt(1).sum())
            badge(axes[0,j], .97, .95,
                  f'Mixed control\n{high} high / {len(sub)-high} low',
                  ha='right', va='top', ec='#C2CED8', fontsize=7.2)

        axes[1, j].set_xlabel('Time from defrost onset (min)')

    axes[0, 0].set_ylabel('Heat rate (kW)')
    axes[1, 0].set_ylabel('Electric power (kW)')
    axes[0, 0].set_ylim(-9.4, 11.4)
    axes[1, 0].set_ylim(-0.7, 18.2)

    handles = [Line2D([], [], color=c, ls=ls, lw=1.65, label=lab) for _, lab, c, ls, _ in lines]
    handles.append(Patch(facecolor='#EDF1F5', edgecolor='#C2CED8', lw=0.6, label='Median defrost span'))
    fig.legend(handles=handles, ncol=3, loc='upper center', bbox_to_anchor=(0.535, 0.992), fontsize=7.6)
    # Both panels contribute. Keep cohort statistics outside the group axes.
    fig.text(.535, .019,
             f"All {stats['included']} events   |   Masking at zero lag  {stats['lag0']}%     "
             f"At {stats['tau']} s  {stats['lag20']}%     |     "
             f"Any negative interval among events with $E\\geq 0$  {stats['nonneg_any_neg_pct']}%",
             ha='center',va='bottom',fontsize=7.25,color=NAVY)
    save_fig(fig, 'Fig1_masking')


def plot_fig2():
    df = pd.read_csv(DATA / 'defrost_events.csv')
    d = df.copy()
    d['aux_pct'] = d.aux_share * 100
    d['gap_MJ'] = d.deficit_kJ / 1000
    d['bin'] = np.digitize(d.outdoor_C, [-5, 0]) * 2 + (d.rh_fraction >= 0.8).astype(int)
    fields = ['duration_s', 'gap_MJ', 'neg_s', 'aux_pct']
    paired = d.groupby('site').season.nunique().eq(2)
    matched = d[d.site.isin(paired[paired].index)]
    bin_labels = [
        '$T < -5$, RH $< 80$', '$T < -5$, RH $\\geq 80$',
        '$-5 \\leq T < 0$, RH $< 80$', '$-5 \\leq T < 0$, RH $\\geq 80$',
        '$T \\geq 0$, RH $< 80$', '$T \\geq 0$, RH $\\geq 80$',
    ]
    rows = [(f'Site {s:02d}', g) for s, g in d.groupby('site')]
    n_sites = len(rows)
    rows.extend([(bin_labels[b], matched[matched.bin == b]) for b in range(6)])

    fig, axes = plt.subplots(1, 4, figsize=(7.16, 6.25), sharey=True)
    fig.subplots_adjust(left=0.29, right=0.982, top=0.875, bottom=0.088, wspace=0.14)
    heads = ['(a) Defrost duration', '(b) 10-min deficit', '(c) Negative delivery', '(d) Aux. share']
    units = ['Duration (s)', 'Energy deficit (MJ)', 'Duration (s)', 'Defrost electricity (%)']

    y_coords = [k + (1.35 if k >= n_sites else 0.0) for k in range(len(rows))]
    sep_y = n_sites + 0.18

    for j, (field, ax) in enumerate(zip(fields, axes)):
        ax.set_title(heads[j], fontsize=8.3, pad=7)
        ax.tick_params(axis='y', left=False, right=False, labelleft=False)
        style_grid(ax, 'x')
        ax.set_xlabel(units[j], fontsize=8.0)
        ax.set_ylim(y_coords[-1] + 0.72, -0.72)
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        ax.axhline(sep_y - 0.52, color='#9FB0C0', lw=0.6, ls='-', zorder=3)
        ax.axhline(sep_y + 0.52, color='#9FB0C0', lw=0.6, ls='-', zorder=3)
        ax.axhspan(sep_y - 0.52, sep_y + 0.52, color='#E8EEF4', lw=0, zorder=-3)

        for k, (label, g) in enumerate(rows):
            y = y_coords[k]
            if k % 2 == 0:
                ax.axhspan(y - 0.46, y + 0.46, color=ZEBRA, lw=0, zorder=-5)
            # Highlight Site 06 subtly
            if label == 'Site 06':
                ax.axhspan(y - 0.46, y + 0.46, color='#FFF6EB', lw=0, zorder=-4)
            for season, off, col, marker in [(1, -0.15, BLUE, 'o'), (2, 0.15, CORAL, 'D')]:
                v = g[g.season == season][field]
                if len(v) == 0:
                    continue
                lo, mid, hi = np.percentile(v, [25, 50, 75])
                ax.plot([lo, hi], [y + off, y + off], lw=1.25, c=col, solid_capstyle='round', zorder=4)
                ax.plot(mid, y + off, marker=marker, ms=3.8, mfc=col if season == 1 else 'white',
                        mec=col, mew=0.95, zorder=5, clip_on=False)
            if j == 0:
                trans = ax.get_yaxis_transform()
                weight = 'bold' if label == 'Site 06' else 'normal'
                ax.text(-0.62, y, label, transform=trans, ha='right', va='center', fontsize=7.4, weight=weight)
                ns = [str((g.season == s).sum()) if (g.season == s).any() else '–' for s in [1, 2]]
                ax.text(-0.06, y, ' / '.join(ns), transform=trans, ha='right', va='center', fontsize=6.9, color=SLATE)

        if j == 2:
            ax.axvline(0, color=NAVY, lw=0.65, ls=':', zorder=2)
        if j == 3:
            ax.set_xlim(-5, 104)
            ax.set_xticks([0, 25, 50, 75, 100])
        else:
            upper = ax.get_xlim()[1]
            ax.set_xlim(-0.05 * upper, upper * 1.06)

    ax0 = axes[0]
    trans0 = ax0.get_yaxis_transform()
    ax0.text(-0.62, -1.06, 'Installation', transform=trans0, ha='right', va='center', fontsize=7.6, weight='bold')
    ax0.text(-0.06, -1.06, 'S1 / S2', transform=trans0, ha='right', va='center', fontsize=7.4, weight='bold')
    ax0.text(-0.62, sep_y, 'Weather ($^\\circ$C, %)', transform=trans0, ha='right', va='center', fontsize=7.3, weight='bold')
    ax0.text(-0.06, sep_y, 'S1 / S2', transform=trans0, ha='right', va='center', fontsize=7.2, weight='bold')

    fig.text(0.635, fig.transFigure.inverted().transform(ax0.transData.transform((0, sep_y)))[1],
             'Outdoor weather strata  ·  five returning electric sites', ha='center', va='center',
             fontsize=7.7, weight='bold', color=NAVY,
             bbox=dict(boxstyle='round,pad=0.22', facecolor='#E8EEF4', edgecolor='none'), zorder=8)

    handles = [
        Line2D([], [], marker='o', color=BLUE, lw=1.25, ms=4.2, label='Season 1 (2021–22)'),
        Line2D([], [], marker='D', color=CORAL, lw=1.25, mfc='white', ms=4.2, label='Season 2 (2022–23)'),
        Patch(facecolor='#FFF6EB', edgecolor='#D6B995', lw=0.5, label='Low-compensation site (Site 06)'),
    ]
    fig.legend(handles=handles, ncol=3, loc='upper center', bbox_to_anchor=(0.55, 0.985), fontsize=7.5)
    save_fig(fig, 'Fig2_impacts')


def plot_fig3():
    pairs = pd.read_csv(RES / 'sprint2_pairs_weather.csv')
    lag = pd.read_csv(RES / 'sprint2_lag.csv')
    lag_all = lag[(lag.site == 'all') & (lag.window == 'defrost')].sort_values('tau_s')
    lag_s1 = lag[(lag.site == '1') & (lag.window == 'defrost')].sort_values('tau_s')
    lag_s8 = lag[(lag.site == '8') & (lag.window == 'defrost')].sort_values('tau_s')

    fig = plt.figure(figsize=(7.16, 5.18))
    top = fig.add_gridspec(1, 3, left=0.095, right=0.98, top=0.875, bottom=0.57, wspace=0.34)
    low = fig.add_gridspec(1, 2, left=0.095, right=0.98, top=0.435, bottom=0.105, wspace=0.28)

    fig.text(0.095, 0.955, 'Site 06 within-site pairing  (154 weather-matched pairs)', weight='bold', fontsize=9.2)
    fig.text(0.98, 0.955, 'Low: $\\leq 1$ kW   |   High: $> 1$ kW resistance', ha='right', fontsize=7.6, color=SLATE)

    specs = [
        ('blower_W', '(a) Blower power', 'Power (W)', (42, 98), '{:.1f}'),
        ('massflow_kg_s', '(b) Air mass flow', 'Mass flow (kg s$^{-1}$)', (0.302, 0.368), '{:.3f}'),
        ('del_def_kW', '(c) Delivered heat rate', 'Heat rate (kW)', (-1.9, 11.6), '{:.2f}'),
    ]
    for j, (key, title, unit, ylim, fmt) in enumerate(specs):
        ax = fig.add_subplot(top[j])
        v = pairs[['off_' + key, 'on_' + key]].to_numpy()
        style_grid(ax, 'y')
        ax.plot([0, 1], v.T, color=SLATE, alpha=0.14, lw=0.48, zorder=1)
        for i, col in enumerate([BLUE, CORAL]):
            q25, q50, q75 = np.percentile(v[:, i], [25, 50, 75])
            ax.bar(i, q75 - q25, bottom=q25, width=0.13, color=col, alpha=0.28, edgecolor=col, lw=0.8, zorder=3)
            ax.scatter(i, q50, s=34, color=col, edgecolor='white', lw=0.7, zorder=5)
            mean_val = float(np.mean(v[:, i]))
            y_off = 0.055 * (ylim[1] - ylim[0])
            va = 'bottom' if i == 1 or j < 2 else 'top'
            y_txt = (q75 + y_off * 0.55) if va == 'bottom' else (q25 - y_off * 0.55)
            if j == 2 and i == 0:
                y_txt = q25 - 0.45
            lbl_s = fmt.format(mean_val).replace('-', '\u2212')
            ax.text(i, y_txt, lbl_s, ha='center', va=va, fontsize=7.0, weight='bold', color=col,
                    bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.85), zorder=6)
        ax.set_ylim(ylim)
        ax.set_xlim(-0.32, 1.32)
        ax.set_xticks([0, 1], ['Low', 'High'])
        ax.set_title(title, loc='left', pad=6)
        ax.set_ylabel(unit)
        if j in (0, 1):
            n_out = int((v[:, 1] > ylim[1]).sum())
            ax.text(0.96, 0.94, f'{n_out} outliers > axis', transform=ax.transAxes,
                    ha='right', va='top', fontsize=6.5, color=SLATE, style='italic')
        else:
            ax.axhline(0, color=NAVY, lw=0.65, ls=':', zorder=2)
            badge(ax, 0.04, 0.95, 'Flow: 0.25 kW (2.7%)\nHeat/mass: 8.78 kW (97.3%)',
                  ha='left', va='top', ec=CORAL, fc='#FDF6F4', fontsize=6.6)

    # Lower panels: lag sensitivity
    x = lag_all.tau_s.to_numpy()
    tau_est = float(lag_all.estimated_tau_s.iloc[0])
    pos = x == tau_est

    # (d) Net HP residual
    ax_d = fig.add_subplot(low[0])
    y_d = lag_all.hp_net_kJ.to_numpy() / 1000.0
    style_grid(ax_d, 'y')
    ax_d.axvline(tau_est, ls='--', color=NAVY, lw=0.9, zorder=2)
    ax_d.fill_between(x, y_d.min() - 0.12, y_d, color=BLUE, alpha=0.09, zorder=1)
    ax_d.plot(x, y_d, 'o-', lw=1.6, color=BLUE, ms=4.6, mfc=BLUE, mec='white', mew=0.6, zorder=4)
    ax_d.scatter(x[pos], y_d[pos], s=66, fc='white', ec=BLUE, lw=1.7, zorder=5)
    for xi, yi in zip(x, y_d):
        if xi in (0, 20, 60, 90):
            dx, dy = (15, -11) if xi == 20 else (0, 7)
            ax_d.annotate(f'{yi:.2f}'.replace('-', '\u2212'), (xi, yi), xytext=(dx, dy),
                          textcoords='offset points', ha='center', fontsize=6.9, color=NAVY,
                          bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.85))
    ax_d.set_ylim(-1.46, -0.68)
    ax_d.set_xlim(-6, 97)
    ax_d.set_xticks(x)
    ax_d.set_xlabel('Assumed thermal lag, $\\tau$ (s)')
    ax_d.set_ylabel('Median net residual (MJ)')
    ax_d.set_title('(d) Defrost residual vs. lag (11,266 events)', loc='left', pad=6)
    badge(ax_d, 0.96, 0.10, 'Fitted pooled lag:\n$\\tau = 20$ s (624 steps)',
          ha='right', va='bottom', ec=BLUE, fc='#F4F8FC', fontsize=6.9)

    # (e) Sign reversal
    ax_e = fig.add_subplot(low[1])
    y_e = lag_all.mask_fraction.to_numpy() * 100.0
    style_grid(ax_e, 'y')
    ax_e.axvline(tau_est, ls='--', color=NAVY, lw=0.9, zorder=2)
    ax_e.fill_between(x, 52, y_e, color=CORAL, alpha=0.09, zorder=1)
    ax_e.plot(x, y_e, 'o-', lw=1.6, color=CORAL, ms=4.6, mfc=CORAL, mec='white', mew=0.6, zorder=4)
    ax_e.scatter(x[pos], y_e[pos], s=66, fc='white', ec=CORAL, lw=1.7, zorder=5)
    for xi, yi in zip(x, y_e):
        if xi in (0, 20, 60, 90):
            dx, dy = (-15, -12) if xi == 20 else (0, 7)
            ax_e.annotate(f'{yi:.1f}%', (xi, yi), xytext=(dx, dy),
                          textcoords='offset points', ha='center', fontsize=6.9, color=NAVY,
                          bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.85))
    ax_e.set_ylim(53, 74)
    ax_e.set_xlim(-6, 97)
    ax_e.set_xticks(x)
    ax_e.set_xlabel('Assumed thermal lag, $\\tau$ (s)')
    ax_e.set_ylabel('Masked defrosts (%)')
    ax_e.set_title('(e) Sign-reversal masking vs. lag', loc='left', pad=6)
    s1_90 = lag_s1.loc[lag_s1.tau_s == 90, 'mask_fraction'].iloc[0] * 100
    s8_90 = lag_s8.loc[lag_s8.tau_s == 90, 'mask_fraction'].iloc[0] * 100
    badge(ax_e, 0.04, 0.10, f'Per-site range at 90 s:\n{s1_90:.2f}% (Site 01) – {s8_90:.2f}% (Site 08)',
          ha='left', va='bottom', ec=CORAL, fc='#FDF6F4', fontsize=6.8)

    save_fig(fig, 'Fig3_mechanisms')


def plot_fig4():
    data = pd.read_csv(RES / 'sprint2_main_metrics.csv').set_index(['scheme', 'model'])
    delta = pd.read_csv(RES / 'sprint2_paired_deltas.csv').set_index(['scheme', 'comparator'])
    schemes = ['LOSO', 'S1_to_S2', 'FewShot']
    sub_hdrs = ['Zero-shot (11,266)', 'Cross-winter (3,883)', 'Few-shot K=20 (11,063)']

    fig = plt.figure(figsize=(7.16, 6.2))
    top = fig.add_gridspec(1, 3, left=0.19, right=0.982, top=0.875, bottom=0.445, wspace=0.14)
    bot = fig.add_gridspec(1, 3, left=0.19, right=0.982, top=0.335, bottom=0.095, wspace=0.14)

    xmax = data[['del10_kJ_MAE_hi', 'deficit_kJ_MAE_hi']].max().max() * 1.07

    for j, scheme in enumerate(schemes):
        ax = fig.add_subplot(top[j])
        ax.set_title(f'({"abc"[j]}) {sub_hdrs[j]}', loc='left', pad=7, fontsize=8.3)
        style_grid(ax, 'x')
        for i, m in enumerate(MODELS):
            if m == PG:
                ax.axhspan(i - 0.47, i + 0.47, fc='#EAF5F3', lw=0, zorder=-3)
            elif i % 2 == 0:
                ax.axhspan(i - 0.47, i + 0.47, fc=ZEBRA, lw=0, zorder=-4)
            for k, metric in enumerate(['del10_kJ_MAE', 'deficit_kJ_MAE']):
                row = data.loc[(scheme, m)]
                y = i + (k - 0.5) * 0.30
                c = BLUE if k == 0 else CORAL
                ax.plot([row[metric + '_lo'], row[metric + '_hi']], [y, y], lw=1.3, color=c, solid_capstyle='round', zorder=3)
                ax.plot(row[metric], y, 'o' if k == 0 else 'D', ms=3.9, mec=c, mfc=c if k == 0 else 'white', mew=0.9, zorder=4)
        ax.set_ylim(6.55, -0.55)
        ax.set_yticks(range(7), MODELS if j == 0 else [])
        if j == 0:
            ax.get_yticklabels()[-1].set_weight('bold')
            ax.get_yticklabels()[-1].set_color(TEAL)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.tick_params(axis='y', length=0, pad=5)
        ax.set_xlabel('MAE (kJ)')

        a = fig.add_subplot(bot[j])
        style_grid(a, 'x')
        metric = 'del10_kJ_MAE'
        vals_lo = [delta.loc[(scheme, name), metric + '_lo'] for name in ABL]
        vals_hi = [delta.loc[(scheme, name), metric + '_hi'] for name in ABL]
        lo_lim = min(min(vals_lo) * 1.15, -35)
        hi_lim = max(max(vals_hi) * 1.18, 35)
        a.axvspan(0, hi_lim, color='#EAF5F3', alpha=0.55, lw=0, zorder=-3)
        a.axvspan(lo_lim, 0, color='#FDF3F0', alpha=0.55, lw=0, zorder=-3)
        a.axvline(0, color=NAVY, ls='--', lw=0.85, zorder=2)

        for i, name in enumerate(ABL):
            row = delta.loc[(scheme, name)]
            val = row[metric]
            col = TEAL if val >= 0 else CORAL
            a.plot([row[metric + '_lo'], row[metric + '_hi']], [i, i], lw=1.35, c=col, solid_capstyle='round', zorder=3)
            a.plot(val, i, 'o', ms=4.4, mfc=col, mec='white', mew=0.6, zorder=4)
            lbl = f'{val:+.0f}'.replace('-', '\u2212')
            a.annotate(lbl, (val, i), xytext=(0, -11 if i < 3 else 7),
                       textcoords='offset points', ha='center', fontsize=6.6, color=NAVY,
                       bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.88), zorder=6)
        a.set_xlim(lo_lim, hi_lim)
        a.set_ylim(3.55, -0.55)
        a.set_title(f'({"def"[j]}) Ablation ($\\Delta$ MAE)', loc='left', pad=6, fontsize=8.3)
        a.set_yticks(range(4), ['No decomposition', 'No coupling / cap', 'Instant only', 'No psychrometrics'] if j == 0 else [])
        a.tick_params(axis='y', length=0, pad=5)
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.set_xlabel('$\\Delta$ Delivered MAE (kJ)')

    handles = [
        Line2D([], [], c=BLUE, marker='o', lw=1.3, ms=4.2, label='Delivered energy (95% CI)'),
        Line2D([], [], c=CORAL, marker='D', mfc='white', lw=1.3, ms=4.2, label='Heating deficit (95% CI)'),
        Patch(facecolor='#EAF5F3', edgecolor=TEAL, lw=0.55, label='PG-Decomp / favors full model'),
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.56, 0.985), ncol=3, fontsize=7.5)
    save_fig(fig, 'Fig4_models')


def plot_fig5():
    series = pd.read_csv(RES/'figure6_series.csv')
    cases = pd.read_csv(RES/'sprint2_cases.csv').set_index(['event_id','source'])
    obs = pd.read_csv(DATA/'defrost_events.csv', parse_dates=['start']).set_index('event_id')
    typical = series.event_id.unique()
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.92), gridspec_kw={'height_ratios': [1.28, 1.0]})
    fig.subplots_adjust(left=0.088, right=0.982, top=0.815, bottom=0.115, hspace=0.40, wspace=0.24)
    t = np.arange(20) * 0.5
    titles = ['(a) High compensation', '(b) Mixed control', '(c) Extreme deficit (99.5th pct)']

    for j, i in enumerate(typical):
        ax = axes[0, j]
        event = obs.loc[i]
        curves = series[series.event_id == i].sort_values('time_s')
        np.testing.assert_array_equal(curves.time_s, t*60)
        actual = curves.delivery_kW.to_numpy()
        estimate = curves.prediction_kW.to_numpy()
        style_grid(ax, 'y')
        ax.axhline(0, lw=0.75, c=NAVY, zorder=2)
        ax.axhline(event.pre_kW, ls=':', lw=0.95, c=SLATE, zorder=2)
        # Coral shading where actual delivered heat goes negative!
        ax.fill_between(t, actual, 0, where=(actual < 0), interpolate=True, color=CORAL, alpha=0.22, zorder=1)
        ax.plot(t, actual, lw=1.75, c=BLUE, zorder=4)
        ax.plot(t, estimate, lw=1.5, ls='--', c=CORAL, zorder=5)
        ax.set_title(titles[j], loc='left', pad=14, fontsize=8.3)
        ax.text(0.0, 1.03, f'Site {event.site:02d}  ·  {event.start:%Y-%m-%d}',
                transform=ax.transAxes, fontsize=7.2, color=SLATE)
        ax.set_xlim(0, 9.8)
        ax.set_xticks(np.arange(0, 11, 2))
        ax.set_xlabel('Time from onset (min)')
        if j == 0:
            ax.set_ylabel('Delivered heat (kW)')

        b = axes[1, j]
        style_grid(b, 'y')
        nets = []
        for k, prefix in enumerate(['true_', 'pg_']):
            comp = cases.loc[(i,prefix), ['base','delta_hp','aux','fan','minus_dU','total']].to_list()
            nets.append(comp[-1] / 1000.0)
            col = BLUE if k == 0 else CORAL
            b.bar(np.arange(6) + (k - 0.5) * 0.37, np.array(comp) / 1000.0,
                  width=0.35, color=col, edgecolor=NAVY, linewidth=0.4, alpha=0.9, zorder=3)
        b.axhline(0, c=NAVY, lw=0.75, zorder=4)
        b.set_xticks(range(6), ['Base', '$\\Delta$HP', 'Aux', 'Fan', '$-\\Delta U$', 'Net'],
                     rotation=35, ha='right', fontsize=7.4)
        b.yaxis.set_major_locator(MaxNLocator(5))
        b.margins(y=0.14)
        if j == 0:
            b.set_ylabel('10-min energy (MJ)')

        # Clean zero-overlap net-energy badge in upper panel
        pos_map = [
            (0.04, 0.95, 'left', 'top'),
            (0.96, 0.06, 'right', 'bottom'),
            (0.04, 0.95, 'left', 'top'),
        ]
        loc_x, loc_y, ha, va = pos_map[j]
        if j == 2:
            ax.set_ylim(-4.6, 8.6)
        txt = f'Obs net: {nets[0]:+.2f} MJ\nPred net: {nets[1]:+.2f} MJ'.replace('-', '\u2212')
        badge(ax, loc_x, loc_y, txt,
              ha=ha, va=va, ec=CORAL if j == 2 else '#B4C4D2',
              fc='#FDF6F4' if j == 2 else BADGE_BG, fontsize=6.7)

    handles = [
        Line2D([], [], c=BLUE, lw=1.75, label='Observed / reconstructed'),
        Line2D([], [], c=CORAL, lw=1.55, ls='--', label='PG-Decomp (held-out site)'),
        Line2D([], [], c=SLATE, ls=':', lw=1.0, label='Pre-event reference ($b$)'),
        Patch(facecolor=CORAL, alpha=0.24, edgecolor=CORAL, lw=0.5, label='Negative delivery ($q < 0$)'),
    ]
    fig.legend(handles=handles, ncol=4, loc='upper center', bbox_to_anchor=(0.535, 0.988), fontsize=7.3)
    save_fig(fig, 'Fig5_events')


def plot_fig6():
    curve = pd.read_csv(RES / 'sprint3_learning_curve.csv').query("pool=='common80'")
    data = pd.read_csv(RES / 'sprint3_pareto.csv')

    fig = plt.figure(figsize=(7.16, 6.05))
    top = fig.add_gridspec(1, 2, left=0.105, right=0.978, top=0.845, bottom=0.585, wspace=0.25)
    low = fig.add_gridspec(1, 2, left=0.105, right=0.978, top=0.385, bottom=0.098, wspace=0.25)

    fig.text(0.032, 0.962, '(a) Early-site calibration learning curves', weight='bold', fontsize=9.4)
    fig.text(0.978, 0.962, 'Identical test cohort  ·  10 sites, 10,463 events', ha='right', fontsize=7.6, color=SLATE)

    keys = [
        ('Fixed-Derate', 'Fixed-Derate + offset', SLATE, '^', '-.'),
        (GB, 'GBDT-Direct (uncal.)', BLUE, 's', '--'),
        (BIAS, 'GBDT + site offset', CORAL, 'D', '-'),
        (PG, 'PG-Decomp (branch cal.)', TEAL, 'o', '-'),
    ]
    for j, (metric, title, unit) in enumerate([
        ('del10_kJ_MAE', 'Delivered energy, first 10 min', 'kJ'),
        ('aux_peak_def_kW_MAE', 'Peak auxiliary input during defrost', 'kW'),
    ]):
        ax = fig.add_subplot(top[j])
        style_grid(ax, 'y')
        # Highlight recommended 5-20 event commissioning zone (indices 1..3)
        ax.axvspan(1, 3, color='#EAF5F3', alpha=0.65, lw=0, zorder=-3)
        ax.text(2.0, 0.94, 'Commissioning\n(5–20 events)', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=6.6, color=TEAL, style='italic')
        for model, label, c, m, ls in keys:
            sub = curve[curve.model == model].set_index('K').loc[list(KS)]
            ax.plot(range(6), sub[metric], ls=ls, color=c, marker=m, ms=4.5, mew=1.0,
                    mfc=c if model == PG else 'white', lw=1.5, label=label, zorder=4)
        # Annotate K=0 -> K=5 PG drop
        pg_sub = curve[curve.model == PG].set_index('K').loc[list(KS)][metric]
        drop_pct = 100.0 * (pg_sub.iloc[0] - pg_sub.iloc[1]) / pg_sub.iloc[0]
        ax.annotate(f'PG: $-${drop_pct:.1f}%\nat $K=5$', xy=(1, pg_sub.iloc[1]),
                    xytext=(1.75, pg_sub.iloc[1] + (210 if j == 0 else 1.55)),
                    arrowprops=dict(arrowstyle='->', color=TEAL, lw=0.9),
                    fontsize=6.9, color=TEAL, weight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=TEAL, lw=0.55), zorder=6)

        ax.set(xticks=range(6), xticklabels=KS, xlabel='Calibration events, $K$', ylabel=f'MAE ({unit})')
        ax.set_title(title, loc='left', pad=6, fontsize=8.3)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=0.06)
        ax.set_ylim(820, 1840) if j == 0 else ax.set_ylim(0.8, 10.1)

    fig.legend(*ax.get_legend_handles_labels(), loc='center', bbox_to_anchor=(0.535, 0.912), ncol=4, fontsize=7.2)

    fig.text(0.032, 0.492, '(b) Aggregate energy feasibility vs. delivery accuracy', weight='bold', fontsize=9.4)
    fig.text(0.978, 0.492, 'Blend weight $\\alpha \\in \\{0, 0.25, 0.50, 0.75, 1\\}$', ha='right', fontsize=7.6, color=SLATE)

    for j, (scheme, title) in enumerate([('S1_to_S2', 'Cross-winter transfer'), ('FewShot', 'New sites ($K = 20$)')]):
        ax = fig.add_subplot(low[j])
        style_grid(ax, 'both')
        ax.axvline(0, color=TEAL, ls=':', lw=1.0, zorder=2)
        ax.axvspan(-2.5, 0.4, color='#EAF5F3', alpha=0.55, lw=0, zorder=-3)
        d = data[data.scheme == scheme]
        for model, c, m, ls in [(GB, BLUE, 's', '-'), (NN, CORAL, 'o', '--')]:
            t = d[(d.source == model) & (d.route == 'fusion')].sort_values('alpha')
            x, y = t.impossible_pct.to_numpy(), t.del10_kJ_MAE.to_numpy()
            ax.plot(x, y, ls, color=c, lw=1.45, marker=m, ms=4.5, mew=1.0, mfc='white',
                    label=f'{model} $\\to$ PG', zorder=4)
            ax.plot(x[0], y[0], m, color=c, ms=4.8, zorder=5)
            # Subtle directional arrow from alpha=0.25 to alpha=0.75
            ax.annotate('', xy=(x[3], y[3]), xytext=(x[2], y[2]),
                        arrowprops=dict(arrowstyle='->', color=c, lw=1.0), zorder=5)
        pg_y = d[(d.source == GB) & (d.route == 'fusion')].sort_values('alpha').del10_kJ_MAE.iloc[-1]
        ax.plot(0, pg_y, 'D', color=TEAL, mec='white', mew=0.6, ms=6.2, label=PG, zorder=6)
        best = d[d.route == 'projected_fusion'].del10_kJ_MAE.min()
        ax.plot(0, best, '*', mfc=GOLD, mec=NAVY, mew=0.75, ms=10.5, label='Best projected blend', zorder=7)

        ax.annotate(f'PG: {pg_y:.1f}', (0, pg_y), xytext=(8, 6), textcoords='offset points',
                    va='bottom', color=TEAL, weight='bold', fontsize=7.2,
                    bbox=dict(boxstyle='round,pad=0.16', fc='white', ec=TEAL, lw=0.45, alpha=0.92))
        ax.annotate(f'Proj.: {best:.1f}', (0, best), xytext=(8, -1), textcoords='offset points',
                    va='center', color=NAVY, weight='bold', fontsize=7.2,
                    bbox=dict(boxstyle='round,pad=0.16', fc='white', ec=NAVY, lw=0.45, alpha=0.92))

        ax.set(xlim=(-2.5, 39 if j == 0 else 33), xticks=[0, 10, 20, 30],
               xlabel='Infeasible forecasts (%)', ylabel='Delivered energy MAE (kJ)')
        ax.set_title(title, loc='left', pad=6, fontsize=8.3)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(y=0.15)

    fig.legend(*ax.get_legend_handles_labels(), loc='center', bbox_to_anchor=(0.535, 0.442), ncol=4, fontsize=7.2)
    save_fig(fig, 'Fig6_adaptation_pareto')


if __name__ == '__main__':
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    plot_fig6()
    print('All 6 IJR publication figures generated in:', OUT)
