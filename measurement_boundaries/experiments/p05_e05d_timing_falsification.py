"""Phase 0.5 Part 3 — E05d: Aggressive Falsification Battery for Season-Dependent
Inter-Channel Timing Shifts (Attempting to Disprove Inter-Logger Clock Drift).

Implements all 7 falsification tests required by Co-PI review:
1. Separate normal heating startup (OFF->ON) vs shutdown (ON->OFF) delays.
2. Weather- & load-matched monthly lag (and within-month cold vs mild comparison).
3. Within-logger internal controls (x-x and y-y) vs cross-logger pairs (x-y).
4. Forensic RECORD_x / RECORD_y jump, reset, missingness, and difference audit.
5. Multi-peak cross-correlation audit + daily-block bootstrap 95% CIs (incl. Site 10 Mar 2023).
6. Synthetic known-lag injection recovery test (+-30, +-60, +-90 s).
7. Dedicated Site 10 (S1 vs S2, Jan-Mar 2023) forensic breakdown.

Preserves all Phase 0 files untouched; writes strictly to results_p05/.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.v2_io import (
    V2_ROOT, PRIMARY_SITES, ALL_SITES, SECOND_SEASON_SITES, DT,
    load_v1_primary, load_season_combined,
)

OUT = V2_ROOT / "results_p05"
OUT.mkdir(parents=True, exist_ok=True)


def xcorr_lag_profile(
    dx: np.ndarray,
    dy: np.ndarray,
    valid: np.ndarray,
    max_lag: int = 5,
    use_abs: bool = False,
) -> dict:
    """Compute cross-correlation profile corr(dx(t), dy(t + lg)) for lg in [-max_lag, +max_lag].

    Negative lg means dy moves BEFORE dx (e.g., outdoor logger y precedes indoor logger x).
    Returns primary peak, sub-step parabolic estimate, secondary peak (separated by >= 2 steps),
    and full correlation profile.
    """
    lags = np.arange(-max_lag, max_lag + 1)
    cs = {}
    n = len(dx)
    for lg in lags:
        if lg >= 0:
            a, b = dx[: n - lg], dy[lg:]
            v = valid[: n - lg] & valid[lg:]
        else:
            a, b = dx[-lg:], dy[: n + lg]
            v = valid[-lg:] & valid[: n + lg]
        a, b = a[v], b[v]
        if len(a) >= 100 and np.std(a) > 1e-12 and np.std(b) > 1e-12:
            cs[int(lg)] = float(np.corrcoef(a, b)[0, 1])
        else:
            cs[int(lg)] = np.nan

    score = lambda k: (abs(cs[k]) if use_abs else cs[k]) if np.isfinite(cs[k]) else -9.0
    best = max(lags, key=score)
    best_val = cs[int(best)]

    # Secondary peak at least 2 steps away from primary
    sec_cands = [int(k) for k in lags if abs(int(k) - int(best)) >= 2 and np.isfinite(cs[int(k)])]
    if sec_cands:
        sec_lag = max(sec_cands, key=score)
        sec_val = cs[sec_lag]
    else:
        sec_lag, sec_val = np.nan, np.nan

    sub_lag = float(best * DT)
    if -max_lag + 1 <= best <= max_lag - 1:
        y_l, y_0, y_r = cs[int(best) - 1], cs[int(best)], cs[int(best) + 1]
        if all(np.isfinite([y_l, y_0, y_r])):
            if use_abs:
                y_l, y_0, y_r = abs(y_l), abs(y_0), abs(y_r)
            denom = y_l - 2.0 * y_0 + y_r
            if abs(denom) > 1e-9:
                delta = 0.5 * (y_l - y_r) / denom
                if abs(delta) <= 1.0:
                    sub_lag = float((best + delta) * DT)

    return dict(
        best_lag_s=int(best * DT), sub_lag_s=sub_lag, best_corr=best_val,
        sec_lag_s=float(sec_lag * DT) if np.isfinite(sec_lag) else np.nan,
        sec_corr=sec_val,
        peak_ratio=(abs(best_val) / max(abs(sec_val), 1e-6)) if (np.isfinite(best_val) and np.isfinite(sec_val)) else np.nan,
        profile=cs,
    )


def run_record_counter_audit() -> None:
    print("=== E05d Test 1: Forensic RECORD_x & RECORD_y Counter Audit (All 12 Sites) ===", flush=True)
    rows = []
    for site in ALL_SITES:
        seasons = [1, 2] if site in SECOND_SEASON_SITES else [1]
        for s in seasons:
            raw = load_season_combined(site, s)
            rx = raw["RECORD_x"].to_numpy()
            ry = raw["RECORD_y"].to_numpy()
            ym_arr = raw.index.to_period("M").astype(str)
            for ym in sorted(pd.unique(ym_arr)):
                m = (ym_arr == ym)
                rxs, rys = rx[m], ry[m]
                fin = np.isfinite(rxs) & np.isfinite(rys)
                diff_xy = rxs[fin] - rys[fin]
                dx = np.diff(rxs)
                dy = np.diff(rys)
                dx_fin = dx[np.isfinite(dx)]
                dy_fin = dy[np.isfinite(dy)]
                rows.append(dict(
                    site=site, season=s, ym=ym, n_steps=int(m.sum()),
                    rx_miss_pct=100.0 * float(np.isnan(rxs).mean()),
                    ry_miss_pct=100.0 * float(np.isnan(rys).mean()),
                    rx_step_mode=float(pd.Series(dx_fin).mode().iloc[0]) if len(dx_fin) else np.nan,
                    ry_step_mode=float(pd.Series(dy_fin).mode().iloc[0]) if len(dy_fin) else np.nan,
                    rx_nonstandard_jumps=int(np.sum(np.abs(dx_fin - 6.0) > 1e-3)) if len(dx_fin) else 0,
                    ry_nonstandard_jumps=int(np.sum(np.abs(dy_fin - 6.0) > 1e-3)) if len(dy_fin) else 0,
                    rx_resets_neg=int(np.sum(dx_fin < 0)) if len(dx_fin) else 0,
                    ry_resets_neg=int(np.sum(dy_fin < 0)) if len(dy_fin) else 0,
                    diff_xy_min=float(np.min(diff_xy)) if len(diff_xy) else np.nan,
                    diff_xy_max=float(np.max(diff_xy)) if len(diff_xy) else np.nan,
                    diff_xy_span=float(np.max(diff_xy) - np.min(diff_xy)) if len(diff_xy) else np.nan,
                ))
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT / "e05d_record_counter_audit.csv", index=False)
    print("Sites/months where (RECORD_x - RECORD_y) span > 0 (i.e. counter drift/jump/reset):")
    anoms = rdf[rdf["diff_xy_span"] > 0]
    if len(anoms):
        print(anoms[["site", "season", "ym", "rx_nonstandard_jumps", "ry_nonstandard_jumps",
                     "rx_resets_neg", "ry_resets_neg", "diff_xy_min", "diff_xy_max", "diff_xy_span"]].to_string(index=False))
    else:
        print("  NONE across all 12 sites and all months! RECORD_x - RECORD_y is strictly constant within every month.")
    # Also check cross-month span per site-season
    ss_span = rdf.groupby(["site", "season"], as_index=False).agg(
        min_diff=("diff_xy_min", "min"), max_diff=("diff_xy_max", "max"),
        tot_rx_jumps=("rx_nonstandard_jumps", "sum"), tot_ry_jumps=("ry_nonstandard_jumps", "sum"),
        tot_rx_resets=("rx_resets_neg", "sum"), tot_ry_resets=("ry_resets_neg", "sum"),
    )
    ss_span["season_diff_span"] = ss_span["max_diff"] - ss_span["min_diff"]
    ss_span.to_csv(OUT / "e05d_record_counter_by_season.csv", index=False)
    print("\nCross-Season RECORD_x - RECORD_y Summary (Primary Sites):")
    print(ss_span[ss_span["site"].isin(PRIMARY_SITES)].to_string(index=False))


def run_startup_shutdown_and_within_logger_controls() -> None:
    print("\n=== E05d Test 2–5: Startup/Shutdown Split, Weather-Matched Strata, Within-Logger Controls & Multi-Peak Bootstrap ===", flush=True)
    focus_sites = [1, 2, 4, 5, 7, 8, 10]
    monthly_rows = []
    stratum_rows = []
    boot_rows = []
    rng = np.random.default_rng(2026051)

    for site in focus_sites:
        seasons = [1, 2] if site in SECOND_SEASON_SITES else [1]
        for s in seasons:
            raw = load_season_combined(site, s)
            m = raw["operating_mode"].to_numpy()
            pb = raw["power_blower"].to_numpy()
            po = raw["power_total"].to_numpy()
            tsup = raw["DB_supply_AVG"].to_numpy()
            tout = raw["T_ref_outdoor_clg_out"].to_numpy()
            tin = raw["T_ref_indoor_mid"].to_numpy()
            freq = raw["inverter_freq"].to_numpy()
            oa = raw["DB_outdoor"].to_numpy()

            ym_arr = raw.index.to_period("M").astype(str)
            day_arr = raw.index.date

            # Precompute first differences
            dpb = np.diff(pb)
            dpo = np.diff(po)
            dtsup = np.diff(tsup)
            dtout = np.diff(tout)
            dtin = np.diff(tin)
            dfreq = np.diff(freq)
            nondef_edge = (m[:-1] != 6) & (m[1:] != 6)

            for ym in sorted(pd.unique(ym_arr)):
                ix = np.where(ym_arr[:-1] == ym)[0]
                if len(ix) < 5000:
                    continue
                nd = nondef_edge[ix]

                # (A) Cross-logger electrical ALL non-defrost (x: blower vs y: ODU power)
                v_el = nd & np.isfinite(dpb[ix]) & np.isfinite(dpo[ix])
                p_all = xcorr_lag_profile(dpb[ix], dpo[ix], v_el, max_lag=5)

                # (B) Separate STARTUP (dpo > +0.15 or dpb > +0.015) vs SHUTDOWN (dpo < -0.15 or dpb < -0.015)
                # Keep full contiguous arrays but zero out opposite-sign transitions cleanly via clipped positive/negative parts!
                dpb_pos, dpo_pos = np.maximum(0.0, dpb[ix]), np.maximum(0.0, dpo[ix])
                dpb_neg, dpo_neg = np.maximum(0.0, -dpb[ix]), np.maximum(0.0, -dpo[ix])
                p_up = xcorr_lag_profile(dpb_pos, dpo_pos, v_el, max_lag=5)
                p_dn = xcorr_lag_profile(dpb_neg, dpo_neg, v_el, max_lag=5)

                # (C) Weather-matched subset: outdoor temp in [-2, +4] C (identical ambient regime across Oct-Mar!)
                oa_mid = (oa[ix] >= -2.0) & (oa[ix] <= 4.0)
                p_wx = xcorr_lag_profile(dpb[ix], dpo[ix], v_el & oa_mid, max_lag=5)

                # (D) Within-logger indoor control (x vs x): d(power_blower) vs d(DB_supply_AVG)
                v_xx = nd & np.isfinite(dpb[ix]) & np.isfinite(dtsup[ix])
                p_xx = xcorr_lag_profile(dpb[ix], dtsup[ix], v_xx, max_lag=5)

                # (E) Within-logger outdoor control (y vs y): d(power_total) vs d(T_ref_outdoor_clg_out)
                v_yy = nd & np.isfinite(dpo[ix]) & np.isfinite(dtout[ix])
                p_yy = xcorr_lag_profile(dpo[ix], dtout[ix], v_yy, max_lag=5)

                # (F) Within-logger outdoor control 2 (y vs y): d(inverter_freq) vs d(power_total)
                v_yy2 = nd & np.isfinite(dfreq[ix]) & np.isfinite(dpo[ix])
                p_yy2 = xcorr_lag_profile(dfreq[ix], dpo[ix], v_yy2, max_lag=5)

                # (G) Cross-logger thermal (x: DB_supply_AVG vs y: T_ref_outdoor_clg_out) on ALL non-defrost
                v_xy_th = nd & np.isfinite(dtsup[ix]) & np.isfinite(dtout[ix])
                p_xy_th = xcorr_lag_profile(dtsup[ix], dtout[ix], v_xy_th, max_lag=5)

                # (H) Cross-logger refrigerant (Sites 1, 2 only): d(T_ref_indoor_mid) [x] vs d(T_ref_outdoor_clg_out) [y]
                if site in (1, 2):
                    v_xy_ref = nd & np.isfinite(dtin[ix]) & np.isfinite(dtout[ix])
                    p_xy_ref = xcorr_lag_profile(dtin[ix], dtout[ix], v_xy_ref, max_lag=5)
                else:
                    p_xy_ref = dict(sub_lag_s=np.nan, best_corr=np.nan)

                # Fast exact daily-block bootstrap (500 draws) via precomputed per-day sufficient stats
                days_u = pd.unique(day_arr[ix])
                day_slices = [np.where(day_arr[ix] == d)[0] for d in days_u if np.sum(day_arr[ix] == d) > 10]
                b_lags = []
                if len(day_slices) >= 10:
                    dpb_m, dpo_m = dpb[ix], dpo[ix]
                    n_d = len(day_slices)
                    lags_arr = np.arange(-5, 6)
                    # Sufficient stats per (day, lag): [cnt, sa, sb, saa, sbb, sab]
                    stats = np.zeros((n_d, len(lags_arr), 6), dtype=np.float64)
                    for di, sl_d in enumerate(day_slices):
                        a_d, b_d, v_d = dpb_m[sl_d], dpo_m[sl_d], v_el[sl_d]
                        ld = len(sl_d)
                        for li, lg in enumerate(lags_arr):
                            if lg >= 0:
                                a1, b1, v1 = a_d[: ld - lg], b_d[lg:], v_d[: ld - lg] & v_d[lg:]
                            else:
                                a1, b1, v1 = a_d[-lg:], b_d[: ld + lg], v_d[-lg:] & v_d[: ld + lg]
                            if v1.any():
                                av, bv = a1[v1], b1[v1]
                                stats[di, li, 0] = len(av)
                                stats[di, li, 1] = av.sum()
                                stats[di, li, 2] = bv.sum()
                                stats[di, li, 3] = np.dot(av, av)
                                stats[di, li, 4] = np.dot(bv, bv)
                                stats[di, li, 5] = np.dot(av, bv)
                    # Vectorized 500 draws: draw integer weights (500, n_d)
                    picks = rng.integers(0, n_d, size=(500, n_d))
                    w_mat = np.zeros((500, n_d), dtype=np.float64)
                    for b in range(500):
                        np.add.at(w_mat[b], picks[b], 1.0)
                    # agg shape: (500, 11, 6)
                    agg = np.einsum("bd,dlk->blk", w_mat, stats)
                    cnt = agg[:, :, 0]
                    sa, sb, saa, sbb, sab = agg[:, :, 1], agg[:, :, 2], agg[:, :, 3], agg[:, :, 4], agg[:, :, 5]
                    num = cnt * sab - sa * sb
                    den = np.sqrt(np.maximum(0.0, (cnt * saa - sa * sa) * (cnt * sbb - sb * sb)))
                    corr_b = np.where((cnt > 100) & (den > 1e-12), num / np.where(den > 1e-12, den, 1.0), np.nan)
                    for b in range(500):
                        row_c = corr_b[b]
                        if not np.isfinite(row_c).any():
                            continue
                        bi = int(np.nanargmax(row_c))
                        best_b = int(lags_arr[bi])
                        sl_b = float(best_b * DT)
                        if 1 <= bi <= len(lags_arr) - 2 and np.isfinite(row_c[bi - 1 : bi + 2]).all():
                            denp = row_c[bi - 1] - 2.0 * row_c[bi] + row_c[bi + 1]
                            if abs(denp) > 1e-9:
                                dl = 0.5 * (row_c[bi - 1] - row_c[bi + 1]) / denp
                                if abs(dl) <= 1.0:
                                    sl_b = float((best_b + dl) * DT)
                        b_lags.append(sl_b)

                monthly_rows.append(dict(
                    site=site, season=s, ym=ym,
                    med_outdoor_C=float(np.nanmedian(oa[ix])),
                    xy_elec_best_s=p_all["best_lag_s"],
                    xy_elec_sub_s=p_all["sub_lag_s"],
                    xy_elec_ci_lo=float(np.quantile(b_lags, 0.025)) if b_lags else np.nan,
                    xy_elec_ci_hi=float(np.quantile(b_lags, 0.975)) if b_lags else np.nan,
                    xy_elec_corr=p_all["best_corr"],
                    xy_elec_sec_lag_s=p_all["sec_lag_s"],
                    xy_elec_sec_corr=p_all["sec_corr"],
                    xy_elec_peak_ratio=p_all["peak_ratio"],
                    xy_startup_sub_s=p_up["sub_lag_s"],
                    xy_startup_corr=p_up["best_corr"],
                    xy_shutdown_sub_s=p_dn["sub_lag_s"],
                    xy_shutdown_corr=p_dn["best_corr"],
                    xy_wx_matched_sub_s=p_wx["sub_lag_s"],
                    xy_wx_matched_corr=p_wx["best_corr"],
                    xx_indoor_ctrl_sub_s=p_xx["sub_lag_s"],
                    xx_indoor_ctrl_corr=p_xx["best_corr"],
                    yy_outdoor_ctrl_sub_s=p_yy["sub_lag_s"],
                    yy_outdoor_ctrl_corr=p_yy["best_corr"],
                    yy_freq_odu_sub_s=p_yy2["sub_lag_s"],
                    yy_freq_odu_corr=p_yy2["best_corr"],
                    xy_thermal_sub_s=p_xy_th["sub_lag_s"],
                    xy_thermal_corr=p_xy_th["best_corr"],
                    xy_ref_sub_s=p_xy_ref["sub_lag_s"],
                    xy_ref_corr=p_xy_ref["best_corr"],
                ))

            # Within-season weather-sensitivity control: compare COLD (DB_outdoor < -2 C) vs MILD (DB_outdoor > +4 C)
            v_el_all = nondef_edge & np.isfinite(dpb) & np.isfinite(dpo)
            for wlabel, wmask in [("cold_lt_m2C", oa[:-1] < -2.0), ("mid_m2_to_p4C", (oa[:-1] >= -2.0) & (oa[:-1] <= 4.0)), ("mild_gt_p4C", oa[:-1] > 4.0)]:
                pw = xcorr_lag_profile(dpb, dpo, v_el_all & wmask, max_lag=5)
                stratum_rows.append(dict(
                    site=site, season=s, oa_bin=wlabel, n_valid=int((v_el_all & wmask).sum()),
                    xy_elec_sub_s=pw["sub_lag_s"], xy_elec_corr=pw["best_corr"],
                    sec_lag_s=pw["sec_lag_s"], sec_corr=pw["sec_corr"],
                ))

    mdf = pd.DataFrame(monthly_rows)
    mdf.to_csv(OUT / "e05d_falsification_monthly.csv", index=False)
    sdf = pd.DataFrame(stratum_rows)
    sdf.to_csv(OUT / "e05d_weather_stratum_control.csv", index=False)

    print("\n--- E05d Site 01, Site 02, Site 10 Full Falsification Table ---")
    cols_show = ["site", "season", "ym", "med_outdoor_C",
                 "xy_elec_sub_s", "xy_elec_ci_lo", "xy_elec_ci_hi", "xy_elec_sec_lag_s", "xy_elec_sec_corr",
                 "xy_startup_sub_s", "xy_shutdown_sub_s", "xy_wx_matched_sub_s",
                 "xx_indoor_ctrl_sub_s", "yy_outdoor_ctrl_sub_s", "xy_ref_sub_s"]
    print(mdf[mdf["site"].isin([1, 2, 10])][cols_show].round(1).to_string(index=False))

    print("\n--- E05d Within-Season Weather-Bin Control (Does Outdoor Temp Alone Shift Lag?) ---")
    print(sdf[sdf["site"].isin([1, 2, 5, 8, 10])].round(2).to_string(index=False))


def run_synthetic_lag_recovery() -> None:
    print("\n=== E05d Test 6: Synthetic Known-Lag Injection Recovery Test ===", flush=True)
    # Take real Site 02 Season 1 (Oct 2021, near-zero baseline) & Site 01 Season 1, shift indoor stream by known k steps
    rec_rows = []
    for site in [1, 2, 10]:
        raw = load_season_combined(site, 1)
        m = raw["operating_mode"].to_numpy()
        pb = raw["power_blower"].to_numpy()
        po = raw["power_total"].to_numpy()
        dpb0 = np.diff(pb)
        dpo0 = np.diff(po)
        v0 = (m[:-1] != 6) & (m[1:] != 6) & np.isfinite(dpb0) & np.isfinite(dpo0)
        base = xcorr_lag_profile(dpb0, dpo0, v0, max_lag=8)["sub_lag_s"]
        for shift_steps in [-3, -2, -1, 0, 1, 2, 3]:
            # Define dpb_s[t] = dpb0[t + shift_steps], dpo_s[t] = dpo0[t].
            # Then corr(dpb_s(t), dpo_s(t + lg)) = corr(dpb0(t + shift_steps), dpo0(t + lg))
            # = corr(dpb0(u), dpo0(u + lg - shift_steps)), which peaks at lg = best0 + shift_steps.
            if shift_steps > 0:
                dpb_s = dpb0[shift_steps:]
                dpo_s = dpo0[:-shift_steps]
                v_s = v0[shift_steps:] & v0[:-shift_steps]
            elif shift_steps < 0:
                k = -shift_steps
                dpb_s = dpb0[:-k]
                dpo_s = dpo0[k:]
                v_s = v0[:-k] & v0[k:]
            else:
                dpb_s, dpo_s, v_s = dpb0, dpo0, v0
            est = xcorr_lag_profile(dpb_s, dpo_s, v_s, max_lag=8)["sub_lag_s"]
            expected_delta = shift_steps * DT
            observed_delta = est - base
            rec_rows.append(dict(
                site=site, injected_delta_s=expected_delta,
                baseline_lag_s=base, estimated_lag_s=est,
                recovered_delta_s=observed_delta,
                recovery_error_s=observed_delta - expected_delta,
            ))
    syn_df = pd.DataFrame(rec_rows)
    syn_df.to_csv(OUT / "e05d_synthetic_lag_recovery.csv", index=False)
    print(syn_df.round(2).to_string(index=False))


def main() -> None:
    run_record_counter_audit()
    run_startup_shutdown_and_within_logger_controls()
    run_synthetic_lag_recovery()


if __name__ == "__main__":
    main()
