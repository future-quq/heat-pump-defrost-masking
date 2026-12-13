"""E01 (Per-site dynamic channel QC, latent-heat convention, logger sync) and
E02 (Gate G1: Sites 01 & 02 independent indoor-coil temperature evidence).

Read-only on V1 frozen files and local caches. Outputs written strictly to
HeatPumpDefrost_V2/results/.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.v2_io import (
    V2_ROOT, PRIMARY_SITES, ALL_SITES, SECOND_SEASON_SITES, DT,
    load_v1_primary, load_v1_reference_cohorts, load_season_combined, lag_filter,
)

RES = V2_ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def run_e01(df_primary: pd.DataFrame, gas: pd.DataFrame, meter: pd.DataFrame) -> None:
    print("=== Running E01: Per-Site Dynamic Channel QC & Clock Sync ===", flush=True)
    all_events = pd.concat([
        df_primary[["event_id", "site", "season", "start", "end", "duration_s"]].assign(cohort="primary"),
        gas[["event_id", "site", "season", "start", "end", "duration_s"]].assign(cohort="gas_reference"),
        meter[["event_id", "site", "season", "start", "end", "duration_s"]].assign(cohort="meter_review"),
    ], ignore_index=True)

    ref_channels = [
        "T_ref_indoor_mid", "T_ref_indoor_htg_out",
        "T_ref_outdoor_mid", "T_ref_outdoor_clg_out",
    ]
    extra_check_channels = [
        "DB_supply_1", "DB_supply_2", "DB_supply_3", "DB_supply_AVG",
        "DB_supply_RH", "DB_return", "DB_return_RH",
        "inverter_freq", "current_compressor", "current_outdoor_unit", "current_indoor_unit",
    ]

    qc_rows = []
    latent_rows = []
    sync_rows = []

    for site in ALL_SITES:
        seasons = [1, 2] if site in SECOND_SEASON_SITES else [1]
        ev_site = all_events[all_events["site"] == site].copy()
        cohort = ev_site["cohort"].iloc[0] if len(ev_site) else "none"

        season_dfs = {s: load_season_combined(site, s) for s in seasons}

        # 1. Latent heat convention check across operating modes
        all_mode = np.concatenate([season_dfs[s]["operating_mode"].to_numpy() for s in seasons])
        all_lat = np.concatenate([season_dfs[s]["capacity_latent"].to_numpy() for s in seasons])
        for mode_code, mode_name in [(3, "heating_hp"), (5, "heating_aux"), (6, "defrost"), (2, "cooling")]:
            m = (all_mode == mode_code) & np.isfinite(all_lat)
            vals = all_lat[m]
            latent_rows.append(dict(
                site=site, cohort=cohort, mode=mode_code, mode_name=mode_name,
                n_samples=int(m.sum()),
                frac_exact_zero=float((vals == 0).mean()) if len(vals) else np.nan,
                frac_nonzero=float((np.abs(vals) > 1e-6).mean()) if len(vals) else np.nan,
                median_W=float(np.median(vals)) if len(vals) else np.nan,
                p99_abs_W=float(np.quantile(np.abs(vals), 0.99)) if len(vals) else np.nan,
            ))

        # 2. Event-window dynamic channel QC (window: [-6 steps (-3 min), end + 10 steps (+5 min)], plus [0, +20 min) SD)
        ev_by_season = {s: ev_site[ev_site["season"] == s] for s in seasons}
        for ch in ref_channels + extra_check_channels:
            win_ranges = []
            win_sds_20 = []
            pre_meds = []
            def_mins = []
            def_maxs = []
            signed_drops = []
            signed_rises = []
            total_pts = 0
            miss_pts = 0
            unique_vals = set()

            for s, g in ev_by_season.items():
                if not len(g):
                    continue
                raw = season_dfs[s]
                arr = raw[ch].to_numpy()
                pos_arr = raw.index.get_indexer(g["start"])
                n_arr = (g["duration_s"].to_numpy() // DT).astype(int)
                for pos, n in zip(pos_arr, n_arr):
                    w = arr[pos - 6 : pos + n + 10]  # [-3 min, end + 5 min)
                    total_pts += len(w)
                    fin = w[np.isfinite(w)]
                    miss_pts += len(w) - len(fin)
                    if len(fin) >= 2:
                        win_ranges.append(float(fin.max() - fin.min()))
                    w20 = arr[pos : pos + 40]
                    fin20 = w20[np.isfinite(w20)]
                    if len(fin20) >= 2:
                        win_sds_20.append(float(np.std(fin20, ddof=1)))
                    w_pre = arr[pos - 10 : pos - 4]  # [-5 min, -2 min)
                    w_def = arr[pos : pos + n]       # strict [t_start, t_end)
                    fp = w_pre[np.isfinite(w_pre)]
                    fd = w_def[np.isfinite(w_def)]
                    if len(fd):
                        unique_vals.update(np.round(fd, 5).tolist())
                    if len(fp) and len(fd):
                        pm = float(np.median(fp))
                        dmin = float(np.min(fd))
                        dmax = float(np.max(fd))
                        pre_meds.append(pm)
                        def_mins.append(dmin)
                        def_maxs.append(dmax)
                        signed_drops.append(dmin - pm)
                        signed_rises.append(dmax - pm)

            miss_frac = (miss_pts / total_pts) if total_pts else 1.0
            med_range = float(np.median(win_ranges)) if win_ranges else np.nan
            med_sd20 = float(np.median(win_sds_20)) if win_sds_20 else np.nan
            frac_ge_2 = float(np.mean(np.array(win_ranges) >= 2.0)) if win_ranges else 0.0
            frac_ge_5 = float(np.mean(np.array(win_ranges) >= 5.0)) if win_ranges else 0.0
            pass_ref_qc = (
                (ch in ref_channels)
                and (miss_frac < 0.05)
                and np.isfinite(med_range) and (med_range >= 5.0)
                and (frac_ge_2 >= 0.90)
            )
            qc_rows.append(dict(
                site=site, cohort=cohort, n_events=len(ev_site), channel=ch,
                is_ref_channel=ch in ref_channels,
                event_missing_frac=miss_frac,
                n_unique_defrost=len(unique_vals),
                median_pre_val=float(np.median(pre_meds)) if pre_meds else np.nan,
                median_def_min=float(np.median(def_mins)) if def_mins else np.nan,
                median_def_max=float(np.median(def_maxs)) if def_maxs else np.nan,
                median_signed_drop=float(np.median(signed_drops)) if signed_drops else np.nan,
                median_signed_rise=float(np.median(signed_rises)) if signed_rises else np.nan,
                median_window_range=med_range,
                median_20min_sd=med_sd20,
                frac_range_ge_2=frac_ge_2,
                frac_range_ge_5=frac_ge_5,
                pass_dynamic_ref_qc=bool(pass_ref_qc),
            ))

        # 3. Indoor (RECORD_x) vs Outdoor (RECORD_y) datalogger sync check
        rec_x_miss = np.mean([season_dfs[s]["RECORD_x"].isna().mean() for s in seasons])
        rec_y_miss = np.mean([season_dfs[s]["RECORD_y"].isna().mean() for s in seasons])
        # Check cross-correlation of first-differences around defrost [-10, +20] steps:
        # (a) dT_ref_indoor_mid (indoor logger x) vs dT_ref_outdoor_clg_out (outdoor logger y)
        # (b) d(DB_supply_AVG) (indoor logger x) vs d(T_ref_outdoor_clg_out) (outdoor logger y)
        # (c) d(power_indoor_total) (x) vs d(power_total) (y)
        lags = np.arange(-4, 5)  # -120 s to +120 s in 30 s steps
        pair_defs = [
            ("T_ref_indoor_mid", "T_ref_outdoor_clg_out"),
            ("power_indoor_total", "power_total"),
            ("DB_supply_AVG", "T_ref_outdoor_clg_out"),
        ]
        for ch_x, ch_y in pair_defs:
            dx_all, dy_all = [], []
            for s, g in ev_by_season.items():
                if not len(g):
                    continue
                raw = season_dfs[s]
                ax = raw[ch_x].to_numpy()
                ay = raw[ch_y].to_numpy()
                for pos in raw.index.get_indexer(g["start"]):
                    wx = np.diff(ax[pos - 10 : pos + 21])
                    wy = np.diff(ay[pos - 10 : pos + 21])
                    if np.isfinite(wx).all() and np.isfinite(wy).all():
                        dx_all.append(wx)
                        dy_all.append(wy)
            if len(dx_all) >= 20:
                X = np.array(dx_all)  # (N, 30)
                Y = np.array(dy_all)
                corrs = {}
                for lg in lags:
                    # corr(X(t), Y(t + lg)): positive lg means Y lags X (X moves first)
                    if lg >= 0:
                        xa = X[:, : X.shape[1] - lg].ravel()
                        ya = Y[:, lg:].ravel()
                    else:
                        xa = X[:, -lg:].ravel()
                        ya = Y[:, : Y.shape[1] + lg].ravel()
                    if np.std(xa) > 1e-9 and np.std(ya) > 1e-9:
                        corrs[int(lg)] = float(np.corrcoef(xa, ya)[0, 1])
                    else:
                        corrs[int(lg)] = np.nan
                best_lag = max(corrs, key=lambda k: abs(corrs[k]) if np.isfinite(corrs[k]) else -1.0)
                sync_rows.append(dict(
                    site=site, pair=f"{ch_x}__vs__{ch_y}", n_valid_events=len(dx_all),
                    rec_x_missing=rec_x_miss, rec_y_missing=rec_y_miss,
                    peak_abs_lag_steps=best_lag, peak_abs_lag_s=best_lag * DT,
                    corr_at_0=corrs.get(0, np.nan),
                    corr_at_peak=corrs.get(best_lag, np.nan),
                    corr_minus1=corrs.get(-1, np.nan),
                    corr_plus1=corrs.get(1, np.nan),
                ))

    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(RES / "e01_channel_qc.csv", index=False)
    pd.DataFrame(latent_rows).to_csv(RES / "e01_latent_convention.csv", index=False)
    pd.DataFrame(sync_rows).to_csv(RES / "e01_logger_sync.csv", index=False)

    print("\n--- E01 Refrigerant Channel Dynamic QC Summary (All 12 Sites) ---")
    ref_summary = qc_df[qc_df["is_ref_channel"]][
        ["site", "cohort", "channel", "event_missing_frac", "median_pre_val",
         "median_def_min", "median_def_max", "median_window_range", "median_20min_sd",
         "frac_range_ge_2", "pass_dynamic_ref_qc"]
    ]
    print(ref_summary.round(3).to_string(index=False))

    print("\n--- E01 Indoor vs Outdoor Logger Cross-Correlation (T_ref_indoor_mid vs T_ref_outdoor_clg_out) ---")
    sync_df = pd.DataFrame(sync_rows)
    print(sync_df[sync_df["pair"] == "T_ref_indoor_mid__vs__T_ref_outdoor_clg_out"].round(3).to_string(index=False))


def run_e02(df_primary: pd.DataFrame, windows: np.ndarray) -> None:
    print("\n=== Running E02 (Gate G1): Sites 01 & 02 Indoor Refrigerant Evidence ===", flush=True)
    # Compute V1 lag-90 residual for Site 01 & Site 02 exact reconciliation
    heat90, _ = lag_filter(windows[:, :, 1], 90)
    heat20, _ = lag_filter(windows[:, :, 1], 20)

    ev_rows = []
    summary_rows = []

    for site in [1, 2, 4]:
        sub = df_primary[df_primary["site"] == site].copy()
        seasons = sorted(sub["season"].unique())
        season_dfs = {s: load_season_combined(site, s) for s in seasons}

        for idx, row in sub.iterrows():
            raw = season_dfs[int(row["season"])]
            pos = raw.index.get_loc(row["start"])
            n = int(row["duration_s"]) // DT

            # Exact V1 verification on windows
            q_def = windows[idx, 120 : 120 + n, 0]
            aux_def = windows[idx, 120 : 120 + n, 1]
            r0_def = windows[idx, 120 : 120 + n, 2]
            e_del = float(np.sum(q_def) * DT)
            r0 = float(np.sum(r0_def) * DT)
            r20 = float(np.sum(q_def - heat20[idx, 120 : 120 + n]) * DT)
            r90 = float(np.sum(q_def - heat90[idx, 120 : 120 + n]) * DT)

            v1_masked = (e_del >= 0.0) and (r0 < 0.0)
            if v1_masked:
                stratum = "masked_v1"
            elif e_del < 0.0:
                stratum = "unmasked_neg_delivery"
            else:
                stratum = "unmasked_pos_residual"

            # Pull exact raw channels for D = [pos, pos+n) and D+1 = [pos, pos+n]
            for win_name, end_off in [("strict_half_open", n), ("plus1_exit", n + 1)]:
                sl = slice(pos, pos + end_off)
                t_mid = raw["T_ref_indoor_mid"].to_numpy()[sl]
                t_out = raw["T_ref_indoor_htg_out"].to_numpy()[sl]
                t_ret = raw["DB_return"].to_numpy()[sl]
                t_sup = raw["DB_supply_AVG"].to_numpy()[sl]
                mdot = raw["indoor_massflow"].to_numpy()[sl]
                # aux power aligned to window
                p_aux_w = windows[idx, 120 : 120 + end_off, 1]

                d_mid = t_mid - t_ret
                d_out = t_out - t_ret
                d_sup = t_sup - t_ret

                rec = dict(
                    event_id=row["event_id"], site=site, season=int(row["season"]),
                    window=win_name, duration_s=int(row["duration_s"]),
                    e_del_kJ=e_del, r0_kJ=r0, r20_kJ=r20, r90_kJ=r90,
                    v1_masked=v1_masked,
                    lag90_disagree=bool(v1_masked and (r90 >= 0.0)),
                    stratum=stratum,
                    aux_def_kW=float(row["aux_def_kW"]),
                    del_def_kW=float(row["del_def_kW"]),
                    min_d_mid_K=float(np.nanmin(d_mid)) if np.isfinite(d_mid).any() else np.nan,
                    min_d_out_K=float(np.nanmin(d_out)) if np.isfinite(d_out).any() else np.nan,
                    mean_d_mid_K=float(np.nanmean(d_mid)) if np.isfinite(d_mid).any() else np.nan,
                    max_d_sup_K=float(np.nanmax(d_sup)) if np.isfinite(d_sup).any() else np.nan,
                )
                for delta in [0.0, 2.0, 5.0, 10.0]:
                    dk = int(delta)
                    c_mid = d_mid < -delta if delta == 0.0 else d_mid <= -delta
                    c_both = c_mid & (d_out < -delta if delta == 0.0 else d_out <= -delta)
                    c_sup = d_sup > 0.0
                    c_sup05 = d_sup >= 0.5
                    c_flow = mdot > 0.05
                    c_aux = p_aux_w > 1.0
                    rec[f"any_mid_lt_{dk}K"] = bool(np.any(c_mid))
                    rec[f"any_both_lt_{dk}K"] = bool(np.any(c_both))
                    rec[f"simul_mid_sup_flow_{dk}K"] = bool(np.any(c_mid & c_sup & c_flow))
                    rec[f"simul_mid_sup_flow_aux_{dk}K"] = bool(np.any(c_mid & c_sup & c_flow & c_aux))
                    rec[f"simul_both_sup_flow_{dk}K"] = bool(np.any(c_both & c_sup & c_flow))
                    rec[f"simul_both_sup_flow_aux_{dk}K"] = bool(np.any(c_both & c_sup & c_flow & c_aux))
                    rec[f"simul_both_sup05_flow_aux_{dk}K"] = bool(np.any(c_both & c_sup05 & c_flow & c_aux))
                ev_rows.append(rec)

    ev_df = pd.DataFrame(ev_rows)
    ev_df.to_csv(RES / "e02_indoor_ref_events.csv", index=False)

    # Aggregate summary by site, window, and stratum (plus lag90_disagree cohort)
    for (site, win_name), g_sw in ev_df.groupby(["site", "window"]):
        strata_groups = [("ALL", g_sw)] + list(g_sw.groupby("stratum"))
        if site == 1:
            strata_groups.append(("lag90_disagree_214", g_sw[g_sw["lag90_disagree"]]))
        for st_name, g in strata_groups:
            if not len(g):
                continue
            srow = dict(
                site=site, window=win_name, stratum=st_name, n=len(g),
                med_min_d_mid_K=float(g["min_d_mid_K"].median()),
                med_min_d_out_K=float(g["min_d_out_K"].median()),
                med_aux_def_kW=float(g["aux_def_kW"].median()),
                med_del_def_kW=float(g["del_def_kW"].median()),
            )
            for col in [
                "any_mid_lt_0K", "any_mid_lt_2K", "any_mid_lt_5K", "any_mid_lt_10K",
                "any_both_lt_0K", "any_both_lt_2K", "any_both_lt_5K",
                "simul_mid_sup_flow_0K", "simul_mid_sup_flow_2K", "simul_mid_sup_flow_5K",
                "simul_mid_sup_flow_aux_0K", "simul_mid_sup_flow_aux_2K", "simul_mid_sup_flow_aux_5K",
                "simul_both_sup_flow_0K", "simul_both_sup_flow_aux_0K",
                "simul_both_sup_flow_aux_2K", "simul_both_sup_flow_aux_5K",
                "simul_both_sup05_flow_aux_2K",
            ]:
                srow[col + "_n"] = int(g[col].sum())
                srow[col + "_pct"] = float(100.0 * g[col].mean())
            summary_rows.append(srow)

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(RES / "e02_indoor_ref_summary.csv", index=False)

    print("\n--- E02 Gate G1 Summary (Sites 01 & 02, strict half-open D vs plus1_exit) ---")
    cols_show = [
        "site", "window", "stratum", "n", "med_min_d_mid_K",
        "any_mid_lt_0K_n", "any_mid_lt_0K_pct",
        "simul_mid_sup_flow_aux_2K_n", "simul_mid_sup_flow_aux_2K_pct",
        "simul_both_sup_flow_aux_0K_n", "simul_both_sup_flow_aux_2K_pct",
        "simul_both_sup_flow_aux_5K_pct",
    ]
    print(sum_df[sum_df["site"].isin([1, 2])][cols_show].round(2).to_string(index=False))


def main() -> None:
    df_primary, windows, _, _ = load_v1_primary()
    gas, meter = load_v1_reference_cohorts()
    run_e01(df_primary, gas, meter)
    run_e02(df_primary, windows)


if __name__ == "__main__":
    main()
