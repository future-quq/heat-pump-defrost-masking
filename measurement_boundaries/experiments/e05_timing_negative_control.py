"""E05 (Gate G3): Thermal-transition onset proxy (Detector A causal online &
Detector B multi-channel confirmation), full-season non-defrost negative
controls across 9 responsive primary sites, selection-bias audit of undetected
events, denominator reconciliation, V1 pre_kW leakage check, and Season 1 vs
Season 2 clock-drift impact on pre-label auxiliary contamination.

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
    V2_ROOT, V1_ROOT, PRIMARY_SITES, SECOND_SEASON_SITES, DT,
    load_v1_primary, load_season_combined,
)

RES = V2_ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
RESPONSIVE_SITES = [1, 2, 4, 5, 7, 8, 10, 11, 12]  # Site 06 fails E01 outdoor-ref dynamic QC


def compute_detector_a_signals(
    temp: np.ndarray,
    power_odu: np.ndarray,
    mode: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized strictly causal Detector A primitives using ONLY samples <= i.

    Returns (B_i, D_i, S_i, sigma_i, prior_heat_mode, prior_heat_elec).
    """
    n = len(temp)
    # 1. Baseline B_i = median(T[i-10 : i-3]) -> 7 samples: i-10, ..., i-4
    # Vectorized via 2D view of shape (n - 10, 7)
    B = np.full(n, np.nan, dtype=np.float64)
    w_base = np.lib.stride_tricks.sliding_window_view(temp, 7)  # w_base[k] = temp[k : k+7]
    # For index i >= 10, i-10..i-4 is k = i - 10
    valid_cnt = np.sum(np.isfinite(w_base), axis=1)
    b_vals = np.full(len(w_base), np.nan, dtype=np.float64)
    ok_b = valid_cnt >= 5
    b_vals[ok_b] = np.nanmedian(w_base[ok_b], axis=1)
    B[10:] = b_vals[: n - 10]

    # 2. Drop D_i = B_i - T_i and instantaneous slope S_i = (T_i - T_{i-1}) / 30
    D = B - temp
    dT = np.full(n, np.nan, dtype=np.float64)
    dT[1:] = temp[1:] - temp[:-1]
    S = dT / float(DT)

    # 3. Robust baseline noise sigma_i = 1.4826 * MAD(dT[i-20 : i-2]) -> 18 samples: i-20 .. i-3
    sigma = np.full(n, np.nan, dtype=np.float64)
    w_dt = np.lib.stride_tricks.sliding_window_view(dT, 18)  # w_dt[k] = dT[k : k+18]
    # For index i >= 20, i-20..i-3 is k = i - 20
    dt_cnt = np.sum(np.isfinite(w_dt), axis=1)
    sig_vals = np.full(len(w_dt), np.nan, dtype=np.float64)
    ok_s = dt_cnt >= 10
    sub_dt = w_dt[ok_s]
    med_dt = np.nanmedian(sub_dt, axis=1, keepdims=True)
    mad_dt = np.nanmedian(np.abs(sub_dt - med_dt), axis=1)
    sig_vals[ok_s] = 1.4826 * mad_dt
    sigma[20:] = sig_vals[: n - 20]

    # 4. Prior heating activity (strictly causal: i-4..i-1)
    w_p = np.lib.stride_tricks.sliding_window_view(power_odu, 4)
    prior_elec = np.zeros(n, dtype=bool)
    p_cnt = np.sum(np.isfinite(w_p), axis=1)
    p_med = np.full(len(w_p), np.nan, dtype=np.float64)
    ok_p = p_cnt >= 3
    p_med[ok_p] = np.nanmedian(w_p[ok_p], axis=1)
    prior_elec[4:] = p_med[: n - 4] > 0.3

    prior_mode = np.zeros(n, dtype=bool)
    prior_mode[1:] = np.isin(mode[:-1], [3, 5])
    prior_heat_mode = prior_elec & prior_mode

    return B, D, S, sigma, prior_heat_mode, prior_elec


def trigger_mask(
    D: np.ndarray,
    S: np.ndarray,
    sigma: np.ndarray,
    prior_gate: np.ndarray,
    d_min: float = 3.0,
    k_sigma: float = 4.0,
    s_max: float = -0.05,
    confirm_m: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (first_drop_mask, confirmed_mask) strictly causally.

    If confirm_m == 1: confirmed_mask == first_drop_mask (0 s latency).
    If confirm_m == 2: requires step i-1 to satisfy primary trigger AND step i
    to keep D_i >= max(d_min, k_sigma * sigma_{i-1}) and T_i <= T_{i-1} + 0.2 (non-rebounding).
    """
    thr = np.maximum(d_min, k_sigma * np.nan_to_num(sigma, nan=0.0))
    cand = (
        prior_gate
        & np.isfinite(D) & np.isfinite(S) & np.isfinite(sigma)
        & (D >= thr)
        & (S <= s_max)
    )
    if confirm_m == 1:
        return cand, cand.copy()
    # confirm_m == 2: confirmed at i if cand[i-1] and drop stays >= thr at i with non-positive slope (S_i <= 0)
    conf = np.zeros_like(cand)
    conf[1:] = cand[:-1] & np.isfinite(D[1:]) & (D[1:] >= thr[:-1]) & np.isfinite(S[1:]) & (S[1:] <= 0.0)
    # Associated first-drop timestamp is i-1 for confirmed events
    first_of_conf = np.zeros_like(cand)
    first_of_conf[:-1] = conf[1:]
    return first_of_conf, conf


def all_mode6_exclusion_mask(mode: np.ndarray, pad_pre: int = 20, pad_post: int = 60) -> np.ndarray:
    """Exclude [-10 min, +30 min] around EVERY raw mode==6 sample (including short/rejected defrosts)."""
    m6 = (mode == 6)
    n = len(mode)
    excl = np.zeros(n, dtype=bool)
    ix = np.flatnonzero(m6)
    if not len(ix):
        return excl
    # Vectorized interval marking via difference array
    diff = np.zeros(n + 1, dtype=np.int32)
    starts = np.maximum(0, ix - pad_pre)
    ends = np.minimum(n, ix + pad_post + 1)
    np.add.at(diff, starts, 1)
    np.add.at(diff, ends, -1)
    excl = np.cumsum(diff[:-1]) > 0
    return excl


def cluster_episodes(idxs: np.ndarray, gap_steps: int = 20) -> np.ndarray:
    """Group consecutive trigger indices separated by <= gap_steps (10 min) into episodes, returning episode starts."""
    if not len(idxs):
        return np.array([], dtype=int)
    keep = np.empty(len(idxs), dtype=bool)
    keep[0] = True
    keep[1:] = np.diff(idxs) > gap_steps
    return idxs[keep]


def classify_false_alarm(
    i: int,
    mode: np.ndarray,
    power_odu: np.ndarray,
    freq: np.ndarray,
) -> str:
    """Classify a non-defrost false-alarm episode at trigger index i into GPT's 5 regimes."""
    n = len(mode)
    # Look ahead [i, i+4) for immediate shutoff/mode change, and [i, i+30) (15 min) for restart
    w_m = mode[i : min(n, i + 5)]
    w_p = power_odu[i : min(n, i + 5)]
    w_p15 = power_odu[min(n, i + 5) : min(n, i + 35)]

    # Check if compressor drops off (< 0.2 kW) or mode enters 1/2
    drops_off = bool(np.any(w_p < 0.2)) or bool(np.any(np.isin(w_m, [1, 2])))
    if drops_off:
        restarts = bool(len(w_p15) and np.any(w_p15 > 0.5))
        return "compressor_cycling" if restarts else "normal_heating_shutoff"

    # Check standalone Mode 5 auxiliary activation
    if np.any(mode[max(0, i - 1) : min(n, i + 3)] == 5):
        return "standalone_mode5_aux"

    # Check compressor frequency shift during continuous heating
    wf = freq[max(0, i - 3) : min(n, i + 4)]
    fin_f = wf[np.isfinite(wf)]
    if len(fin_f) >= 2 and (float(fin_f.max() - fin_f.min()) >= 10.0):
        return "nondefrost_freq_step"

    return "cold_steady_heating"


def run_e05() -> None:
    print("=== Running E05 (Gate G3): Thermal-Transition Proxy, Negative Controls & Leakage Audit ===", flush=True)
    df, windows, _, audit = load_v1_primary()

    # ------------------------------------------------------------------
    # PART 1: Pre-cutoff aux > 1 kW ladder, V1 pre_kW overlap audit,
    #         and Season-1 vs Season-2 clock-drift check on Site 10 & Site 02
    # ------------------------------------------------------------------
    ladder_rows = []
    cutoffs_s = [0, -30, -60, -90, -120, -180]
    for c_s in cutoffs_s:
        idx_t = 120 + c_s // DT
        aux_at_c = windows[:, idx_t, 1]
        gt1 = aux_at_c > 1.0
        # Check V1 pre_kW reference end time: ref_end_s = -ref_age_s - 30 (since ref = slice(i-age-10, i-age) -> last sample is i-age-1)
        ref_last_s = -df["ref_age_s"].to_numpy() - DT
        pre_leaks = ref_last_s > c_s
        ladder_rows.append(dict(
            cutoff_s=c_s,
            aux_gt1_n=int(gt1.sum()),
            aux_gt1_pct=100.0 * float(gt1.mean()),
            v1_pre_kW_overlap_n=int(pre_leaks.sum()),
            v1_pre_kW_overlap_pct=100.0 * float(pre_leaks.mean()),
        ))
    lad_df = pd.DataFrame(ladder_rows)
    lad_df.to_csv(RES / "e05_cutoff_ladder_and_leakage.csv", index=False)
    print("\n--- E05 Part 1a: Exact Aux > 1 kW Ladder & V1 pre_kW Leakage Count ---")
    print(lad_df.round(2).to_string(index=False))

    # Season 1 vs Season 2 pre-label aux > 1 kW check for multi-season sites (testing clock-drift signature!)
    drift_aux_rows = []
    for site in sorted(SECOND_SEASON_SITES & set(PRIMARY_SITES)):
        for season in [1, 2]:
            ix = df[(df["site"] == site) & (df["season"] == season)].index.to_numpy()
            row = dict(site=site, season=season, n=len(ix))
            for c_s in [0, -30, -60, -90, -120]:
                idx_t = 120 + c_s // DT
                row[f"aux_gt1_at_{c_s}s_pct"] = 100.0 * float((windows[ix, idx_t, 1] > 1.0).mean())
            drift_aux_rows.append(row)
    da_df = pd.DataFrame(drift_aux_rows)
    da_df.to_csv(RES / "e05_season_drift_aux_check.csv", index=False)
    print("\n--- E05 Part 1b: Season 1 vs Season 2 Pre-Label Aux > 1 kW % (Clock-Drift Footprint!) ---")
    print(da_df.round(2).to_string(index=False))

    # ------------------------------------------------------------------
    # PART 2: Denominator reconciliation (409 non-Site-06 events) &
    #         Detector A (causal online) + Detector B (offline multi-channel)
    #         + Full-Season Non-Defrost Negative Control Scan
    # ------------------------------------------------------------------
    grid_configs = [
        # (name, d_min, k_sigma, s_max, confirm_m, gate_type)
        ("A_primary_m1",      3.0, 4.0, -0.05, 1, "mode"),
        ("A_primary_m2",      3.0, 4.0, -0.05, 2, "mode"),
        ("A_elec_only_m1",    3.0, 4.0, -0.05, 1, "elec"),
        ("A_elec_only_m2",    3.0, 4.0, -0.05, 2, "elec"),
        ("A_sensitive_2K_m1", 2.0, 3.0, -0.03, 1, "mode"),
        ("A_sensitive_2K_m2", 2.0, 3.0, -0.03, 2, "mode"),
        ("A_strict_5K_m1",    5.0, 6.0, -0.08, 1, "mode"),
        ("A_strict_5K_m2",    5.0, 6.0, -0.08, 2, "mode"),
    ]

    neg_ctrl_rows = []
    neg_regime_rows = []
    event_timing_rows = []
    audit_409_rows = []

    for site in RESPONSIVE_SITES:
        seasons = [1, 2] if site in SECOND_SEASON_SITES else [1]
        sub_site = df[df["site"] == site]

        for s in seasons:
            raw = load_season_combined(site, s)
            temp = raw["T_ref_outdoor_clg_out"].to_numpy()
            t_in = raw["T_ref_indoor_mid"].to_numpy()
            power_odu = raw["power_total"].to_numpy()
            mode = raw["operating_mode"].to_numpy()
            freq = raw["inverter_freq"].to_numpy()
            n_total = len(raw)

            B, D, S, sigma, gate_mode, gate_elec = compute_detector_a_signals(temp, power_odu, mode)
            excl = all_mode6_exclusion_mask(mode, pad_pre=20, pad_post=60)
            valid_nondef = (~excl) & np.isfinite(temp) & np.isfinite(power_odu) & np.isfinite(mode)
            valid_hours = float(valid_nondef.sum() * DT / 3600.0)
            active_heat_hours = float((valid_nondef & np.isin(mode, [3, 5])).sum() * DT / 3600.0)

            sub_ss = sub_site[sub_site["season"] == s]
            pos_arr = raw.index.get_indexer(sub_ss["start"])
            n_arr = (sub_ss["duration_s"].to_numpy() // DT).astype(int)
            idx_arr = sub_ss.index.to_numpy()

            # Precompute primary Detector A triggers for event alignment
            cfg_triggers = {}
            for cname, d_min, k_sig, s_max, cm, gtype in grid_configs:
                gate = gate_mode if gtype == "mode" else gate_elec
                first_m, conf_m = trigger_mask(D, S, sigma, gate, d_min, k_sig, s_max, cm)
                cfg_triggers[cname] = (first_m, conf_m)

                # Non-defrost negative control scan
                nd_hits = np.flatnonzero(conf_m & valid_nondef)
                nd_eps = cluster_episodes(nd_hits, gap_steps=20)
                reg_counts = {
                    "normal_heating_shutoff": 0,
                    "compressor_cycling": 0,
                    "standalone_mode5_aux": 0,
                    "nondefrost_freq_step": 0,
                    "cold_steady_heating": 0,
                }
                for ep_i in nd_eps:
                    rc = classify_false_alarm(int(ep_i), mode, power_odu, freq)
                    reg_counts[rc] += 1

                # Defrost event detection coverage in search window [t_L - 6 min (-12 steps), t_L + 3 min (+6 steps)]
                det_cnt = 0
                lead_vals = []
                for pos, n_ev_len in zip(pos_arr, n_arr):
                    w_first = first_m[pos - 12 : pos + min(n_ev_len, 6) + 1]
                    hits_ev = np.flatnonzero(w_first)
                    if len(hits_ev):
                        det_cnt += 1
                        lead_s = int((12 - hits_ev[0]) * DT)  # positive = t_T BEFORE t_L (Delta t_obs = t_L - t_T)
                        lead_vals.append(lead_s)

                neg_ctrl_rows.append(dict(
                    config=cname, site=site, season=s,
                    d_min=d_min, k_sigma=k_sig, confirm_m=cm, gate_type=gtype,
                    valid_nondef_hours=valid_hours,
                    active_heat_hours=active_heat_hours,
                    raw_false_triggers=int(len(nd_hits)),
                    false_alarm_episodes=int(len(nd_eps)),
                    fa_per_100h_total=100.0 * len(nd_eps) / valid_hours if valid_hours > 0 else np.nan,
                    fa_per_100h_heat=100.0 * len(nd_eps) / active_heat_hours if active_heat_hours > 0 else np.nan,
                    n_defrost_events=len(sub_ss),
                    defrost_detected_n=det_cnt,
                    defrost_coverage_pct=100.0 * det_cnt / len(sub_ss) if len(sub_ss) else np.nan,
                    med_delta_t_obs_s=float(np.median(lead_vals)) if lead_vals else np.nan,
                    **{f"fa_{k}": v for k, v in reg_counts.items()},
                ))

            # Per-event detailed Detector A (primary m=1 & m=2) + Detector B + 409-event audit
            first_m1, _ = cfg_triggers["A_primary_m1"]
            first_m2, conf_m2 = cfg_triggers["A_primary_m2"]

            for idx, pos, n_ev_len in zip(idx_arr, pos_arr, n_arr):
                row_ev = df.loc[idx]
                t_pre_w = temp[pos - 10 : pos - 4]  # [-5 min, -2 min)
                t_def_w = temp[pos - 4 : pos + n_ev_len + 2]
                t_pre_med = float(np.nanmedian(t_pre_w)) if np.isfinite(t_pre_w).any() else np.nan
                t_def_min = float(np.nanmin(t_def_w)) if np.isfinite(t_def_w).any() else np.nan
                total_drop = t_pre_med - t_def_min if (np.isfinite(t_pre_med) and np.isfinite(t_def_min)) else np.nan

                # Detector A primary m1 & m2 in [-12, +min(n, 6)]
                hi_off = min(n_ev_len, 6) + 1
                h1 = np.flatnonzero(first_m1[pos - 12 : pos + hi_off])
                h2 = np.flatnonzero(first_m2[pos - 12 : pos + hi_off])

                det_m1 = len(h1) > 0
                det_m2 = len(h2) > 0
                dt_obs_m1 = int((12 - h1[0]) * DT) if det_m1 else np.nan
                dt_obs_m2 = int((12 - h2[0]) * DT) if det_m2 else np.nan
                # Confirmation latency for m2 is +30 s later than first_m2
                dt_obs_m2_conf = (dt_obs_m2 - DT) if det_m2 else np.nan

                # Detector B multi-channel confirmation
                sustained_drop = bool(np.isfinite(total_drop) and total_drop >= 8.0)
                odu_sustained = bool(np.nanmedian(power_odu[pos : pos + n_ev_len]) > 0.3)
                # inverter_freq behavior around defrost
                f_pre = freq[pos - 10 : pos - 4]
                f_def = freq[pos : pos + n_ev_len]
                if not (np.isfinite(f_pre).any() and np.isfinite(f_def).any()):
                    freq_cat = "missing"
                else:
                    fp_m = float(np.nanmedian(f_pre))
                    fd_min = float(np.nanmin(f_def))
                    fd_med = float(np.nanmedian(f_def))
                    if fd_min < 5.0 and fp_m >= 15.0:
                        freq_cat = "brief_stop"
                    elif fd_med - fp_m >= 5.0:
                        freq_cat = "increase"
                    elif fd_med - fp_m <= -5.0:
                        freq_cat = "decrease"
                    else:
                        freq_cat = "stable"

                # Indoor refrigerant concordance (Sites 01 & 02)
                in_conc = np.nan
                if site in (1, 2):
                    tin_pre = np.nanmedian(t_in[pos - 10 : pos - 4])
                    tin_min = np.nanmin(t_in[pos : pos + n_ev_len + 1])
                    in_conc = bool((tin_pre - tin_min) >= 8.0)

                # Aux > 1 kW at t_T - 30 s and t_T - 60 s (using m1 proxy)
                aux_at_tT_m30 = np.nan
                aux_at_tT_m60 = np.nan
                if det_m1:
                    tT_rel_step = -int(dt_obs_m1 // DT)  # relative to pos (t_L)
                    w_idx_30 = 120 + tT_rel_step - 1
                    w_idx_60 = 120 + tT_rel_step - 2
                    if 0 <= w_idx_30 < 161:
                        aux_at_tT_m30 = bool(windows[idx, w_idx_30, 1] > 1.0)
                    if 0 <= w_idx_60 < 161:
                        aux_at_tT_m60 = bool(windows[idx, w_idx_60, 1] > 1.0)

                event_timing_rows.append(dict(
                    event_id=row_ev["event_id"], site=site, season=s,
                    duration_s=int(row_ev["duration_s"]),
                    outdoor_C=float(row_ev["outdoor_C"]),
                    pre_kW=float(row_ev["pre_kW"]),
                    del_def_kW=float(row_ev["del_def_kW"]),
                    aux_def_kW=float(row_ev["aux_def_kW"]),
                    t_out_pre_C=t_pre_med, t_out_min_C=t_def_min, total_drop_K=total_drop,
                    drop_ge_8K=sustained_drop,
                    det_m1=det_m1, dt_obs_m1_s=dt_obs_m1,
                    det_m2=det_m2, dt_obs_m2_s=dt_obs_m2, dt_obs_m2_conf_s=dt_obs_m2_conf,
                    det_B_confirmed=bool(det_m2 and sustained_drop and odu_sustained),
                    odu_sustained=odu_sustained,
                    freq_behavior=freq_cat,
                    indoor_ref_concordant=in_conc,
                    aux_gt1_at_tL_m30=bool(windows[idx, 119, 1] > 1.0),
                    aux_gt1_at_tT_m30=aux_at_tT_m30,
                    aux_gt1_at_tT_m60=aux_at_tT_m60,
                ))

    nc_df = pd.DataFrame(neg_ctrl_rows)
    nc_df.to_csv(RES / "e05_negative_control_by_site_season.csv", index=False)

    ev_t_df = pd.DataFrame(event_timing_rows)
    ev_t_df.to_csv(RES / "e05_event_timing_9sites.csv", index=False)

    # Aggregate negative-control summary across all 9 responsive sites per config
    agg_nc = nc_df.groupby(["config", "d_min", "k_sigma", "confirm_m", "gate_type"], as_index=False).agg(
        valid_nondef_hours=("valid_nondef_hours", "sum"),
        active_heat_hours=("active_heat_hours", "sum"),
        raw_false_triggers=("raw_false_triggers", "sum"),
        false_alarm_episodes=("false_alarm_episodes", "sum"),
        n_defrost_events=("n_defrost_events", "sum"),
        defrost_detected_n=("defrost_detected_n", "sum"),
        fa_normal_heating_shutoff=("fa_normal_heating_shutoff", "sum"),
        fa_compressor_cycling=("fa_compressor_cycling", "sum"),
        fa_standalone_mode5_aux=("fa_standalone_mode5_aux", "sum"),
        fa_nondefrost_freq_step=("fa_nondefrost_freq_step", "sum"),
        fa_cold_steady_heating=("fa_cold_steady_heating", "sum"),
    )
    agg_nc["fa_per_100h_total"] = 100.0 * agg_nc["false_alarm_episodes"] / agg_nc["valid_nondef_hours"]
    agg_nc["fa_per_100h_heat"] = 100.0 * agg_nc["false_alarm_episodes"] / agg_nc["active_heat_hours"]
    agg_nc["defrost_coverage_pct"] = 100.0 * agg_nc["defrost_detected_n"] / agg_nc["n_defrost_events"]
    agg_nc.to_csv(RES / "e05_negative_control_summary.csv", index=False)

    # Per-site summary for A_primary_m1 and A_primary_m2
    site_nc = nc_df[nc_df["config"].isin(["A_primary_m1", "A_primary_m2"])].groupby(["config", "site"], as_index=False).agg(
        valid_nondef_hours=("valid_nondef_hours", "sum"),
        active_heat_hours=("active_heat_hours", "sum"),
        false_alarm_episodes=("false_alarm_episodes", "sum"),
        n_defrost_events=("n_defrost_events", "sum"),
        defrost_detected_n=("defrost_detected_n", "sum"),
        fa_shutoff=("fa_normal_heating_shutoff", "sum"),
        fa_cycling=("fa_compressor_cycling", "sum"),
        fa_mode5=("fa_standalone_mode5_aux", "sum"),
        fa_freq=("fa_nondefrost_freq_step", "sum"),
        fa_steady=("fa_cold_steady_heating", "sum"),
    )
    site_nc["fa_per_100h_total"] = 100.0 * site_nc["false_alarm_episodes"] / site_nc["valid_nondef_hours"]
    site_nc["fa_per_100h_heat"] = 100.0 * site_nc["false_alarm_episodes"] / site_nc["active_heat_hours"]
    site_nc["defrost_coverage_pct"] = 100.0 * site_nc["defrost_detected_n"] / site_nc["n_defrost_events"]
    # Add median dt_obs and pre-tL rate per site
    for cfg_name, col_det, col_dt in [("A_primary_m1", "det_m1", "dt_obs_m1_s"), ("A_primary_m2", "det_m2", "dt_obs_m2_s")]:
        med_dt = ev_t_df[ev_t_df[col_det]].groupby("site")[col_dt].median()
        pct_pre = ev_t_df[ev_t_df[col_det]].groupby("site")[col_dt].apply(lambda x: 100.0 * (x > 0).mean())
        m_cfg = site_nc["config"] == cfg_name
        site_nc.loc[m_cfg, "med_dt_obs_s"] = site_nc.loc[m_cfg, "site"].map(med_dt)
        site_nc.loc[m_cfg, "pct_tT_before_tL"] = site_nc.loc[m_cfg, "site"].map(pct_pre)
    site_nc.to_csv(RES / "e05_detector_by_site.csv", index=False)

    # Audit the drop < 8 K events (reconciling the ~409 non-Site-06 events) + selection bias of det_m2 vs undet_m2
    bias_rows = []
    for label, mask_b in [
        ("drop_ge_8K", ev_t_df["drop_ge_8K"]),
        ("drop_lt_8K", ~ev_t_df["drop_ge_8K"]),
        ("det_m1_yes", ev_t_df["det_m1"]),
        ("det_m1_no", ~ev_t_df["det_m1"]),
        ("det_m2_yes", ev_t_df["det_m2"]),
        ("det_m2_no", ~ev_t_df["det_m2"]),
        ("det_B_yes", ev_t_df["det_B_confirmed"]),
        ("det_B_no", ~ev_t_df["det_B_confirmed"]),
    ]:
        g = ev_t_df[mask_b]
        bias_rows.append(dict(
            group=label, n=len(g), pct=100.0 * len(g) / len(ev_t_df),
            med_duration_s=float(g["duration_s"].median()) if len(g) else np.nan,
            med_outdoor_C=float(g["outdoor_C"].median()) if len(g) else np.nan,
            med_pre_kW=float(g["pre_kW"].median()) if len(g) else np.nan,
            med_del_def_kW=float(g["del_def_kW"].median()) if len(g) else np.nan,
            med_aux_def_kW=float(g["aux_def_kW"].median()) if len(g) else np.nan,
            med_t_out_pre_C=float(g["t_out_pre_C"].median()) if len(g) else np.nan,
            med_total_drop_K=float(g["total_drop_K"].median()) if len(g) else np.nan,
        ))
    bias_df = pd.DataFrame(bias_rows)
    bias_df.to_csv(RES / "e05_selection_bias_audit.csv", index=False)

    # Frequency behavior breakdown across sites
    freq_tab = pd.crosstab(ev_t_df["site"], ev_t_df["freq_behavior"], margins=True)
    freq_tab.to_csv(RES / "e05_detectorB_freq_behavior.csv")

    print("\n--- E05 Part 2a: Full-Season Non-Defrost Negative Control Summary (9 Responsive Sites) ---")
    print(agg_nc[["config", "valid_nondef_hours", "active_heat_hours", "false_alarm_episodes",
                  "fa_per_100h_total", "fa_per_100h_heat", "defrost_coverage_pct",
                  "fa_normal_heating_shutoff", "fa_compressor_cycling", "fa_standalone_mode5_aux",
                  "fa_nondefrost_freq_step", "fa_cold_steady_heating"]].round(2).to_string(index=False))

    print("\n--- E05 Part 2b: Per-Site Detector A (m=2) Coverage, Delta t_obs & False Alarms ---")
    print(site_nc[site_nc["config"] == "A_primary_m2"][
        ["site", "n_defrost_events", "defrost_coverage_pct", "med_dt_obs_s", "pct_tT_before_tL",
         "false_alarm_episodes", "fa_per_100h_total", "fa_per_100h_heat",
         "fa_shutoff", "fa_cycling", "fa_steady"]
    ].round(2).to_string(index=False))

    print("\n--- E05 Part 2c: Selection Bias Audit (Detected vs Undetected & drop < 8 K) ---")
    print(bias_df.round(2).to_string(index=False))

    print("\n--- E05 Part 2d: Detector B Inverter Frequency Behavior During Defrost ---")
    print(freq_tab.to_string())

    det_ok = ev_t_df[ev_t_df["det_m1"]]
    print("\n--- E05 Part 2e: Aux > 1 kW Before t_L vs Before t_T (Detected m1 Subset, n={}) ---".format(len(det_ok)))
    print(f"  t_L - 30 s: {100*det_ok['aux_gt1_at_tL_m30'].mean():.2f}% ({int(det_ok['aux_gt1_at_tL_m30'].sum())}/{len(det_ok)})")
    print(f"  t_T - 30 s: {100*det_ok['aux_gt1_at_tT_m30'].mean():.2f}% ({int(det_ok['aux_gt1_at_tT_m30'].sum())}/{len(det_ok)})")
    print(f"  t_T - 60 s: {100*det_ok['aux_gt1_at_tT_m60'].mean():.2f}% ({int(det_ok['aux_gt1_at_tT_m60'].sum())}/{len(det_ok)})")
    print(f"  Median Delta t_obs (t_L - t_T, m1): {det_ok['dt_obs_m1_s'].median():.1f} s | "
          f"P25–P75: {det_ok['dt_obs_m1_s'].quantile(0.25):.0f}–{det_ok['dt_obs_m1_s'].quantile(0.75):.0f} s | "
          f"t_T < t_L: {100*(det_ok['dt_obs_m1_s']>0).mean():.2f}%")
    det2 = ev_t_df[ev_t_df["det_m2"]]
    print(f"  Detector A (m=2, n={len(det2)}): median first-drop Delta t_obs = {det2['dt_obs_m2_s'].median():.1f} s | "
          f"median CONFIRMED Delta t_obs (incl. +30s latency) = {det2['dt_obs_m2_conf_s'].median():.1f} s | "
          f"confirmed BEFORE t_L: {100*(det2['dt_obs_m2_conf_s']>0).mean():.2f}%")


if __name__ == "__main__":
    run_e05()
