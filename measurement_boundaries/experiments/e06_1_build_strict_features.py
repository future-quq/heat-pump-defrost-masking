"""Phase 1 — E06.1: Strictly Target-Isolated, Zero-Overlap Feature Pipeline.

Resolves all 6 blocking issues identified in Co-PI audit of E06:
1. Strict target-window isolation: every strict prediction cutoff satisfies
   c_pos <= target_start_pos - 1 (and for A2/A3, lead_s >= 0 so c_pos <= t_L - 30 s
   AND c_pos <= t_T - 30 s; 0 target-window overlaps across all strict cohorts).
2. Separate valid cohorts & separate 3-seed matched-random placebos for
   elec_m1_first (A23_first) and elec_m1_strongest (A23_strong), drawn strictly
   from non-overlapping (lead_s >= 0) within-(site, season) pools.
3. Zero full-winter standby power leakage: removes standby_kW completely from
   features and uses unsubtracted indoor net power strip_proxy = max(0, p_in - p_fan)
   (matching V1 Sprint 3 s3_strict.py).
4. Experiment B dual heating-deficit references: G_T^(L) (fixed pre-label b_L)
   AND G_T^(T) (strictly pre-t_T steady baseline b_T with ref_last_pos < t_T_pos).
5. Experiment C separated into C1 (shifted indoor inputs, fixed unshifted target)
   and C2 (jointly shifted indoor inputs and indoor target), isolated from strict
   pre-label rankings.
6. Explicit per-event raw-source index ledger (hist_first_pos, hist_last_pos,
   ref_last_pos, target_start_pos) + multi-site, two-season future-randomization
   invariance proof.

Preserves V1, Phase 0, Phase 0.5, and original E06 outputs untouched.
Writes tables to HeatPumpDefrost_V2/results_p1_e06_1/ and compact arrays to
%LOCALAPPDATA%/HeatPumpDefrost/v2_features_e06_1/.
"""
from __future__ import annotations
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

_extra_lib = Path(os.environ["LOCALAPPDATA"]) / "A4-research" / "lib"
if _extra_lib.exists() and str(_extra_lib) not in sys.path:
    sys.path.insert(0, str(_extra_lib))
from CoolProp.HumidAirProp import HAPropsSI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.v2_io import (
    V2_ROOT, LOCAL_BASE, PRIMARY_SITES, SECOND_SEASON_SITES, DT,
    load_v1_primary, load_season_combined,
)

SPEC = {
    1: (380, 15, 3, 58.5), 2: (666, 20, 4, 48.0), 4: (499, 15, 3, 46.5),
    5: (1648, 20, 4, 34.8), 6: (2002, 15, 1, 46.0), 7: (1876, 20, 4, 46.0),
    8: (2487, 20, 3, 47.0), 10: (3570, 10, 2, 34.8), 11: (1843, 20, 2, 45.0),
    12: (1843, 9, np.nan, 47.5),
}

OUT_RES = V2_ROOT / "results_p1_e06_1"
OUT_RES.mkdir(parents=True, exist_ok=True)
FEAT_DIR = LOCAL_BASE / "v2_features_e06_1"
FEAT_DIR.mkdir(parents=True, exist_ok=True)

TRAIL_CHANNELS = ["sens", "fan", "system", "odu", "dry", "rh", "indoor", "strip_proxy"]
TRAIL_WINDOWS = (4, 20, 120)

# Strictly causal, zero-standby, V1-Sprint-3-faithful 66-feature schema
FEATURE_NAMES = (
    [
        "pre_kW", "ref_age_s", "p_odu_ref_kW",
        "outdoor_C", "rh_fraction", "dew_C", "dew_spread_K", "humidity_ratio_kgkg",
        "heat_60_s", "since_prev_mode6_s", "heat_since_prev_mode6_s",
        "rated_aux_kW", "stages", "pressure_Pa",
        "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    ]
    + [f"{ch}_{stat}{n}" for ch in TRAIL_CHANNELS for n in TRAIL_WINDOWS for stat in ("avg", "sd")]
)

RAND_SEEDS = (2026061, 2026062, 2026063)


def steady_causal(q_hist: np.ndarray, m_hist: np.ndarray) -> tuple[float, int] | None:
    """Exact V1 steady() searching strictly inside trailing 70 samples ending at c_pos."""
    if len(q_hist) < 70:
        return None
    v = np.lib.stride_tricks.sliding_window_view(q_hist[-70:], 10)
    u = np.lib.stride_tricks.sliding_window_view(m_hist[-70:], 10)
    mask = (u == 3).all(axis=1) & (v > 0).all(axis=1) & (v.std(axis=1) <= 0.15 * v.mean(axis=1))
    ok = np.flatnonzero(mask)
    if not len(ok):
        return None
    return float(np.median(v[ok[-1]])), int(60 - ok[-1])


def humid_air_props(temp_c: float, rh: float, pressure_pa: float) -> tuple[float, float, float]:
    rh_c = float(np.clip(rh, 0.005, 0.999))
    args = ("T", float(temp_c) + 273.15, "P", float(pressure_pa), "R", rh_c)
    dew = float(HAPropsSI("D", *args)) - 273.15
    w = float(HAPropsSI("W", *args))
    return dew, float(temp_c) - dew, w


def build_causal_prev_mode6_end(mode: np.ndarray) -> np.ndarray:
    """For every index i, return the latest k < i where a mode==6 run exited (strictly causal <= i)."""
    n = len(mode)
    out = np.full(n, -1, dtype=np.int32)
    last_exit = -1
    for i in range(1, n):
        if i >= 2 and mode[i - 2] == 6 and mode[i - 1] != 6:
            last_exit = i - 1
        out[i] = last_exit
    return out


def prepare_causal_season_arrays(raw: pd.DataFrame, indoor_shift_steps: int = 0) -> dict[str, np.ndarray]:
    """Build strictly causal 1D float64 arrays with ZERO standby calibration dependency.

    strip_proxy = max(0, power_indoor_total - power_blower) matches V1 Sprint 3 s3_strict.py.
    """
    q = raw["capacity_sens"].to_numpy(dtype=np.float64) / 1000.0
    p_in = raw["power_indoor_total"].to_numpy(dtype=np.float64)
    p_fan = raw["power_blower"].to_numpy(dtype=np.float64)
    strip = np.maximum(0.0, p_in - p_fan)
    p_odu = raw["power_total"].to_numpy(dtype=np.float64)
    p_sys = raw["power_system_tot"].to_numpy(dtype=np.float64)
    oa = raw["DB_outdoor"].to_numpy(dtype=np.float64)
    rh = raw["RH_outdoor"].to_numpy(dtype=np.float64)
    mode = raw["operating_mode"].to_numpy(dtype=np.float64)

    if indoor_shift_steps != 0:
        def shift_arr(a: np.ndarray, k: int) -> np.ndarray:
            res = np.full_like(a, np.nan)
            if k > 0:
                res[k:] = a[:-k]
            else:
                res[:k] = a[-k:]
            return res
        q = shift_arr(q, indoor_shift_steps)
        p_in = shift_arr(p_in, indoor_shift_steps)
        p_fan = shift_arr(p_fan, indoor_shift_steps)
        strip = np.maximum(0.0, p_in - p_fan)
        p_sys = p_odu + p_in

    return dict(
        sens=q, fan=p_fan, system=p_sys, odu=p_odu,
        dry=oa, rh=rh, indoor=p_in, strip_proxy=strip, mode=mode,
    )


def extract_single_event(
    arrays: dict[str, np.ndarray],
    timestamps: pd.DatetimeIndex,
    c_pos: int,
    site: int,
    prev_m6_end_arr: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, int, str]:
    """Strictly causal feature extraction reading ONLY raw indices <= c_pos (inclusive).

    Returns (feat_66, prior_strip_120, ref_last_pos, reason).
    """
    if c_pos < 119 or c_pos >= len(timestamps):
        return None, None, -1, "out_of_season_bounds"

    sl = slice(c_pos - 119, c_pos + 1)
    q = arrays["sens"][sl]
    fan = arrays["fan"][sl]
    sys_p = arrays["system"][sl]
    odu = arrays["odu"][sl]
    oa = arrays["dry"][sl]
    rh = arrays["rh"][sl]
    p_in = arrays["indoor"][sl]
    strip = arrays["strip_proxy"][sl]
    m = arrays["mode"][sl]

    mat8 = np.column_stack([q, fan, sys_p, odu, oa, rh, p_in, strip])
    if not (np.isfinite(mat8).all() and np.isfinite(m).all()):
        return None, None, -1, "missing_history_120"

    if (not np.isin(m, [1, 2, 3, 4, 5, 6]).all()) or (sys_p < 0).any() or (fan < 0).any() or (p_in < 0).any() or (np.abs(q) > 60).any():
        return None, None, -1, "invalid_history_signal"

    st = steady_causal(q, m)
    if st is None:
        return None, None, -1, "no_stable_pre_ref"
    pre_kW, age_steps = st
    if pre_kW < 0.1:
        return None, None, -1, "near_zero_pre_ref"

    # Reference slice inside the 120-step window: last index inside window is (119 - age_steps)
    ref_sl = slice(110 - age_steps, 120 - age_steps)
    ref_last_pos = int(c_pos - age_steps)  # exact raw grid index of last steady-reference sample
    assert ref_last_pos <= c_pos
    p_odu_ref = float(np.median(odu[ref_sl]))

    height_ft, rated_aux, stages, _ = SPEC[site]
    pressure = 101325.0 * (1.0 - 2.25577e-5 * height_ft * 0.3048) ** 5.25588
    oa_med = float(np.median(oa))
    rh_med = float(np.median(rh))
    dew_c, dew_spread, w_kgkg = humid_air_props(oa_med, rh_med, pressure)

    last_m6_idx = int(prev_m6_end_arr[c_pos])
    if last_m6_idx >= 0 and np.isfinite(arrays["mode"][last_m6_idx : c_pos + 1]).all():
        since_prev = float((c_pos - last_m6_idx) * DT)
        heat_since = float(np.isin(arrays["mode"][last_m6_idx : c_pos + 1], [3, 5]).sum() * DT)
    else:
        since_prev = -1.0
        heat_since = -1.0

    ts = timestamps[c_pos]
    hour = ts.hour + ts.minute / 60.0 + ts.second / 3600.0
    doy = float(ts.dayofyear)

    base_feats = [
        pre_kW,
        float(age_steps * DT),
        p_odu_ref,
        oa_med,
        rh_med,
        dew_c,
        dew_spread,
        w_kgkg,
        float(np.isin(m, [3, 5]).sum() * DT),
        since_prev,
        heat_since,
        float(rated_aux),
        float(stages) if np.isfinite(stages) else -1.0,
        pressure,
        float(np.sin(2.0 * np.pi * hour / 24.0)),
        float(np.cos(2.0 * np.pi * hour / 24.0)),
        float(np.sin(2.0 * np.pi * doy / 365.25)),
        float(np.cos(2.0 * np.pi * doy / 365.25)),
    ]
    trail_feats = []
    for j in range(8):
        col = mat8[:, j]
        for nw in TRAIL_WINDOWS:
            seg = col[-nw:]
            trail_feats.append(float(seg.mean()))
            trail_feats.append(float(seg.std()))

    feat = np.array(base_feats + trail_feats, dtype=np.float64)
    return feat, strip.copy(), ref_last_pos, "ok"


def verify_multi_site_two_season_randomization(df: pd.DataFrame) -> pd.DataFrame:
    """Corrupt ALL raw DataFrame columns strictly after c_pos across ALL 10 sites
    and BOTH seasons, re-run upstream prepare_causal_season_arrays + causal prev_m6
    + feature extraction, and verify bit-for-bit invariance.
    """
    print("=== E06.1 Multi-Site, Two-Season Upstream + Feature Future-Randomization Test ===", flush=True)
    rng = np.random.default_rng(20260611)
    checks = []
    for site in PRIMARY_SITES:
        seasons = [1, 2] if site in SECOND_SEASON_SITES else [1]
        for s in seasons:
            raw = load_season_combined(site, s)
            sub = df[(df["site"] == site) & (df["season"] == s)]
            # Sample 3 spread-out events (early, mid, late winter) per site-season
            pick_locs = sorted(set([0, len(sub) // 2, len(sub) - 1]))
            arr0 = prepare_causal_season_arrays(raw, indoor_shift_steps=0)
            prev0 = build_causal_prev_mode6_end(arr0["mode"])
            for pl in pick_locs:
                row = sub.iloc[pl]
                pos = raw.index.get_loc(row["start"])
                for cname, c_pos in [("tL_m30", pos - 1), ("tL_m180", pos - 6)]:
                    f0, p0, rl0, r0 = extract_single_event(arr0, raw.index, c_pos, site, prev0)
                    # Corrupt EVERY raw DataFrame column strictly after c_pos and re-run ENTIRE upstream pipeline!
                    raw_mut = raw.copy()
                    tail = len(raw_mut) - (c_pos + 1)
                    for col in ["capacity_sens", "power_indoor_total", "power_blower",
                                "power_total", "power_system_tot", "DB_outdoor", "RH_outdoor"]:
                        raw_mut.iloc[c_pos + 1 :, raw_mut.columns.get_loc(col)] = rng.normal(0.0, 1e4, size=tail)
                    raw_mut.iloc[c_pos + 1 :, raw_mut.columns.get_loc("operating_mode")] = rng.integers(0, 8, size=tail).astype(float)
                    arr1 = prepare_causal_season_arrays(raw_mut, indoor_shift_steps=0)
                    prev1 = build_causal_prev_mode6_end(arr1["mode"])
                    f1, p1, rl1, r1 = extract_single_event(arr1, raw_mut.index, c_pos, site, prev1)
                    ok = (
                        (r0 == r1) and (rl0 == rl1)
                        and ((f0 is None and f1 is None) or (f0 is not None and f1 is not None and np.array_equal(f0, f1, equal_nan=True)))
                        and ((p0 is None and p1 is None) or (p0 is not None and p1 is not None and np.array_equal(p0, p1, equal_nan=True)))
                    )
                    assert ok, f"UPSTREAM/FEATURE LEAKAGE at site={site} s={s} ev={row['event_id']} {cname}"
                    checks.append(dict(site=site, season=s, event_id=row["event_id"], cutoff=cname, reason=r0, exact_match=ok))
    chk_df = pd.DataFrame(checks)
    chk_df.to_csv(OUT_RES / "e06_1_future_randomization_test.csv", index=False)
    print(f"PASSED {len(chk_df)}/{len(chk_df)} full upstream+feature randomization checks across all 10 sites & 2 seasons!")
    return chk_df


def run_e06_1() -> None:
    t0 = time.time()
    print("=== Running E06.1: Zero-Overlap Strict Feature Reconstruction (All 6 Fixes) ===", flush=True)
    df, _, _, _ = load_v1_primary()
    n_ev = len(df)
    n_f = len(FEATURE_NAMES)

    # Load Phase 0.5 E05b mode-free leads (elec_m1_first & elec_m1_strongest)
    mt_df = pd.read_csv(V2_ROOT / "results_p05/e05b_multitrigger_events.csv")
    lead_first_map = dict(zip(mt_df["event_id"], mt_df["elec_m1_first_lead_s"]))
    lead_strong_map = dict(zip(mt_df["event_id"], mt_df["elec_m1_strongest_lead_s"]))

    # Build SEPARATE non-overlapping (lead_s >= 0) 3-seed matched-random placebo maps
    # for FIRST and STRONGEST detectors, strictly within each (site, season)!
    rand_first_maps = {sd: {} for sd in RAND_SEEDS}
    rand_strong_maps = {sd: {} for sd in RAND_SEEDS}
    for sd in RAND_SEEDS:
        rng_f = np.random.default_rng(sd)
        rng_s = np.random.default_rng(sd + 1000)
        for (site, season), g in mt_df.groupby(["site", "season"]):
            valid_f = g.loc[g["elec_m1_first_lead_s"] >= 0, "elec_m1_first_lead_s"].to_numpy()
            valid_s = g.loc[g["elec_m1_strongest_lead_s"] >= 0, "elec_m1_strongest_lead_s"].to_numpy()
            if len(valid_f):
                draws_f = rng_f.choice(valid_f, size=len(g), replace=True)
                for eid, dl in zip(g["event_id"], draws_f):
                    assert dl >= 0
                    rand_first_maps[sd][eid] = float(dl)
            if len(valid_s):
                draws_s = rng_s.choice(valid_s, size=len(g), replace=True)
                for eid, dl in zip(g["event_id"], draws_s):
                    assert dl >= 0
                    rand_strong_maps[sd][eid] = float(dl)

    # Full upstream + feature randomization proof across all 10 sites and both seasons
    verify_multi_site_two_season_randomization(df)

    # Cutoff list:
    # - Fixed A1: tL_m30..tL_m180 (STRICT), plus tL_0 (SENSITIVITY_TARGET_INCLUSIVE)
    # - A2/B: tT_first_m30/m60, tT_strong_m30/m60 (STRICT: lead >= 0 ONLY -> c <= t_L-30 AND c <= t_T-30)
    # - A3: 3 seeds of tRand_first_s{i}_m30/m60 and tRand_strong_s{i}_m30/m60 (STRICT: lead >= 0 ONLY)
    fixed_strict = ["tL_m30", "tL_m60", "tL_m90", "tL_m120", "tL_m180"]
    all_ab_cutoffs = (
        ["tL_0"] + fixed_strict
        + ["tT_first_m30", "tT_first_m60", "tT_strong_m30", "tT_strong_m60"]
        + [f"tRand_first_s{i}_m{off}" for i in range(3) for off in (30, 60)]
        + [f"tRand_strong_s{i}_m{off}" for i in range(3) for off in (30, 60)]
    )
    # Store 120-step prior_strip only for primary cutoffs needed by PG-Decomp (saves disk & memory)
    prior_cutoffs = set(
        ["tL_0"] + fixed_strict
        + ["tT_first_m30", "tT_first_m60", "tT_strong_m30", "tT_strong_m60"]
        + [f"tRand_first_s{i}_m{off}" for i in range(3) for off in (30, 60)]
        + [f"tRand_strong_s{i}_m{off}" for i in range(3) for off in (30, 60)]
    )

    feat_mats = {c: np.full((n_ev, n_f), np.nan, dtype=np.float32) for c in all_ab_cutoffs}
    prior_mats = {c: np.full((n_ev, 120), np.nan, dtype=np.float32) for c in prior_cutoffs}
    reason_mats = {c: np.full(n_ev, "", dtype=object) for c in all_ab_cutoffs}
    cpos_mats = {c: np.full(n_ev, -1, dtype=np.int32) for c in all_ab_cutoffs}
    reflast_mats = {c: np.full(n_ev, -1, dtype=np.int32) for c in all_ab_cutoffs}

    # Target trajectories (20 steps = 10 min) for PG-Decomp supervision & exact target accounting
    # Fixed target starting at t_L (pos): q_L, fan_L, strip_L
    q_L_traj = np.full((n_ev, 20), np.nan, dtype=np.float32)
    fan_L_traj = np.full((n_ev, 20), np.nan, dtype=np.float32)
    strip_L_traj = np.full((n_ev, 20), np.nan, dtype=np.float32)
    # Re-aligned target starting at t_T (first & strong):
    q_Tf_traj = np.full((n_ev, 20), np.nan, dtype=np.float32)
    fan_Tf_traj = np.full((n_ev, 20), np.nan, dtype=np.float32)
    strip_Tf_traj = np.full((n_ev, 20), np.nan, dtype=np.float32)
    q_Ts_traj = np.full((n_ev, 20), np.nan, dtype=np.float32)
    fan_Ts_traj = np.full((n_ev, 20), np.nan, dtype=np.float32)
    strip_Ts_traj = np.full((n_ev, 20), np.nan, dtype=np.float32)

    # Experiment C (C1 fixed target vs C2 shifted target) at nominal t_L - 30 s
    shift_list_s = [-90, -60, -30, 30, 60, 90]
    expC_feats = {sh: np.full((n_ev, n_f), np.nan, dtype=np.float32) for sh in shift_list_s}
    expC_priors = {sh: np.full((n_ev, 120), np.nan, dtype=np.float32) for sh in shift_list_s}
    expC_reasons = {sh: np.full(n_ev, "", dtype=object) for sh in shift_list_s}
    expC_Y_C2 = {sh: np.full(n_ev, np.nan, dtype=np.float64) for sh in shift_list_s}
    expC_G_C2 = {sh: np.full(n_ev, np.nan, dtype=np.float64) for sh in shift_list_s}
    expC_q_C2 = {sh: np.full((n_ev, 20), np.nan, dtype=np.float32) for sh in shift_list_s}
    expC_fan_C2 = {sh: np.full((n_ev, 20), np.nan, dtype=np.float32) for sh in shift_list_s}
    expC_strip_C2 = {sh: np.full((n_ev, 20), np.nan, dtype=np.float32) for sh in shift_list_s}

    # Event-level target & source-index ledger
    tL_pos_arr = np.full(n_ev, -1, dtype=np.int32)
    tTf_pos_arr = np.full(n_ev, -1, dtype=np.int32)
    tTs_pos_arr = np.full(n_ev, -1, dtype=np.int32)

    targets = pd.DataFrame(dict(
        event_id=df["event_id"], site=df["site"], season=df["season"], start=df["start"],
        Y_L_kJ=df["del10_kJ"], G_L_kJ=df["deficit_kJ"], b_L_kW=df["pre_kW"],
        lead_first_s=np.nan, lead_strong_s=np.nan,
        Y_Tf_kJ=np.nan, G_Tf_bL_kJ=np.nan, G_Tf_bT_kJ=np.nan, b_Tf_kW=np.nan,
        Y_Ts_kJ=np.nan, G_Ts_bL_kJ=np.nan, G_Ts_bT_kJ=np.nan, b_Ts_kW=np.nan,
    ))

    for site in PRIMARY_SITES:
        seasons = [1, 2] if site in SECOND_SEASON_SITES else [1]
        for s in seasons:
            raw = load_season_combined(site, s)
            arr0 = prepare_causal_season_arrays(raw, indoor_shift_steps=0)
            prev0 = build_causal_prev_mode6_end(arr0["mode"])
            arr_shifted = {sh: prepare_causal_season_arrays(raw, indoor_shift_steps=sh // DT) for sh in shift_list_s}

            sub = df[(df["site"] == site) & (df["season"] == s)]
            pos_arr = raw.index.get_indexer(sub["start"])
            idx_arr = sub.index.to_numpy()
            eids = sub["event_id"].to_numpy()

            for idx, pos, eid in zip(idx_arr, pos_arr, eids):
                tL_pos_arr[idx] = int(pos)
                # Fixed target trajectories at [pos, pos + 20)
                q_L_traj[idx] = arr0["sens"][pos : pos + 20]
                fan_L_traj[idx] = arr0["fan"][pos : pos + 20]
                strip_L_traj[idx] = arr0["strip_proxy"][pos : pos + 20]

                c_map: dict[str, int] = {
                    "tL_0": pos,
                    "tL_m30": pos - 1,
                    "tL_m60": pos - 2,
                    "tL_m90": pos - 3,
                    "tL_m120": pos - 4,
                    "tL_m180": pos - 6,
                }

                lf = lead_first_map.get(eid, np.nan)
                ls = lead_strong_map.get(eid, np.nan)
                targets.loc[idx, "lead_first_s"] = lf
                targets.loc[idx, "lead_strong_s"] = ls

                if site == 6:
                    for tc in all_ab_cutoffs:
                        if tc not in c_map:
                            reason_mats[tc][idx] = "site06_no_outdoor_ref"
                else:
                    # FIRST detector: STRICT requirement lead >= 0 (no post-label overlap!)
                    if np.isfinite(lf) and lf >= 0:
                        tTf_pos = pos - int(lf // DT)
                        assert tTf_pos <= pos
                        tTf_pos_arr[idx] = int(tTf_pos)
                        c_map["tT_first_m30"] = tTf_pos - 1
                        c_map["tT_first_m60"] = tTf_pos - 2
                        if tTf_pos >= 0 and tTf_pos + 20 <= len(raw):
                            qt = arr0["sens"][tTf_pos : tTf_pos + 20]
                            ft = arr0["fan"][tTf_pos : tTf_pos + 20]
                            st = arr0["strip_proxy"][tTf_pos : tTf_pos + 20]
                            if np.isfinite(qt).all() and np.isfinite(ft).all() and np.isfinite(st).all():
                                q_Tf_traj[idx], fan_Tf_traj[idx], strip_Tf_traj[idx] = qt, ft, st
                                targets.loc[idx, "Y_Tf_kJ"] = float(np.sum(qt) * DT)
                                targets.loc[idx, "G_Tf_bL_kJ"] = float(np.sum(np.maximum(0.0, df.loc[idx, "pre_kW"] - qt)) * DT)
                    else:
                        rsn_f = "post_label_tT_excluded" if (np.isfinite(lf) and lf < 0) else "no_tT_detected"
                        reason_mats["tT_first_m30"][idx] = rsn_f
                        reason_mats["tT_first_m60"][idx] = rsn_f

                    # STRONGEST detector: STRICT requirement lead >= 0
                    if np.isfinite(ls) and ls >= 0:
                        tTs_pos = pos - int(ls // DT)
                        assert tTs_pos <= pos
                        tTs_pos_arr[idx] = int(tTs_pos)
                        c_map["tT_strong_m30"] = tTs_pos - 1
                        c_map["tT_strong_m60"] = tTs_pos - 2
                        if tTs_pos >= 0 and tTs_pos + 20 <= len(raw):
                            qt = arr0["sens"][tTs_pos : tTs_pos + 20]
                            ft = arr0["fan"][tTs_pos : tTs_pos + 20]
                            st = arr0["strip_proxy"][tTs_pos : tTs_pos + 20]
                            if np.isfinite(qt).all() and np.isfinite(ft).all() and np.isfinite(st).all():
                                q_Ts_traj[idx], fan_Ts_traj[idx], strip_Ts_traj[idx] = qt, ft, st
                                targets.loc[idx, "Y_Ts_kJ"] = float(np.sum(qt) * DT)
                                targets.loc[idx, "G_Ts_bL_kJ"] = float(np.sum(np.maximum(0.0, df.loc[idx, "pre_kW"] - qt)) * DT)
                    else:
                        rsn_s = "post_label_tT_excluded" if (np.isfinite(ls) and ls < 0) else "no_tT_detected"
                        reason_mats["tT_strong_m30"][idx] = rsn_s
                        reason_mats["tT_strong_m60"][idx] = rsn_s

                    # 3-seed matched random placebos (drawn strictly from lead >= 0 pools!)
                    for si, sd in enumerate(RAND_SEEDS):
                        rf = rand_first_maps[sd].get(eid, np.nan)
                        rs = rand_strong_maps[sd].get(eid, np.nan)
                        if np.isfinite(rf):
                            tR = pos - int(rf // DT)
                            assert tR <= pos
                            c_map[f"tRand_first_s{si}_m30"] = tR - 1
                            c_map[f"tRand_first_s{si}_m60"] = tR - 2
                        else:
                            reason_mats[f"tRand_first_s{si}_m30"][idx] = "no_rand_pool"
                            reason_mats[f"tRand_first_s{si}_m60"][idx] = "no_rand_pool"
                        if np.isfinite(rs):
                            tRs = pos - int(rs // DT)
                            assert tRs <= pos
                            c_map[f"tRand_strong_s{si}_m30"] = tRs - 1
                            c_map[f"tRand_strong_s{si}_m60"] = tRs - 2
                        else:
                            reason_mats[f"tRand_strong_s{si}_m30"][idx] = "no_rand_pool"
                            reason_mats[f"tRand_strong_s{si}_m60"][idx] = "no_rand_pool"

                for cname, c_pos in c_map.items():
                    fvec, pstrip, rlast, rsn = extract_single_event(arr0, raw.index, c_pos, site, prev0)
                    reason_mats[cname][idx] = rsn
                    cpos_mats[cname][idx] = int(c_pos)
                    reflast_mats[cname][idx] = int(rlast)
                    if fvec is not None:
                        feat_mats[cname][idx] = fvec.astype(np.float32)
                        prior_mats[cname][idx] = pstrip.astype(np.float32)

                # Fill strictly pre-t_T baseline b_T and dual deficit G_T^(T) for Experiment B
                if reason_mats["tT_first_m30"][idx] == "ok" and np.isfinite(targets.loc[idx, "Y_Tf_kJ"]):
                    b_tf = float(feat_mats["tT_first_m30"][idx, 0])
                    assert reflast_mats["tT_first_m30"][idx] < tTf_pos_arr[idx]
                    targets.loc[idx, "b_Tf_kW"] = b_tf
                    targets.loc[idx, "G_Tf_bT_kJ"] = float(np.sum(np.maximum(0.0, b_tf - q_Tf_traj[idx])) * DT)
                if reason_mats["tT_strong_m30"][idx] == "ok" and np.isfinite(targets.loc[idx, "Y_Ts_kJ"]):
                    b_ts = float(feat_mats["tT_strong_m30"][idx, 0])
                    assert reflast_mats["tT_strong_m30"][idx] < tTs_pos_arr[idx]
                    targets.loc[idx, "b_Ts_kW"] = b_ts
                    targets.loc[idx, "G_Ts_bT_kJ"] = float(np.sum(np.maximum(0.0, b_ts - q_Ts_traj[idx])) * DT)

                # Experiment C: shifted indoor channels at nominal t_L - 30 s (pos - 1)
                for sh in shift_list_s:
                    ash = arr_shifted[sh]
                    fvec, pstrip, _, rsn = extract_single_event(ash, raw.index, pos - 1, site, prev0)
                    expC_reasons[sh][idx] = rsn
                    if fvec is not None:
                        expC_feats[sh][idx] = fvec.astype(np.float32)
                        expC_priors[sh][idx] = pstrip.astype(np.float32)
                    if pos + 20 <= len(raw):
                        qs = ash["sens"][pos : pos + 20]
                        fs = ash["fan"][pos : pos + 20]
                        ss = ash["strip_proxy"][pos : pos + 20]
                        if np.isfinite(qs).all() and np.isfinite(fs).all() and np.isfinite(ss).all():
                            expC_q_C2[sh][idx], expC_fan_C2[sh][idx], expC_strip_C2[sh][idx] = qs, fs, ss
                            expC_Y_C2[sh][idx] = float(np.sum(qs) * DT)
                            # C2 deficit relative to shifted baseline if valid
                            if fvec is not None:
                                expC_G_C2[sh][idx] = float(np.sum(np.maximum(0.0, float(fvec[0]) - qs)) * DT)

        print(f"  Site {site:02d} built ({time.time() - t0:.1f} s)", flush=True)

    # ------------------------------------------------------------------
    # EXHAUSTIVE ZERO-OVERLAP AUDIT ON EVERY STRICT CUTOFF
    # ------------------------------------------------------------------
    overlap_rows = []
    for c in all_ab_cutoffs:
        ok = (reason_mats[c] == "ok")
        is_strict = (c != "tL_0")
        # Check overlap against Y_L (target_start = tL_pos_arr)
        ov_L = int(np.sum(ok & (cpos_mats[c] >= tL_pos_arr)))
        ov_ref_L = int(np.sum(ok & (reflast_mats[c] >= tL_pos_arr)))
        # For tT cutoffs, ALSO check overlap against Y_T (target_start = tTf_pos or tTs_pos)
        if c.startswith("tT_first"):
            ov_T = int(np.sum(ok & (cpos_mats[c] >= tTf_pos_arr)))
            ov_ref_T = int(np.sum(ok & (reflast_mats[c] >= tTf_pos_arr)))
        elif c.startswith("tT_strong"):
            ov_T = int(np.sum(ok & (cpos_mats[c] >= tTs_pos_arr)))
            ov_ref_T = int(np.sum(ok & (reflast_mats[c] >= tTs_pos_arr)))
        else:
            ov_T = 0
            ov_ref_T = 0
        if is_strict:
            assert ov_L == 0 and ov_ref_L == 0 and ov_T == 0 and ov_ref_T == 0, (
                f"TARGET OVERLAP DETECTED in strict cutoff {c}: ov_L={ov_L}, ov_ref_L={ov_ref_L}, ov_T={ov_T}, ov_ref_T={ov_ref_T}"
            )
        overlap_rows.append(dict(
            cutoff=c, strict_pre_target=is_strict, ok_n=int(ok.sum()),
            overlap_YL_n=ov_L, overlap_ref_YL_n=ov_ref_L,
            overlap_YT_n=ov_T, overlap_ref_YT_n=ov_ref_T,
        ))
    ov_df = pd.DataFrame(overlap_rows)
    ov_df.to_csv(OUT_RES / "e06_1_zero_overlap_audit.csv", index=False)

    # Common evaluation cohorts (strictly ZERO overlap!)
    in_A1_strict = np.ones(n_ev, dtype=bool)
    for c in fixed_strict:
        in_A1_strict &= (reason_mats[c] == "ok")
    in_A1_with_tL0 = in_A1_strict & (reason_mats["tL_0"] == "ok")

    in_A23_first = in_A1_strict.copy()
    for c in ["tT_first_m30", "tT_first_m60"] + [f"tRand_first_s{i}_m{off}" for i in range(3) for off in (30, 60)]:
        in_A23_first &= (reason_mats[c] == "ok")
    in_A23_first &= targets["G_Tf_bT_kJ"].notna().to_numpy()

    in_A23_strong = in_A1_strict.copy()
    for c in ["tT_strong_m30", "tT_strong_m60"] + [f"tRand_strong_s{i}_m{off}" for i in range(3) for off in (30, 60)]:
        in_A23_strong &= (reason_mats[c] == "ok")
    in_A23_strong &= targets["G_Ts_bT_kJ"].notna().to_numpy()

    in_C = (reason_mats["tL_m30"] == "ok").copy()
    for sh in shift_list_s:
        in_C &= (expC_reasons[sh] == "ok") & np.isfinite(expC_Y_C2[sh]) & np.isfinite(expC_G_C2[sh])

    targets["tL_pos"] = tL_pos_arr
    targets["tTf_pos"] = tTf_pos_arr
    targets["tTs_pos"] = tTs_pos_arr
    targets["in_A1_strict"] = in_A1_strict
    targets["in_A1_with_tL0"] = in_A1_with_tL0
    targets["in_A23_first"] = in_A23_first
    targets["in_A23_strong"] = in_A23_strong
    targets["in_C"] = in_C
    targets.to_csv(OUT_RES / "e06_1_targets_and_cohorts.csv", index=False)

    # Attrition ledger
    att_rows = []
    for c in all_ab_cutoffs:
        vc = pd.Series(reason_mats[c]).value_counts().to_dict()
        row = dict(cutoff=c, ok_n=int(vc.get("ok", 0)), ok_pct=100.0 * vc.get("ok", 0) / n_ev)
        for rk in ["missing_history_120", "invalid_history_signal", "no_stable_pre_ref",
                   "site06_no_outdoor_ref", "no_tT_detected", "post_label_tT_excluded"]:
            row[rk] = int(vc.get(rk, 0))
        att_rows.append(row)
    pd.DataFrame(att_rows).to_csv(OUT_RES / "e06_1_cutoff_attrition.csv", index=False)

    site_coh = targets.groupby("site", as_index=False).agg(
        total=("event_id", "size"),
        A1_strict=("in_A1_strict", "sum"),
        A1_with_tL0=("in_A1_with_tL0", "sum"),
        A23_first=("in_A23_first", "sum"),
        A23_strong=("in_A23_strong", "sum"),
        Exp_C=("in_C", "sum"),
    )
    site_coh.to_csv(OUT_RES / "e06_1_common_cohort_by_site.csv", index=False)

    # Save compact allow_pickle=False safe NPZ caches locally
    eid_str = np.asarray(df["event_id"].tolist(), dtype=str)
    fname_str = np.asarray(FEATURE_NAMES, dtype=str)
    np.savez_compressed(
        FEAT_DIR / "e06_1_features_AB.npz",
        event_id=eid_str, feature_names=fname_str,
        **{f"X_{c}": feat_mats[c] for c in all_ab_cutoffs},
        **{f"P_{c}": prior_mats[c] for c in prior_cutoffs},
        **{f"cpos_{c}": cpos_mats[c] for c in all_ab_cutoffs},
        **{f"reflast_{c}": reflast_mats[c] for c in all_ab_cutoffs},
        q_L=q_L_traj, fan_L=fan_L_traj, strip_L=strip_L_traj,
        q_Tf=q_Tf_traj, fan_Tf=fan_Tf_traj, strip_Tf=strip_Tf_traj,
        q_Ts=q_Ts_traj, fan_Ts=fan_Ts_traj, strip_Ts=strip_Ts_traj,
    )
    np.savez_compressed(
        FEAT_DIR / "e06_1_features_C.npz",
        event_id=eid_str, feature_names=fname_str,
        **{f"X_shift_{sh:+d}s": expC_feats[sh] for sh in shift_list_s},
        **{f"P_shift_{sh:+d}s": expC_priors[sh] for sh in shift_list_s},
        **{f"Y_C2_{sh:+d}s": expC_Y_C2[sh].astype(np.float32) for sh in shift_list_s},
        **{f"G_C2_{sh:+d}s": expC_G_C2[sh].astype(np.float32) for sh in shift_list_s},
        **{f"q_C2_{sh:+d}s": expC_q_C2[sh] for sh in shift_list_s},
        **{f"fan_C2_{sh:+d}s": expC_fan_C2[sh] for sh in shift_list_s},
        **{f"strip_C2_{sh:+d}s": expC_strip_C2[sh] for sh in shift_list_s},
    )

    print("\n--- E06.1 ZERO-OVERLAP AUDIT SUMMARY ---")
    print(ov_df.to_string(index=False))
    print("\n--- E06.1 COMMON COHORTS BY SITE ---")
    print(site_coh.to_string(index=False))
    print(f"\nTOTAL STRICT COHORTS (ZERO OVERLAP): A1_strict={int(in_A1_strict.sum())}/11266 | "
          f"A1_with_tL0={int(in_A1_with_tL0.sum())}/11266 | "
          f"A23_first={int(in_A23_first.sum())}/10700 | "
          f"A23_strong={int(in_A23_strong.sum())}/10700 | "
          f"Exp_C={int(in_C.sum())}/11266 | Elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_e06_1()
