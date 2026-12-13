"""Phase 0.5 Part 1:
- QC-Reconciliation: all-mode latent capacity audit, fixed [-3 min, +5 min]
  QC window check, exact 3-probe amplification ratios, RH step attrition funnel.
- E02b: Sites 01 & 02 persistence ladder (>=1, >=2 consec, >=3 consec,
  cumulative s, cycle fraction), stratified by season, duration bin, and stratum.
- E04b: Exact full-grid 20-cell (4 probe x 5 tau) decomposition (S_P, S_tau),
  probe-sensitivity vs tau curve, equal-site & leave-Site-02-out weighting,
  and continuous-residual additivity vs threshold-coupling verification.

Preserves all Phase 0 files untouched; writes strictly to results_p05/.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.v2_io import (
    V2_ROOT, V1_ROOT, PRIMARY_SITES, ALL_SITES, SECOND_SEASON_SITES, DT,
    load_v1_primary, load_v1_reference_cohorts, load_season_combined, lag_filter,
)

OUT = V2_ROOT / "results_p05"
OUT.mkdir(parents=True, exist_ok=True)


def max_consecutive_true(arr: np.ndarray) -> int:
    """Longest run of True values in a 1D boolean array."""
    best = cur = 0
    for v in arr:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def run_qc_reconciliation(df_primary: pd.DataFrame, gas: pd.DataFrame, meter: pd.DataFrame) -> None:
    print("=== P0.5 QC-Reconciliation ===", flush=True)
    # 1. All-mode latent capacity audit across all 12 sites
    lat_rows = []
    all_events = pd.concat([
        df_primary[["event_id", "site", "season", "start", "duration_s"]].assign(cohort="primary"),
        gas[["event_id", "site", "season", "start", "duration_s"]].assign(cohort="gas_reference"),
        meter[["event_id", "site", "season", "start", "duration_s"]].assign(cohort="meter_review"),
    ], ignore_index=True)

    fixed_qc_rows = []
    ref_channels = ["T_ref_indoor_mid", "T_ref_indoor_htg_out", "T_ref_outdoor_mid", "T_ref_outdoor_clg_out"]

    for site in ALL_SITES:
        seasons = [1, 2] if site in SECOND_SEASON_SITES else [1]
        sdfs = {s: load_season_combined(site, s) for s in seasons}
        all_m = np.concatenate([sdfs[s]["operating_mode"].to_numpy() for s in seasons])
        all_l = np.concatenate([sdfs[s]["capacity_latent"].to_numpy() for s in seasons])
        unique_modes = sorted([int(x) for x in np.unique(all_m[np.isfinite(all_m)])])
        for mc in unique_modes:
            sel = (all_m == mc) & np.isfinite(all_l)
            vals = all_l[sel]
            lat_rows.append(dict(
                site=site, mode=mc, n_samples=int(sel.sum()),
                n_exact_zero=int((vals == 0.0).sum()),
                n_nonzero=int((np.abs(vals) > 1e-6).sum()),
                frac_nonzero=float((np.abs(vals) > 1e-6).mean()) if len(vals) else np.nan,
                median_W=float(np.median(vals)) if len(vals) else np.nan,
                p95_abs_W=float(np.quantile(np.abs(vals), 0.95)) if len(vals) else np.nan,
            ))

        # 2. Fixed [-3 min, t_start + 5 min] (i.e. [pos-6, pos+10)) vs Phase 0 [pos-6, pos+n+10)
        ev_site = all_events[all_events["site"] == site]
        cohort = ev_site["cohort"].iloc[0] if len(ev_site) else "none"
        for ch in ref_channels:
            r_fixed, r_endpad = [], []
            miss_f, tot_f = 0, 0
            for s, g in ev_site.groupby("season"):
                raw = sdfs[int(s)]
                arr = raw[ch].to_numpy()
                pos_arr = raw.index.get_indexer(g["start"])
                n_arr = (g["duration_s"].to_numpy() // DT).astype(int)
                for pos, n in zip(pos_arr, n_arr):
                    wf = arr[pos - 6 : pos + 10]       # exact [-3 min, t_start + 5 min)
                    we = arr[pos - 6 : pos + n + 10]   # Phase 0 [-3 min, t_end + 5 min)
                    tot_f += len(wf)
                    fin_f = wf[np.isfinite(wf)]
                    miss_f += len(wf) - len(fin_f)
                    if len(fin_f) >= 2:
                        r_fixed.append(float(fin_f.max() - fin_f.min()))
                    fin_e = we[np.isfinite(we)]
                    if len(fin_e) >= 2:
                        r_endpad.append(float(fin_e.max() - fin_e.min()))
            mf = miss_f / tot_f if tot_f else 1.0
            med_f = float(np.median(r_fixed)) if r_fixed else np.nan
            f2_f = float(np.mean(np.array(r_fixed) >= 2.0)) if r_fixed else 0.0
            pass_f = (mf < 0.05) and np.isfinite(med_f) and (med_f >= 5.0) and (f2_f >= 0.90)
            med_e = float(np.median(r_endpad)) if r_endpad else np.nan
            f2_e = float(np.mean(np.array(r_endpad) >= 2.0)) if r_endpad else 0.0
            pass_e = (mf < 0.05) and np.isfinite(med_e) and (med_e >= 5.0) and (f2_e >= 0.90)
            fixed_qc_rows.append(dict(
                site=site, cohort=cohort, channel=ch,
                miss_frac_fixed=mf,
                med_range_fixed_m3_p5=med_f, frac_ge2_fixed=f2_f, pass_fixed=bool(pass_f),
                med_range_endpad_p0=med_e, frac_ge2_endpad=f2_e, pass_endpad=bool(pass_e),
                decision_changed=bool(pass_f != pass_e),
            ))

    lat_df = pd.DataFrame(lat_rows)
    lat_df.to_csv(OUT / "qc_latent_all_modes_by_site.csv", index=False)
    lat_agg = lat_df.groupby("mode", as_index=False).agg(
        sites=("site", "nunique"),
        n_samples=("n_samples", "sum"),
        n_exact_zero=("n_exact_zero", "sum"),
        n_nonzero=("n_nonzero", "sum"),
    )
    lat_agg["frac_nonzero_pct"] = 100.0 * lat_agg["n_nonzero"] / lat_agg["n_samples"]
    lat_agg.to_csv(OUT / "qc_latent_all_modes_summary.csv", index=False)

    fqc_df = pd.DataFrame(fixed_qc_rows)
    fqc_df.to_csv(OUT / "qc_fixed_vs_endpad_window.csv", index=False)

    # 3. Exact 3-probe amplification ratios from Phase 0 regime table (read-only)
    reg0 = pd.read_csv(V2_ROOT / "results/e03_regime_stratification.csv")
    piv = reg0.pivot(index="site", columns="regime", values="med_range_K")
    piv["ratio_active_to_mode3"] = piv["mode6_active_aux"] / piv["mode3_no_aux"]
    piv["ratio_ge_10x"] = piv["ratio_active_to_mode3"] >= 10.0
    piv.reset_index().to_csv(OUT / "qc_probe_amplification_ratios.csv", index=False)

    # 4. Exact DB_supply_RH isolated-step attrition funnel (starting from all 624 V1 steps)
    v1_steps = pd.read_csv(V1_ROOT / "results/sprint2_steps.csv", parse_dates=["timestamp"])
    funnel_rows = []
    for site in PRIMARY_SITES:
        sub_st = v1_steps[v1_steps["site"] == site]
        n_total = len(sub_st)
        n_in_bounds = 0
        n_finite = 0
        n_avg_ge1 = 0
        n_rh_gt05 = 0
        seasons = sorted(sub_st["season"].unique()) if n_total else []
        sdfs = {int(s): load_season_combined(site, int(s)) for s in seasons}
        for _, r in sub_st.iterrows():
            raw = sdfs[int(r["season"])]
            p0 = raw.index.get_loc(r["timestamp"])
            if p0 < 5 or p0 + 6 >= len(raw):
                continue
            n_in_bounds += 1
            w_avg = raw["DB_supply_AVG"].to_numpy()[p0 - 5 : p0 + 6]
            w_rh = raw["DB_supply_RH"].to_numpy()[p0 - 5 : p0 + 6]
            if not (np.isfinite(w_avg).all() and np.isfinite(w_rh).all()):
                continue
            n_finite += 1
            d_avg = float(w_avg[7:].mean() - w_avg[:4].mean())
            d_rh = float(w_rh[7:].mean() - w_rh[:4].mean())
            if abs(d_avg) < 1.0:
                continue
            n_avg_ge1 += 1
            if abs(d_rh) > 0.5:
                n_rh_gt05 += 1
        funnel_rows.append(dict(
            site=site, v1_steps_total=n_total, in_bounds=n_in_bounds,
            all_finite=n_finite, abs_d_avg_ge_1K=n_avg_ge1, abs_d_rh_gt_05K=n_rh_gt05,
        ))
    fun_df = pd.DataFrame(funnel_rows)
    tot_row = {k: int(fun_df[k].sum()) if k != "site" else "ALL" for k in fun_df.columns}
    fun_df = pd.concat([fun_df, pd.DataFrame([tot_row])], ignore_index=True)
    fun_df.to_csv(OUT / "qc_rh_step_attrition_funnel.csv", index=False)

    print("\n--- QC Latent Capacity Across ALL Operating Modes ---")
    print(lat_agg.round(3).to_string(index=False))
    print("\n--- QC Window Check (Fixed [-3,+5] min vs Phase-0 [-3, end+5] min): Decisions Changed =",
          int(fqc_df["decision_changed"].sum()), "---")
    print(fqc_df[fqc_df["pass_fixed"] | fqc_df["pass_endpad"] | (fqc_df["site"].isin([4, 6]) & fqc_df["channel"].isin(["T_ref_indoor_mid", "T_ref_outdoor_clg_out"]))][
        ["site", "channel", "med_range_fixed_m3_p5", "pass_fixed", "med_range_endpad_p0", "pass_endpad", "decision_changed"]
    ].round(2).to_string(index=False))
    print("\n--- QC 3-Probe Spread Amplification Ratios (Mode 6 Active Aux / Mode 3 No Aux) ---")
    print(piv.round(2).to_string())
    print("\n--- QC DB_supply_RH Isolated-Step Attrition Funnel ---")
    print(fun_df.to_string(index=False))


def run_e02b(df_primary: pd.DataFrame, windows: np.ndarray) -> None:
    print("\n=== Running E02b: Gate G1 Persistence, Season & Duration Audit ===", flush=True)
    rows = []
    for site in [1, 2]:
        sub = df_primary[df_primary["site"] == site]
        seasons = sorted(sub["season"].unique())
        sdfs = {int(s): load_season_combined(site, int(s)) for s in seasons}
        for idx, row in sub.iterrows():
            raw = sdfs[int(row["season"])]
            pos = raw.index.get_loc(row["start"])
            n = int(row["duration_s"]) // DT
            sl = slice(pos, pos + n)

            q_def = windows[idx, 120 : 120 + n, 0]
            aux_def = windows[idx, 120 : 120 + n, 1]
            r0_def = windows[idx, 120 : 120 + n, 2]
            e_del = float(np.sum(q_def) * DT)
            r0 = float(np.sum(r0_def) * DT)
            if (e_del >= 0.0) and (r0 < 0.0):
                stratum = "masked_v1"
            elif e_del < 0.0:
                stratum = "unmasked_neg_delivery"
            else:
                stratum = "unmasked_pos_residual"

            dur_s = int(row["duration_s"])
            dur_bin = "90s" if dur_s <= 90 else ("120-180s" if dur_s <= 180 else ">=210s")

            t_mid = raw["T_ref_indoor_mid"].to_numpy()[sl]
            t_out = raw["T_ref_indoor_htg_out"].to_numpy()[sl]
            t_ret = raw["DB_return"].to_numpy()[sl]
            t_sup = raw["DB_supply_AVG"].to_numpy()[sl]
            mdot = raw["indoor_massflow"].to_numpy()[sl]

            c_base = (t_sup > t_ret) & (mdot > 0.05) & (aux_def > 1.0)
            rec = dict(
                event_id=row["event_id"], site=site, season=int(row["season"]),
                duration_s=dur_s, dur_bin=dur_bin, stratum=stratum,
            )
            for delta in [0, 2, 5]:
                c_mid = ((t_mid - t_ret) < 0.0) if delta == 0 else ((t_mid - t_ret) <= -float(delta))
                c_both = c_mid & (((t_out - t_ret) < 0.0) if delta == 0 else ((t_out - t_ret) <= -float(delta)))
                for tag, cond in [(f"mid_{delta}K", c_mid & c_base), (f"both_{delta}K", c_both & c_base)]:
                    cnt = int(np.sum(cond))
                    max_run = max_consecutive_true(cond)
                    rec[f"{tag}_ge1"] = cnt >= 1
                    rec[f"{tag}_consec2"] = max_run >= 2
                    rec[f"{tag}_consec3"] = max_run >= 3
                    rec[f"{tag}_cum_s"] = cnt * DT
                    rec[f"{tag}_frac_cycle"] = cnt / float(n)
            rows.append(rec)

    ev_df = pd.DataFrame(rows)
    ev_df.to_csv(OUT / "e02b_persistence_events.csv", index=False)

    # Summarize by (site, stratum), (site, stratum, season), and (site, stratum, dur_bin)
    sum_rows = []
    for group_type, cols in [
        ("by_stratum", ["site", "stratum"]),
        ("by_season", ["site", "stratum", "season"]),
        ("by_dur_bin", ["site", "stratum", "dur_bin"]),
    ]:
        for keys, g in ev_df.groupby(cols):
            kdict = dict(zip(cols, keys if isinstance(keys, tuple) else (keys,)))
            srow = dict(group_type=group_type, site=kdict["site"], stratum=kdict["stratum"],
                        season=kdict.get("season", "ALL"), dur_bin=kdict.get("dur_bin", "ALL"),
                        n=len(g))
            for tag in ["mid_0K", "mid_2K", "mid_5K", "both_2K"]:
                srow[f"{tag}_ge1_n"] = int(g[f"{tag}_ge1"].sum())
                srow[f"{tag}_ge1_pct"] = 100.0 * float(g[f"{tag}_ge1"].mean())
                srow[f"{tag}_consec2_n"] = int(g[f"{tag}_consec2"].sum())
                srow[f"{tag}_consec2_pct"] = 100.0 * float(g[f"{tag}_consec2"].mean())
                srow[f"{tag}_consec3_n"] = int(g[f"{tag}_consec3"].sum())
                srow[f"{tag}_consec3_pct"] = 100.0 * float(g[f"{tag}_consec3"].mean())
                srow[f"{tag}_med_cum_s"] = float(g[f"{tag}_cum_s"].median())
                srow[f"{tag}_med_frac_pct"] = 100.0 * float(g[f"{tag}_frac_cycle"].median())
            sum_rows.append(srow)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT / "e02b_persistence_summary.csv", index=False)

    print("\n--- E02b Persistence Summary (mid_2K = T_ref_mid <= T_ret - 2 K + T_sup>T_ret + mdot>0.05 + aux>1 kW) ---")
    show = ["group_type", "site", "stratum", "season", "dur_bin", "n",
            "mid_2K_ge1_pct", "mid_2K_consec2_pct", "mid_2K_consec3_pct",
            "mid_2K_med_cum_s", "mid_2K_med_frac_pct"]
    print(sum_df[sum_df["stratum"].isin(["masked_v1", "unmasked_neg_delivery", "unmasked_pos_residual"])][show].round(2).to_string(index=False))


def run_e04b(df_primary: pd.DataFrame, windows: np.ndarray) -> None:
    print("\n=== Running E04b: Exact Full-Grid 20-Cell Decomposition & Continuous Interaction Audit ===", flush=True)
    taus = [0, 20, 30, 60, 90]
    heat_by_tau = {tau: lag_filter(windows[:, :, 1], tau)[0][:, 120:160] for tau in taus}

    n_ev = len(df_primary)
    e_del_4 = np.full((n_ev, 4), np.nan, dtype=np.float64)
    r_4x5 = np.full((n_ev, 4, len(taus)), np.nan, dtype=np.float64)

    for site in PRIMARY_SITES:
        sub = df_primary[df_primary["site"] == site]
        for s, g in sub.groupby("season"):
            raw = load_season_combined(site, int(s))
            t1_all = raw["DB_supply_1"].to_numpy()
            t2_all = raw["DB_supply_2"].to_numpy()
            t3_all = raw["DB_supply_3"].to_numpy()
            tavg_all = raw["DB_supply_AVG"].to_numpy()
            mc_all = (raw["indoor_massflow"].to_numpy() * raw["Cp_supply"].to_numpy()) / 1000.0
            pos_arr = raw.index.get_indexer(g["start"])
            n_arr = (g["duration_s"].to_numpy() // DT).astype(int)
            idx_arr = g.index.to_numpy()
            for idx, pos, n in zip(idx_arr, pos_arr, n_arr):
                sl = slice(pos, pos + n)
                q_base = windows[idx, 120 : 120 + n, 0]
                mc = mc_all[sl]
                t1, t2, t3, tavg = t1_all[sl], t2_all[sl], t3_all[sl], tavg_all[sl]
                t_cfgs = [tavg, 0.5 * (t2 + t3), 0.5 * (t1 + t3), 0.5 * (t1 + t2)]
                for pi, t_c in enumerate(t_cfgs):
                    q_c = q_base + mc * (t_c - tavg)
                    e_del_4[idx, pi] = float(np.sum(q_c) * DT)
                    for ti, tau in enumerate(taus):
                        r_4x5[idx, pi, ti] = float(np.sum(q_c - heat_by_tau[tau][idx, :n]) * DT)

    M = (e_del_4[:, :, None] >= 0.0) & (r_4x5 < 0.0)  # (N, 4, 5)
    # Exact mathematical full-grid definitions per GPT Sec 2.1:
    # S_P = 1[ exists tau: max_p M_{p,tau} != min_p M_{p,tau} ]
    # S_tau = 1[ exists p: max_tau M_{p,tau} != min_tau M_{p,tau} ]
    S_P_by_tau = M.any(axis=1) != M.all(axis=1)  # (N, 5)
    S_P = S_P_by_tau.any(axis=1)                 # (N,)
    S_tau_by_p = M.any(axis=2) != M.all(axis=2)  # (N, 4)
    S_tau = S_tau_by_p.any(axis=1)               # (N,)

    always_masked = M.reshape(n_ev, 20).all(axis=1)
    always_unmasked = (~M.reshape(n_ev, 20)).all(axis=1)
    probe_only = S_P & (~S_tau)
    lag_only = (~S_P) & S_tau
    dual_factor = S_P & S_tau

    # Verify exact disjoint partition of all 11,266 events
    part_sum = (always_masked.astype(int) + always_unmasked.astype(int)
                + probe_only.astype(int) + lag_only.astype(int) + dual_factor.astype(int))
    assert (part_sum == 1).all(), "Full-grid partition is not mutually exclusive and exhaustive!"

    # Verify mathematical additivity in continuous residual space:
    # (R_tau^(p) - R_tau^(AVG)) - (R_0^(p) - R_0^(AVG)) == 0 identically (floating-point precision)
    diff_probe_t0 = r_4x5[:, 1:, 0] - r_4x5[:, 0:1, 0]
    diff_probe_t90 = r_4x5[:, 1:, 4] - r_4x5[:, 0:1, 4]
    max_nonadditivity_kJ = float(np.max(np.abs(diff_probe_t90 - diff_probe_t0)))
    print(f"Continuous Residual Additivity Check: max |(R_90^p - R_90^AVG) - (R_0^p - R_0^AVG)| = {max_nonadditivity_kJ:.3e} kJ")

    # Continuous sensitivity magnitudes
    probe_range_R_kJ = np.max(r_4x5[:, :, 0], axis=1) - np.min(r_4x5[:, :, 0], axis=1)
    lag_shift_R_kJ = r_4x5[:, 0, 4] - r_4x5[:, 0, 0]  # R_90 - R_0 at AVG

    ev_b = pd.DataFrame(dict(
        event_id=df_primary["event_id"], site=df_primary["site"], season=df_primary["season"],
        S_P=S_P, S_tau=S_tau,
        always_masked=always_masked, always_unmasked=always_unmasked,
        probe_only=probe_only, lag_only=lag_only, dual_factor=dual_factor,
        probe_sens_tau0=S_P_by_tau[:, 0], probe_sens_tau20=S_P_by_tau[:, 1],
        probe_sens_tau30=S_P_by_tau[:, 2], probe_sens_tau60=S_P_by_tau[:, 3],
        probe_sens_tau90=S_P_by_tau[:, 4],
        probe_range_R_kJ=probe_range_R_kJ, lag_shift_R90_minus_R0_kJ=lag_shift_R_kJ,
    ))
    ev_b.to_csv(OUT / "e04b_full_grid_events.csv", index=False)

    # Summary table: ALL (event-weighted), NO_SITE02, per-site, and EQUAL_SITE_MEAN
    rows = []
    subsets = [
        ("ALL_EVENT_WEIGHTED", np.ones(n_ev, dtype=bool)),
        ("LEAVE_SITE02_OUT", (df_primary["site"] != 2).to_numpy()),
    ] + [(str(s), (df_primary["site"] == s).to_numpy()) for s in PRIMARY_SITES]

    for label, msk in subsets:
        g = ev_b[msk]
        ng = len(g)
        rows.append(dict(
            site=label, n=ng,
            always_masked_n=int(g["always_masked"].sum()),
            always_masked_pct=100.0 * float(g["always_masked"].mean()),
            always_unmasked_n=int(g["always_unmasked"].sum()),
            always_unmasked_pct=100.0 * float(g["always_unmasked"].mean()),
            all_stable_pct=100.0 * float((g["always_masked"] | g["always_unmasked"]).mean()),
            probe_only_n=int(g["probe_only"].sum()),
            probe_only_pct=100.0 * float(g["probe_only"].mean()),
            lag_only_n=int(g["lag_only"].sum()),
            lag_only_pct=100.0 * float(g["lag_only"].mean()),
            dual_factor_n=int(g["dual_factor"].sum()),
            dual_factor_pct=100.0 * float(g["dual_factor"].mean()),
            any_probe_sens_pct=100.0 * float(g["S_P"].mean()),
            any_lag_sens_pct=100.0 * float(g["S_tau"].mean()),
            tau0_probe_sens_pct=100.0 * float(g["probe_sens_tau0"].mean()),
            med_probe_range_R_kJ=float(g["probe_range_R_kJ"].median()),
            med_lag_shift_R_kJ=float(g["lag_shift_R90_minus_R0_kJ"].median()),
        ))

    res_df = pd.DataFrame(rows)
    # Append EQUAL_SITE_WEIGHTED row (mean across the 10 individual site rows)
    site_only = res_df[res_df["site"].isin([str(s) for s in PRIMARY_SITES])]
    eq_row = dict(site="EQUAL_SITE_WEIGHTED", n=10)
    for col in res_df.columns:
        if col in ("site", "n"):
            continue
        eq_row[col] = float(site_only[col].mean()) if col.endswith("_pct") or col.startswith("med_") else np.nan
    res_df = pd.concat([res_df.iloc[:2], pd.DataFrame([eq_row]), res_df.iloc[2:]], ignore_index=True)
    res_df.to_csv(OUT / "e04b_full_grid_decomposition.csv", index=False)

    # Probe sensitivity as a function of tau
    tau_rows = []
    for ti, tau in enumerate(taus):
        s_all = S_P_by_tau[:, ti]
        s_no2 = S_P_by_tau[(df_primary["site"] != 2).to_numpy(), ti]
        site_pcts = [100.0 * float(S_P_by_tau[(df_primary["site"] == s).to_numpy(), ti].mean()) for s in PRIMARY_SITES]
        tau_rows.append(dict(
            tau_s=tau,
            probe_sens_all_n=int(s_all.sum()),
            probe_sens_all_pct=100.0 * float(s_all.mean()),
            probe_sens_equal_site_pct=float(np.mean(site_pcts)),
            probe_sens_leave_site02_n=int(s_no2.sum()),
            probe_sens_leave_site02_pct=100.0 * float(s_no2.mean()),
        ))
    tau_df = pd.DataFrame(tau_rows)
    tau_df.to_csv(OUT / "e04b_probe_sensitivity_vs_tau.csv", index=False)

    print("\n--- E04b Full-Grid 20-Cell Decomposition (Exact S_P & S_tau) ---")
    print(res_df[["site", "n", "always_masked_pct", "always_unmasked_pct", "all_stable_pct",
                  "probe_only_pct", "lag_only_pct", "dual_factor_pct",
                  "med_probe_range_R_kJ", "med_lag_shift_R_kJ"]].round(2).to_string(index=False))

    print("\n--- E04b Probe-Sensitive Event Count vs Thermal-Lag Tau ---")
    print(tau_df.round(2).to_string(index=False))


def main() -> None:
    df_primary, windows, _, _ = load_v1_primary()
    gas, meter = load_v1_reference_cohorts()
    run_qc_reconciliation(df_primary, gas, meter)
    run_e02b(df_primary, windows)
    run_e04b(df_primary, windows)


if __name__ == "__main__":
    main()
