"""E03 (Gate G2: Three-thermocouple supply-air spatial stratification, DB_supply_RH
independent sensor check, Layer-1 & Layer-2 probe sensitivity, Site 01/02 coil link)
and E04 (2D Probe x Thermal-Lag cross-sensitivity across all 11,266 events).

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
    load_v1_primary, load_season_combined, lag_filter,
)

RES = V2_ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def run_e03_e04() -> None:
    print("=== Running E03 & E04: Supply-Air Spatial Stratification & 2D Probe x Lag Audit ===", flush=True)
    df, windows, _, audit = load_v1_primary()
    standby_map = dict(zip(audit["site"], audit["standby_median_kW"]))

    # Precompute all 5 lag-filtered aux releases on the exact V1 windows tensor
    taus = [0, 20, 30, 60, 90]
    heat_by_tau = {}
    for tau in taus:
        h, _ = lag_filter(windows[:, :, 1], tau)
        heat_by_tau[tau] = h[:, 120:160]  # [0, +20 min)

    # Storage for regime stratification & exact identity checks
    regime_rows = []
    identity_rows = []
    step_rh_rows = []

    # Storage for event-level probe x lag outcomes across all 11,266 events
    n_ev = len(df)
    probe_names = ["AVG", "LOO_1", "LOO_2", "LOO_3", "P1", "P2", "P3", "RH_probe"]
    n_p = len(probe_names)
    e_del_mat = np.full((n_ev, n_p), np.nan, dtype=np.float64)
    r_mat = np.full((n_ev, n_p, len(taus)), np.nan, dtype=np.float64)
    l2_any_neg = np.zeros((n_ev, n_p), dtype=bool)
    l2_ge60_neg = np.zeros((n_ev, n_p), dtype=bool)
    l2_ge60_05 = np.zeros((n_ev, n_p), dtype=bool)
    ev_spread_med = np.full(n_ev, np.nan, dtype=np.float64)
    ev_spread_max = np.full(n_ev, np.nan, dtype=np.float64)
    ev_t1_bias = np.full(n_ev, np.nan, dtype=np.float64)
    ev_t2_bias = np.full(n_ev, np.nan, dtype=np.float64)
    ev_t3_bias = np.full(n_ev, np.nan, dtype=np.float64)
    ev_rh_bias = np.full(n_ev, np.nan, dtype=np.float64)

    # Load V1 isolated steps for DB_supply_RH lag-response diagnostic
    v1_steps = pd.read_csv(V1_ROOT / "results/sprint2_steps.csv", parse_dates=["timestamp"])

    for site in PRIMARY_SITES:
        seasons = [1, 2] if site in SECOND_SEASON_SITES else [1]
        standby = float(standby_map[site])
        season_dfs = {s: load_season_combined(site, s) for s in seasons}

        # 1. Exact capacity_sens identity & regime-level spatial stratification
        reg_collect = {
            "mode3_no_aux": [],
            "mode6_low_aux": [],
            "mode6_active_aux": [],
        }
        id_m3_err, id_m6_err = [], []

        for s, raw in season_dfs.items():
            t1 = raw["DB_supply_1"].to_numpy()
            t2 = raw["DB_supply_2"].to_numpy()
            t3 = raw["DB_supply_3"].to_numpy()
            tavg = raw["DB_supply_AVG"].to_numpy()
            trh = raw["DB_supply_RH"].to_numpy()
            tret = raw["DB_return"].to_numpy()
            tret_rh = raw["DB_return_RH"].to_numpy()
            mdot = raw["indoor_massflow"].to_numpy()
            cp = raw["Cp_supply"].to_numpy()
            q_w = raw["capacity_sens"].to_numpy()
            mode = raw["operating_mode"].to_numpy()
            aux = np.maximum(0.0, raw["power_indoor_total"].to_numpy() - raw["power_blower"].to_numpy() - standby)

            calc_w = mdot * cp * (tavg - tret)
            fin_id = np.isfinite(calc_w) & np.isfinite(q_w)
            m3 = fin_id & (mode == 3)
            m6 = fin_id & (mode == 6)
            if m3.any():
                id_m3_err.append(np.abs(calc_w[m3] - q_w[m3]))
            if m6.any():
                id_m6_err.append(np.abs(calc_w[m6] - q_w[m6]))

            fin_t = np.isfinite(t1) & np.isfinite(t2) & np.isfinite(t3) & np.isfinite(tavg) & (mdot > 0.05)
            masks = {
                "mode3_no_aux": fin_t & (mode == 3) & (aux <= 0.5),
                "mode6_low_aux": fin_t & (mode == 6) & (aux <= 1.0),
                "mode6_active_aux": fin_t & (mode == 6) & (aux > 1.0),
            }
            for rname, msk in masks.items():
                if not msk.any():
                    continue
                stack = np.column_stack([t1[msk], t2[msk], t3[msk]])
                rng = np.max(stack, axis=1) - np.min(stack, axis=1)
                b1 = t1[msk] - tavg[msk]
                b2 = t2[msk] - tavg[msk]
                b3 = t3[msk] - tavg[msk]
                brh = trh[msk] - tavg[msk]
                bret_rh = tret_rh[msk] - tret[msk]
                reg_collect[rname].append(np.column_stack([rng, b1, b2, b3, brh, bret_rh, aux[msk], mdot[msk]]))

            # Check DB_supply_RH dynamic step response during V1 isolated steps
            st_sub = v1_steps[(v1_steps["site"] == site) & (v1_steps["season"] == s)]
            if len(st_sub):
                pos_st = raw.index.get_indexer(st_sub["timestamp"])
                for p0, amp in zip(pos_st, st_sub["amplitude"].to_numpy()):
                    if p0 < 5 or p0 + 6 >= len(raw):
                        continue
                    w_avg = tavg[p0 - 5 : p0 + 6]
                    w_rh = trh[p0 - 5 : p0 + 6]
                    if not (np.isfinite(w_avg).all() and np.isfinite(w_rh).all()):
                        continue
                    d_avg_final = float(w_avg[7:].mean() - w_avg[:4].mean())
                    d_rh_final = float(w_rh[7:].mean() - w_rh[:4].mean())
                    if abs(d_avg_final) < 1.0:
                        continue
                    # Fraction of final step achieved at +30s (idx 6) and +60s (idx 7)
                    step_rh_rows.append(dict(
                        site=site, amplitude_kW=float(amp),
                        d_avg_final_K=d_avg_final, d_rh_final_K=d_rh_final,
                        gain_ratio=d_rh_final / d_avg_final,
                        frac30_avg=(w_avg[6] - w_avg[:4].mean()) / d_avg_final,
                        frac30_rh=(w_rh[6] - w_rh[:4].mean()) / d_rh_final if abs(d_rh_final) > 0.5 else np.nan,
                        frac60_avg=(w_avg[7] - w_avg[:4].mean()) / d_avg_final,
                        frac60_rh=(w_rh[7] - w_rh[:4].mean()) / d_rh_final if abs(d_rh_final) > 0.5 else np.nan,
                    ))

        e3 = np.concatenate(id_m3_err) if id_m3_err else np.array([np.nan])
        e6 = np.concatenate(id_m6_err) if id_m6_err else np.array([np.nan])
        identity_rows.append(dict(
            site=site,
            mode3_n=len(e3), mode3_p99_err_W=float(np.nanquantile(e3, 0.99)), mode3_max_err_W=float(np.nanmax(e3)),
            mode6_n=len(e6), mode6_p99_err_W=float(np.nanquantile(e6, 0.99)), mode6_max_err_W=float(np.nanmax(e6)),
        ))

        for rname, chunks in reg_collect.items():
            if not chunks:
                regime_rows.append(dict(site=site, regime=rname, n_samples=0))
                continue
            arr = np.vstack(chunks)
            regime_rows.append(dict(
                site=site, regime=rname, n_samples=len(arr),
                med_range_K=float(np.nanmedian(arr[:, 0])),
                p90_range_K=float(np.nanquantile(arr[:, 0], 0.90)),
                med_T1_minus_AVG_K=float(np.nanmedian(arr[:, 1])),
                med_T2_minus_AVG_K=float(np.nanmedian(arr[:, 2])),
                med_T3_minus_AVG_K=float(np.nanmedian(arr[:, 3])),
                med_TRH_minus_AVG_K=float(np.nanmedian(arr[:, 4])),
                med_TretRH_minus_Tret_K=float(np.nanmedian(arr[:, 5])),
                med_aux_kW=float(np.nanmedian(arr[:, 6])),
                med_mdot_kgs=float(np.nanmedian(arr[:, 7])),
            ))

        # 2. Event-level probe x lag computation for this site
        sub = df[df["site"] == site]
        for s, g in sub.groupby("season"):
            raw = season_dfs[int(s)]
            t1_all = raw["DB_supply_1"].to_numpy()
            t2_all = raw["DB_supply_2"].to_numpy()
            t3_all = raw["DB_supply_3"].to_numpy()
            tavg_all = raw["DB_supply_AVG"].to_numpy()
            trh_all = raw["DB_supply_RH"].to_numpy()
            mdot_all = raw["indoor_massflow"].to_numpy()
            cp_all = raw["Cp_supply"].to_numpy()

            pos_arr = raw.index.get_indexer(g["start"])
            n_arr = (g["duration_s"].to_numpy() // DT).astype(int)
            idx_arr = g.index.to_numpy()

            for idx, pos, n in zip(idx_arr, pos_arr, n_arr):
                sl = slice(pos, pos + n)
                q_base = windows[idx, 120 : 120 + n, 0]  # kW
                mc_kW_per_K = (mdot_all[sl] * cp_all[sl]) / 1000.0
                t1 = t1_all[sl]
                t2 = t2_all[sl]
                t3 = t3_all[sl]
                tavg = tavg_all[sl]
                trh = trh_all[sl]

                stack3 = np.column_stack([t1, t2, t3])
                spread = np.nanmax(stack3, axis=1) - np.nanmin(stack3, axis=1)
                ev_spread_med[idx] = float(np.nanmedian(spread))
                ev_spread_max[idx] = float(np.nanmax(spread))
                ev_t1_bias[idx] = float(np.nanmean(t1 - tavg))
                ev_t2_bias[idx] = float(np.nanmean(t2 - tavg))
                ev_t3_bias[idx] = float(np.nanmean(t3 - tavg))
                ev_rh_bias[idx] = float(np.nanmean(trh - tavg))

                # 8 supply-temperature definitions
                t_configs = [
                    tavg,
                    0.5 * (t2 + t3),  # LOO_1
                    0.5 * (t1 + t3),  # LOO_2
                    0.5 * (t1 + t2),  # LOO_3
                    t1,
                    t2,
                    t3,
                    trh,
                ]
                for pi, t_cfg in enumerate(t_configs):
                    q_cfg = q_base + mc_kW_per_K * (t_cfg - tavg)
                    e_del_mat[idx, pi] = float(np.sum(q_cfg) * DT)
                    l2_any_neg[idx, pi] = bool(np.any(q_cfg < 0.0))
                    l2_ge60_neg[idx, pi] = bool((np.sum(q_cfg < 0.0) * DT) >= 60)
                    l2_ge60_05[idx, pi] = bool((np.sum(q_cfg <= -0.5) * DT) >= 60)
                    for ti, tau in enumerate(taus):
                        a_rel = heat_by_tau[tau][idx, :n]
                        r_mat[idx, pi, ti] = float(np.sum(q_cfg - a_rel) * DT)

    # Exact verification against V1 frozen numbers (AVG, tau=0)
    mask_mat = (e_del_mat[:, :, None] >= 0.0) & (r_mat < 0.0)  # (N, 8, 5)
    v1_e_nonneg = int((e_del_mat[:, 0] >= 0.0).sum())
    v1_masked_n = int(mask_mat[:, 0, 0].sum())
    v1_l2_n = int(((e_del_mat[:, 0] >= 0.0) & l2_any_neg[:, 0]).sum())
    print(f"V1 Exact Verification: E_del>=0: {v1_e_nonneg} (expect 8237) | "
          f"L1 masked tau=0: {v1_masked_n} (expect 7862) | "
          f"L2 neg-in-nonneg: {v1_l2_n} (expect 1830)", flush=True)
    assert v1_e_nonneg == 8237, f"Expected 8237, got {v1_e_nonneg}"
    assert v1_masked_n == 7862, f"Expected 7862, got {v1_masked_n}"
    assert v1_l2_n == 1830, f"Expected 1830, got {v1_l2_n}"

    # Save identity, regime, and RH step diagnostics
    id_df = pd.DataFrame(identity_rows)
    id_df.to_csv(RES / "e03_capacity_identity.csv", index=False)
    reg_df = pd.DataFrame(regime_rows)
    reg_df.to_csv(RES / "e03_regime_stratification.csv", index=False)
    step_rh_df = pd.DataFrame(step_rh_rows)
    step_rh_df.to_csv(RES / "e03_rh_sensor_step_lag.csv", index=False)

    # Build probe-subset summary table (Layer 1 & Layer 2 across all 8 configs, per site + ALL)
    probe_rows = []
    groups = [("ALL", df.index.to_numpy())] + [(int(s), g.index.to_numpy()) for s, g in df.groupby("site")]
    for gname, ix in groups:
        for pi, pname in enumerate(probe_names):
            e_sub = e_del_mat[ix, pi]
            r0_sub = r_mat[ix, pi, 0]
            r20_sub = r_mat[ix, pi, 1]
            r90_sub = r_mat[ix, pi, 4]
            fin = np.isfinite(e_sub) & np.isfinite(r0_sub)
            n_fin = int(fin.sum())
            nonneg = fin & (e_sub >= 0.0)
            m0 = nonneg & (r0_sub < 0.0)
            m20 = nonneg & (r20_sub < 0.0)
            m90 = nonneg & (r90_sub < 0.0)
            l2_any = nonneg & l2_any_neg[ix, pi]
            l2_60 = nonneg & l2_ge60_neg[ix, pi]
            l2_60_05 = nonneg & l2_ge60_05[ix, pi]
            probe_rows.append(dict(
                site=gname, probe_config=pname, n_valid=n_fin,
                e_nonneg_n=int(nonneg.sum()),
                l1_tau0_n=int(m0.sum()), l1_tau0_pct=100.0 * m0.sum() / n_fin if n_fin else np.nan,
                l1_tau20_n=int(m20.sum()), l1_tau20_pct=100.0 * m20.sum() / n_fin if n_fin else np.nan,
                l1_tau90_n=int(m90.sum()), l1_tau90_pct=100.0 * m90.sum() / n_fin if n_fin else np.nan,
                l2_any_n=int(l2_any.sum()),
                l2_any_pct_of_nonneg=100.0 * l2_any.sum() / nonneg.sum() if nonneg.sum() else np.nan,
                l2_ge60_n=int(l2_60.sum()),
                l2_ge60_pct_of_nonneg=100.0 * l2_60.sum() / nonneg.sum() if nonneg.sum() else np.nan,
                l2_ge60_05_n=int(l2_60_05.sum()),
                l2_ge60_05_pct_of_nonneg=100.0 * l2_60_05.sum() / nonneg.sum() if nonneg.sum() else np.nan,
                med_e_del_kJ=float(np.nanmedian(e_sub)),
                med_r0_kJ=float(np.nanmedian(r0_sub)),
            ))
    probe_df = pd.DataFrame(probe_rows)
    probe_df.to_csv(RES / "e03_probe_subset_masking.csv", index=False)

    # Event-level robustness classification (across AVG + 3 LOO pairs at tau=0, AND across all 20 cells for E04)
    # 4 primary probe configs: indices 0,1,2,3 (AVG, LOO_1, LOO_2, LOO_3)
    m4_tau0 = mask_mat[:, :4, 0]       # (N, 4)
    m_avg_5tau = mask_mat[:, 0, :]     # (N, 5)
    m_20 = mask_mat[:, :4, :].reshape(n_ev, 20)

    loo_all_true = m4_tau0.all(axis=1)
    loo_all_false = (~m4_tau0).all(axis=1)
    loo_sensitive = ~(loo_all_true | loo_all_false)
    v1_masked = mask_mat[:, 0, 0]
    v1_masked_flips_out = v1_masked & loo_sensitive
    v1_unmasked_flips_in = (~v1_masked) & loo_sensitive

    # E04 5-way decomposition across all 20 (4 probe x 5 tau) cells
    all20_masked = m_20.all(axis=1)
    all20_unmasked = (~m_20).all(axis=1)
    probe_sens_t0 = loo_sensitive
    lag_sens_avg = ~(m_avg_5tau.all(axis=1) | (~m_avg_5tau).all(axis=1))
    any20_sens = ~(all20_masked | all20_unmasked)

    decomp_label = np.where(
        all20_masked, "always_masked_all20",
        np.where(
            all20_unmasked, "always_unmasked_all20",
            np.where(
                probe_sens_t0 & (~lag_sens_avg), "probe_only_sensitive",
                np.where(
                    (~probe_sens_t0) & lag_sens_avg, "lag_only_sensitive",
                    np.where(
                        probe_sens_t0 & lag_sens_avg, "both_probe_and_lag_sensitive",
                        "off_axis_interaction_only"
                    )
                )
            )
        )
    )

    ev_out = pd.DataFrame(dict(
        event_id=df["event_id"], site=df["site"], season=df["season"],
        v1_e_del_kJ=e_del_mat[:, 0], v1_r0_kJ=r_mat[:, 0, 0],
        v1_masked=v1_masked,
        loo1_masked=mask_mat[:, 1, 0],
        loo2_masked=mask_mat[:, 2, 0],
        loo3_masked=mask_mat[:, 3, 0],
        rh_masked=mask_mat[:, 7, 0],
        loo_robust_masked=loo_all_true,
        loo_robust_unmasked=loo_all_false,
        loo_sensitive=loo_sensitive,
        v1_masked_flips_out=v1_masked_flips_out,
        v1_unmasked_flips_in=v1_unmasked_flips_in,
        all20_masked=all20_masked,
        all20_unmasked=all20_unmasked,
        decomp_20cell=decomp_label,
        med_probe_spread_K=ev_spread_med,
        max_probe_spread_K=ev_spread_max,
        t1_bias_K=ev_t1_bias, t2_bias_K=ev_t2_bias, t3_bias_K=ev_t3_bias,
        rh_bias_K=ev_rh_bias,
    ))
    ev_out.to_csv(RES / "e03_e04_event_robustness.csv", index=False)

    # E03 per-site LOO robustness summary
    rob_rows = []
    for gname, ix in groups:
        sub_e = ev_out.iloc[ix]
        n_g = len(sub_e)
        rob_rows.append(dict(
            site=gname, n=n_g,
            v1_masked_n=int(sub_e["v1_masked"].sum()),
            v1_masked_pct=100.0 * sub_e["v1_masked"].mean(),
            loo_robust_masked_n=int(sub_e["loo_robust_masked"].sum()),
            loo_robust_masked_pct=100.0 * sub_e["loo_robust_masked"].mean(),
            loo_sensitive_n=int(sub_e["loo_sensitive"].sum()),
            loo_sensitive_pct=100.0 * sub_e["loo_sensitive"].mean(),
            v1_masked_flips_out_n=int(sub_e["v1_masked_flips_out"].sum()),
            v1_unmasked_flips_in_n=int(sub_e["v1_unmasked_flips_in"].sum()),
            loo_robust_unmasked_n=int(sub_e["loo_robust_unmasked"].sum()),
            loo_min_masked_n=int(min(sub_e["v1_masked"].sum(), sub_e["loo1_masked"].sum(),
                                     sub_e["loo2_masked"].sum(), sub_e["loo3_masked"].sum())),
            loo_max_masked_n=int(max(sub_e["v1_masked"].sum(), sub_e["loo1_masked"].sum(),
                                     sub_e["loo2_masked"].sum(), sub_e["loo3_masked"].sum())),
            rh_masked_n=int(sub_e["rh_masked"].sum()),
            med_spread_K=float(sub_e["med_probe_spread_K"].median()),
        ))
    rob_df = pd.DataFrame(rob_rows)
    rob_df.to_csv(RES / "e03_loo_robustness_by_site.csv", index=False)

    # E04 2D grid table (4 probe configs x 5 taus) + 5-way decomposition summary
    grid_rows = []
    for gname, ix in groups:
        for pi, pname in enumerate(probe_names[:4]):
            for ti, tau in enumerate(taus):
                m_cell = mask_mat[ix, pi, ti]
                grid_rows.append(dict(
                    site=gname, probe_config=pname, tau_s=tau,
                    n=len(ix), masked_n=int(m_cell.sum()), masked_pct=100.0 * float(m_cell.mean()),
                ))
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(RES / "e04_probe_x_lag_grid.csv", index=False)

    decomp_rows = []
    cats = ["always_masked_all20", "always_unmasked_all20", "probe_only_sensitive",
            "lag_only_sensitive", "both_probe_and_lag_sensitive", "off_axis_interaction_only"]
    for gname, ix in groups:
        sub_c = ev_out.iloc[ix]["decomp_20cell"]
        row = dict(site=gname, n=len(ix))
        for c in cats:
            cnt = int((sub_c == c).sum())
            row[c + "_n"] = cnt
            row[c + "_pct"] = 100.0 * cnt / len(ix)
        decomp_rows.append(row)
    decomp_df = pd.DataFrame(decomp_rows)
    decomp_df.to_csv(RES / "e04_20cell_decomposition.csv", index=False)

    # Cross-link Sites 01 & 02 probe robustness classes with E02 indoor refrigerant temperatures!
    e02_path = RES / "e02_indoor_ref_events.csv"
    if e02_path.exists():
        e02 = pd.read_csv(e02_path)
        e02_strict = e02[(e02["window"] == "strict_half_open") & (e02["site"].isin([1, 2]))]
        merged = ev_out.merge(e02_strict, on=["event_id", "site", "season"], how="inner")
        merged["probe_class"] = np.where(
            merged["loo_robust_masked"], "robust_masked",
            np.where(
                merged["v1_masked_flips_out"], "v1_masked_flips_out",
                np.where(
                    merged["v1_unmasked_flips_in"], "v1_unmasked_flips_in",
                    "robust_unmasked"
                )
            )
        )
        link_rows = []
        for (site, pcls), g in merged.groupby(["site", "probe_class"]):
            link_rows.append(dict(
                site=site, probe_class=pcls, n=len(g),
                med_e_del_kJ=float(g["v1_e_del_kJ"].median()),
                med_r0_kJ=float(g["v1_r0_kJ"].median()),
                med_aux_kW=float(g["aux_def_kW"].median()),
                med_min_d_mid_K=float(g["min_d_mid_K"].median()),
                any_mid_lt_0K_pct=100.0 * g["any_mid_lt_0K"].mean(),
                any_mid_lt_2K_pct=100.0 * g["any_mid_lt_2K"].mean(),
                simul_mid_sup_flow_aux_2K_pct=100.0 * g["simul_mid_sup_flow_aux_2K"].mean(),
                simul_both_sup_flow_aux_2K_pct=100.0 * g["simul_both_sup_flow_aux_2K"].mean(),
                med_spread_K=float(g["med_probe_spread_K"].median()),
                med_t1_bias_K=float(g["t1_bias_K"].median()),
                med_t2_bias_K=float(g["t2_bias_K"].median()),
                med_t3_bias_K=float(g["t3_bias_K"].median()),
            ))
        link_df = pd.DataFrame(link_rows)
        link_df.to_csv(RES / "e03_x_e02_coil_probe_link.csv", index=False)
        print("\n--- E03 x E02 CROSS-LINK (Sites 01 & 02: Probe Flip Classes vs Indoor Coil Refrigerant Temp!) ---")
        print(link_df.round(2).to_string(index=False))

    print("\n--- E03 Regime Stratification: Mode 3 (no aux) vs Mode 6 (active aux) ---")
    piv = reg_df.pivot(index="site", columns="regime", values="med_range_K")
    print("Median 3-probe spatial range (max - min, K):")
    print(piv.round(2).to_string())

    print("\n--- E03 Mode 6 Active-Aux Per-Probe Biases (T_j - AVG, K) & DB_supply_RH - AVG ---")
    m6a = reg_df[reg_df["regime"] == "mode6_active_aux"][
        ["site", "n_samples", "med_range_K", "p90_range_K",
         "med_T1_minus_AVG_K", "med_T2_minus_AVG_K", "med_T3_minus_AVG_K", "med_TRH_minus_AVG_K"]
    ]
    print(m6a.round(2).to_string(index=False))

    print("\n--- E03 LOO Robustness By Site (tau = 0 s) ---")
    print(rob_df[["site", "n", "v1_masked_n", "loo_robust_masked_n", "loo_sensitive_n",
                  "v1_masked_flips_out_n", "v1_unmasked_flips_in_n",
                  "loo_min_masked_n", "loo_max_masked_n", "rh_masked_n"]].to_string(index=False))

    print("\n--- E03 Layer-2 Temporal Masking Sensitivity (ALL 11,266 events across 8 probe configs) ---")
    print(probe_df[probe_df["site"] == "ALL"][
        ["probe_config", "e_nonneg_n", "l1_tau0_pct", "l2_any_n", "l2_any_pct_of_nonneg", "l2_ge60_pct_of_nonneg"]
    ].round(2).to_string(index=False))

    print("\n--- E04 2D Grid (ALL 11,266 events: Probe x Tau Masking %) ---")
    g_all = grid_df[grid_df["site"] == "ALL"].pivot(index="probe_config", columns="tau_s", values="masked_pct")
    print(g_all.round(2).to_string())

    print("\n--- E04 20-Cell Decomposition Summary ---")
    cols_d = ["site", "n", "always_masked_all20_pct", "always_unmasked_all20_pct",
              "probe_only_sensitive_pct", "lag_only_sensitive_pct",
              "both_probe_and_lag_sensitive_pct", "off_axis_interaction_only_pct"]
    print(decomp_df[cols_d].round(2).to_string(index=False))

    if len(step_rh_df):
        print("\n--- E03 Independent DB_supply_RH Step-Response Diagnostic (Isolated Aux Steps) ---")
        rh_sum = step_rh_df.groupby("site")[["d_avg_final_K", "d_rh_final_K", "gain_ratio", "frac30_avg", "frac30_rh", "frac60_avg", "frac60_rh"]].median()
        print(rh_sum.round(2).to_string())


if __name__ == "__main__":
    run_e03_e04()
