"""Phase 0.5 Part 2:
- E05b: Full 36-configuration factorial sensitivity grid (D_min x k_sigma x
  confirm_m x gate_type), strict separation of total / heat-burden / conditional
  heat-mode false-alarm rates, multi-trigger audit (first vs closest_to_tL vs
  strongest_confirmed) exposing mode-gating bias, and Site 12 forensic waveform audit.
- E05c: Placebo control comparing actual t_T - {30, 60} s against fixed offsets
  and exact within-(site, season) & within-(site, season, duration) matched-random
  lead expectations, with 1,000-draw site-event hierarchical cluster bootstrap 95% CIs.

Preserves all Phase 0 files untouched; writes strictly to results_p05/.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.v2_io import (
    V2_ROOT, SECOND_SEASON_SITES, DT,
    load_v1_primary, load_season_combined,
)
from experiments.e05_timing_negative_control import (
    RESPONSIVE_SITES, compute_detector_a_signals, trigger_mask,
    all_mode6_exclusion_mask, cluster_episodes,
)

OUT = V2_ROOT / "results_p05"
OUT.mkdir(parents=True, exist_ok=True)


def run_e05b_and_e05c() -> None:
    print("=== Running E05b (36-Config Factorial Grid, Multi-Trigger & Site 12 Audit) & E05c (Placebo) ===", flush=True)
    df, windows, _, _ = load_v1_primary()

    # Pre-load all 9 responsive sites x seasons once in memory
    cache = {}
    for site in RESPONSIVE_SITES:
        seasons = [1, 2] if site in SECOND_SEASON_SITES else [1]
        for s in seasons:
            raw = load_season_combined(site, s)
            temp = raw["T_ref_outdoor_clg_out"].to_numpy()
            power_odu = raw["power_total"].to_numpy()
            mode = raw["operating_mode"].to_numpy()
            freq = raw["inverter_freq"].to_numpy()
            B, D, S, sigma, gate_mode, gate_elec = compute_detector_a_signals(temp, power_odu, mode)
            excl = all_mode6_exclusion_mask(mode, pad_pre=20, pad_post=60)
            valid_nondef = (~excl) & np.isfinite(temp) & np.isfinite(power_odu) & np.isfinite(mode)
            in_heat = valid_nondef & np.isin(mode, [3, 5])
            sub_ss = df[(df["site"] == site) & (df["season"] == s)]
            pos_arr = raw.index.get_indexer(sub_ss["start"])
            n_arr = (sub_ss["duration_s"].to_numpy() // DT).astype(int)
            idx_arr = sub_ss.index.to_numpy()
            cache[(site, s)] = dict(
                temp=temp, power_odu=power_odu, mode=mode, freq=freq,
                D=D, S=S, sigma=sigma, gate_mode=gate_mode, gate_elec=gate_elec,
                valid_nondef=valid_nondef, in_heat=in_heat,
                valid_hours=float(valid_nondef.sum() * DT / 3600.0),
                heat_hours=float(in_heat.sum() * DT / 3600.0),
                pos_arr=pos_arr, n_arr=n_arr, idx_arr=idx_arr, sub_ss=sub_ss,
            )

    # ------------------------------------------------------------------
    # 1. E05b Part 1: Full 36-config factorial sensitivity grid (s_max fixed = -0.05 K/s)
    # ------------------------------------------------------------------
    grid_rows = []
    for gtype in ["mode", "elec"]:
        for d_min in [2.0, 3.0, 5.0]:
            for k_sig in [3.0, 4.0, 6.0]:
                for cm in [1, 2]:
                    tot_h = heat_h = 0.0
                    ep_tot = ep_cond_heat = 0
                    ev_tot = ev_det = ev_pre = ev_zero = ev_post = ev_multi = 0
                    leads = []
                    for (site, s), c in cache.items():
                        gate = c["gate_mode"] if gtype == "mode" else c["gate_elec"]
                        first_m, conf_m = trigger_mask(c["D"], c["S"], c["sigma"], gate, d_min, k_sig, -0.05, cm)
                        tot_h += c["valid_hours"]
                        heat_h += c["heat_hours"]

                        nd_hits = np.flatnonzero(conf_m & c["valid_nondef"])
                        nd_eps = cluster_episodes(nd_hits, gap_steps=20)
                        ep_tot += len(nd_eps)

                        # Strictly conditional false alarms: trigger occurs while mode in {3,5}
                        nd_heat_hits = np.flatnonzero(conf_m & c["in_heat"])
                        nd_heat_eps = cluster_episodes(nd_heat_hits, gap_steps=20)
                        ep_cond_heat += len(nd_heat_eps)

                        ev_tot += len(c["pos_arr"])
                        for pos, n_len in zip(c["pos_arr"], c["n_arr"]):
                            hi = min(n_len, 6) + 1
                            hits = np.flatnonzero(first_m[pos - 12 : pos + hi])
                            if len(hits):
                                ev_det += 1
                                if len(hits) >= 2:
                                    ev_multi += 1
                                lead_s = int((12 - hits[0]) * DT)
                                leads.append(lead_s)
                                if lead_s > 0:
                                    ev_pre += 1
                                elif lead_s == 0:
                                    ev_zero += 1
                                else:
                                    ev_post += 1

                    grid_rows.append(dict(
                        gate=gtype, d_min_K=d_min, k_sigma=k_sig, confirm_m=cm,
                        valid_nondef_hours=tot_h, active_heat_hours=heat_h,
                        fa_episodes_total=ep_tot,
                        fa_per_100h_nondef=100.0 * ep_tot / tot_h,
                        fa_per_100h_heat_burden=100.0 * ep_tot / heat_h,
                        fa_episodes_in_heat_mode=ep_cond_heat,
                        cond_fa_per_100h_in_heat=100.0 * ep_cond_heat / heat_h,
                        n_events=ev_tot, detected_n=ev_det,
                        coverage_pct=100.0 * ev_det / ev_tot,
                        multi_trigger_n=ev_multi,
                        pre_label_n=ev_pre, at_label_n=ev_zero, post_label_n=ev_post,
                        med_lead_s=float(np.median(leads)) if leads else np.nan,
                    ))

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(OUT / "e05b_factorial_36_grid.csv", index=False)
    print("\n--- E05b Factorial Grid (Selected Primary Slice: k_sigma = 4.0) ---")
    print(grid_df[grid_df["k_sigma"] == 4.0][
        ["gate", "d_min_K", "confirm_m", "fa_per_100h_nondef", "fa_per_100h_heat_burden",
         "cond_fa_per_100h_in_heat", "coverage_pct", "pre_label_n", "post_label_n", "multi_trigger_n", "med_lead_s"]
    ].round(2).to_string(index=False))

    # ------------------------------------------------------------------
    # 2. E05b Part 2: Multi-Trigger Selection Rule Comparison
    #    (mode_m1, elec_m1, elec_m2) x (first, closest_to_tL, strongest_confirmed)
    # ------------------------------------------------------------------
    mt_events = []
    for (site, s), c in cache.items():
        D, S, sig = c["D"], c["S"], c["sigma"]
        fm_mode1, _ = trigger_mask(D, S, sig, c["gate_mode"], 3.0, 4.0, -0.05, 1)
        fm_elec1, _ = trigger_mask(D, S, sig, c["gate_elec"], 3.0, 4.0, -0.05, 1)
        fm_elec2, _ = trigger_mask(D, S, sig, c["gate_elec"], 3.0, 4.0, -0.05, 2)
        fm_mode2, _ = trigger_mask(D, S, sig, c["gate_mode"], 3.0, 4.0, -0.05, 2)

        for idx, pos, n_len in zip(c["idx_arr"], c["pos_arr"], c["n_arr"]):
            hi = min(n_len, 6) + 1
            rec = dict(
                event_id=df.loc[idx, "event_id"], idx=int(idx),
                site=site, season=s, duration_s=int(n_len * DT),
            )
            for tag, fm, fm_conf in [
                ("mode_m1", fm_mode1, fm_mode2),
                ("elec_m1", fm_elec1, fm_elec2),
            ]:
                hits = np.flatnonzero(fm[pos - 12 : pos + hi])
                hits_c = np.flatnonzero(fm_conf[pos - 12 : pos + hi])
                rec[f"{tag}_n_hits"] = int(len(hits))
                if len(hits):
                    leads_h = (12 - hits) * DT  # positive = before t_L, negative = after t_L
                    rec[f"{tag}_first_lead_s"] = int(leads_h[0])
                    # closest_to_tL: prefer latest trigger <= t_L (lead >= 0) if any, else earliest > t_L
                    nonneg_h = leads_h[leads_h >= 0]
                    if len(nonneg_h):
                        rec[f"{tag}_closest_lead_s"] = int(nonneg_h[-1])
                    else:
                        rec[f"{tag}_closest_lead_s"] = int(leads_h[0])
                    # strongest_confirmed: steepest drop (most negative S) among confirmed hits (fallback to hits)
                    pool = hits_c if len(hits_c) else hits
                    slopes = S[pos - 12 + pool]
                    best_p = pool[int(np.argmin(slopes))]
                    rec[f"{tag}_strongest_lead_s"] = int((12 - best_p) * DT)
                else:
                    rec[f"{tag}_first_lead_s"] = np.nan
                    rec[f"{tag}_closest_lead_s"] = np.nan
                    rec[f"{tag}_strongest_lead_s"] = np.nan
            mt_events.append(rec)

    mt_df = pd.DataFrame(mt_events)
    mt_df.to_csv(OUT / "e05b_multitrigger_events.csv", index=False)

    mt_sum_rows = []
    for tag in ["mode_m1", "elec_m1"]:
        for rule in ["first", "closest", "strongest"]:
            col = f"{tag}_{rule}_lead_s"
            sub = mt_df[mt_df[col].notna()]
            leads_v = sub[col].to_numpy()
            mt_sum_rows.append(dict(
                detector=tag, rule=rule,
                detected_n=len(sub), multi_hit_n=int((mt_df[f"{tag}_n_hits"] >= 2).sum()),
                pre_label_n=int((leads_v > 0).sum()),
                at_label_n=int((leads_v == 0).sum()),
                post_label_n=int((leads_v < 0).sum()),
                med_lead_s=float(np.median(leads_v)),
                p25_lead_s=float(np.quantile(leads_v, 0.25)),
                p75_lead_s=float(np.quantile(leads_v, 0.75)),
                pct_ge_150s=100.0 * float((leads_v >= 150).mean()),
            ))
    mt_sum = pd.DataFrame(mt_sum_rows)
    mt_sum.to_csv(OUT / "e05b_multitrigger_summary.csv", index=False)
    print("\n--- E05b Multi-Trigger Rule & Mode-Gating Bias Summary (n=10,700) ---")
    print(mt_sum.round(2).to_string(index=False))

    # ------------------------------------------------------------------
    # 3. E05b Part 3: Dedicated Site 12 Forensic Audit (Why med lead = 180 s?)
    # ------------------------------------------------------------------
    # Ensemble median waveform from -360 s to +240 s around t_L at Site 12 vs Sites 1,2,5,7,10
    offsets = np.arange(-12, 9)  # -360 s to +240 s
    s12_rows = []
    for site_grp, site_list in [("Site_12", [12]), ("Other_8_Sites", [1, 2, 4, 5, 7, 8, 10, 11])]:
        t_out_mat, p_odu_mat, freq_mat, aux_mat, q_mat, mode_mat = [], [], [], [], [], []
        for s_id in site_list:
            for (st, se), c in cache.items():
                if st != s_id:
                    continue
                for idx, pos in zip(c["idx_arr"], c["pos_arr"]):
                    sl = slice(pos - 12, pos + 9)
                    t_out_mat.append(c["temp"][sl])
                    p_odu_mat.append(c["power_odu"][sl])
                    freq_mat.append(c["freq"][sl])
                    mode_mat.append(c["mode"][sl])
                    aux_mat.append(windows[idx, 120 - 12 : 120 + 9, 1])
                    q_mat.append(windows[idx, 120 - 12 : 120 + 9, 0])
        t_out_mat = np.array(t_out_mat)
        p_odu_mat = np.array(p_odu_mat)
        freq_mat = np.array(freq_mat)
        aux_mat = np.array(aux_mat)
        q_mat = np.array(q_mat)
        mode_mat = np.array(mode_mat)
        for oi, off in enumerate(offsets):
            s12_rows.append(dict(
                group=site_grp, n=len(t_out_mat), offset_s=int(off * DT),
                med_T_out_C=float(np.nanmedian(t_out_mat[:, oi])),
                med_p_odu_kW=float(np.nanmedian(p_odu_mat[:, oi])),
                med_freq_Hz=float(np.nanmedian(freq_mat[:, oi])),
                med_aux_kW=float(np.nanmedian(aux_mat[:, oi])),
                pct_aux_gt1=100.0 * float((aux_mat[:, oi] > 1.0).mean()),
                med_q_del_kW=float(np.nanmedian(q_mat[:, oi])),
                pct_mode3=100.0 * float((mode_mat[:, oi] == 3).mean()),
                pct_mode5=100.0 * float((mode_mat[:, oi] == 5).mean()),
                pct_mode6=100.0 * float((mode_mat[:, oi] == 6).mean()),
            ))
    s12_df = pd.DataFrame(s12_rows)
    s12_df.to_csv(OUT / "e05b_site12_forensic_waveforms.csv", index=False)
    print("\n--- E05b Site 12 Forensic Waveform (-360 s to +120 s around t_L) ---")
    print(s12_df[(s12_df["group"] == "Site_12") & (s12_df["offset_s"].between(-300, 120))][
        ["offset_s", "med_T_out_C", "med_p_odu_kW", "med_freq_Hz", "med_q_del_kW", "pct_aux_gt1", "pct_mode3", "pct_mode5", "pct_mode6"]
    ].round(2).to_string(index=False))

    # ------------------------------------------------------------------
    # 4. E05c: Placebo Control (Matched-Random Lead + 1,000-draw Site-Event Cluster Bootstrap)
    # ------------------------------------------------------------------
    print("\n=== Running E05c: Placebo Control & Hierarchical Cluster Bootstrap (1,000 draws) ===", flush=True)
    # Helper: given event indices `ev_idx` and their event-specific leads `leads_s` (in multiples of 30s),
    # compute exact analytical expectation of matched-random lead within strata `strata_cols`, plus cluster bootstrap CI
    aux_gt1_full = (windows[:, :, 1] > 1.0).astype(np.float64)  # (11266, 161)

    placebo_rows = []
    for cohort_name, lead_col in [
        ("mode_m1_first", "mode_m1_first_lead_s"),
        ("elec_m1_first", "elec_m1_first_lead_s"),
        ("elec_m1_closest", "elec_m1_closest_lead_s"),
        ("elec_m1_strongest", "elec_m1_strongest_lead_s"),
    ]:
        sub = mt_df[mt_df[lead_col].notna()].copy().reset_index(drop=True)
        sub["dur_bin"] = np.where(sub["duration_s"] <= 150, "<=150s",
                                  np.where(sub["duration_s"] <= 270, "180-270s", ">=300s"))
        ev_ix = sub["idx"].to_numpy()
        leads_step = (sub[lead_col].to_numpy() // DT).astype(int)  # positive = before t_L

        # Fixed cutoffs on this exact cohort
        fixed_stats = {}
        for c_s in [30, 60, 90, 120, 180]:
            fixed_stats[f"fixed_tL_m{c_s}_pct"] = 100.0 * float(aux_gt1_full[ev_ix, 120 - c_s // DT].mean())

        for extra_s in [30, 60]:
            extra_st = extra_s // DT
            # Actual t_T - extra_s -> tensor index = 120 - leads_step - extra_st
            t_idx = np.clip(120 - leads_step - extra_st, 0, 160)
            actual_vec = aux_gt1_full[ev_ix, t_idx]

            # Exact analytical expectation under within-(site, season) random permutation of leads
            # For event i in stratum g: E_rand[y_i] = mean_{j in g} aux_gt1[ev_ix[i], 120 - leads_step[j] - extra_st]
            rand_ss_vec = np.empty(len(sub), dtype=np.float64)
            for (_, _), g in sub.groupby(["site", "season"]):
                g_pos = g.index.to_numpy()
                g_ev = ev_ix[g_pos]
                g_leads = leads_step[g_pos]
                # Unique leads and their weights inside stratum g -> exact O(n_g * n_unique_leads)
                u_l, cnts = np.unique(g_leads, return_counts=True)
                w = cnts / float(len(g_leads))
                cols = np.clip(120 - u_l - extra_st, 0, 160)
                rand_ss_vec[g_pos] = aux_gt1_full[g_ev[:, None], cols[None, :]] @ w

            # Post-hoc duration-matched control: within-(site, season, dur_bin)
            rand_ssd_vec = np.empty(len(sub), dtype=np.float64)
            for (_, _, _), g in sub.groupby(["site", "season", "dur_bin"]):
                g_pos = g.index.to_numpy()
                g_ev = ev_ix[g_pos]
                g_leads = leads_step[g_pos]
                u_l, cnts = np.unique(g_leads, return_counts=True)
                w = cnts / float(len(g_leads))
                cols = np.clip(120 - u_l - extra_st, 0, 160)
                rand_ssd_vec[g_pos] = aux_gt1_full[g_ev[:, None], cols[None, :]] @ w

            diff_ss = 100.0 * (actual_vec - rand_ss_vec)      # negative = actual proxy reduces aux% below matched-random
            diff_ssd = 100.0 * (actual_vec - rand_ssd_vec)

            # 1,000-draw hierarchical site-event cluster bootstrap (resample sites, then events within site)
            rng = np.random.default_rng(202605)
            site_groups = {st: g.index.to_numpy() for st, g in sub.groupby("site")}
            site_ids = sorted(site_groups.keys())
            n_sites = len(site_ids)
            boot_diff_ss = np.empty(1000, dtype=np.float64)
            boot_diff_ssd = np.empty(1000, dtype=np.float64)
            boot_eqsite_diff_ss = np.empty(1000, dtype=np.float64)
            for b in range(1000):
                drawn_sites = rng.choice(site_ids, size=n_sites, replace=True)
                num_ss = num_ssd = denom = 0.0
                site_means = []
                for ds in drawn_sites:
                    ix_s = site_groups[ds]
                    pick = rng.choice(ix_s, size=len(ix_s), replace=True)
                    num_ss += float(diff_ss[pick].sum())
                    num_ssd += float(diff_ssd[pick].sum())
                    denom += len(pick)
                    site_means.append(float(diff_ss[pick].mean()))
                boot_diff_ss[b] = num_ss / denom
                boot_diff_ssd[b] = num_ssd / denom
                boot_eqsite_diff_ss[b] = float(np.mean(site_means))

            eq_actual = float(np.mean([100.0 * actual_vec[site_groups[st]].mean() for st in site_ids]))
            eq_rand = float(np.mean([100.0 * rand_ss_vec[site_groups[st]].mean() for st in site_ids]))

            placebo_rows.append(dict(
                cohort=cohort_name, n=len(sub), extra_offset_s=extra_s,
                **fixed_stats,
                actual_tT_pct=100.0 * float(actual_vec.mean()),
                matched_rand_ss_pct=100.0 * float(rand_ss_vec.mean()),
                diff_vs_rand_ss_pp=float(diff_ss.mean()),
                ci95_lo_ss_pp=float(np.quantile(boot_diff_ss, 0.025)),
                ci95_hi_ss_pp=float(np.quantile(boot_diff_ss, 0.975)),
                matched_rand_ssd_pct=100.0 * float(rand_ssd_vec.mean()),
                diff_vs_rand_ssd_pp=float(diff_ssd.mean()),
                ci95_lo_ssd_pp=float(np.quantile(boot_diff_ssd, 0.025)),
                ci95_hi_ssd_pp=float(np.quantile(boot_diff_ssd, 0.975)),
                eqsite_actual_pct=eq_actual,
                eqsite_rand_ss_pct=eq_rand,
                eqsite_diff_ss_pp=eq_actual - eq_rand,
                eqsite_ci95_lo_pp=float(np.quantile(boot_eqsite_diff_ss, 0.025)),
                eqsite_ci95_hi_pp=float(np.quantile(boot_eqsite_diff_ss, 0.975)),
            ))

    pl_df = pd.DataFrame(placebo_rows)
    pl_df.to_csv(OUT / "e05c_placebo_bootstrap.csv", index=False)
    print("\n--- E05c Placebo Control Summary (Actual t_T - c vs Matched-Random Lead, 1,000 Cluster Bootstrap) ---")
    print(pl_df[["cohort", "n", "extra_offset_s", "fixed_tL_m30_pct", "fixed_tL_m60_pct",
                 "matched_rand_ss_pct", "actual_tT_pct", "diff_vs_rand_ss_pp",
                 "ci95_lo_ss_pp", "ci95_hi_ss_pp", "eqsite_diff_ss_pp",
                 "eqsite_ci95_lo_pp", "eqsite_ci95_hi_pp"]].round(2).to_string(index=False))


if __name__ == "__main__":
    run_e05b_and_e05c()
