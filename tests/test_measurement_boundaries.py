"""Offline verification tests for the 54 frozen measurement-boundary audit tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from verify_release import ROOT

MB = ROOT / "measurement_boundaries"
P0 = MB / "results"
P05 = MB / "results_p05"
P06 = MB / "results_p1_e06_1"
P07 = MB / "results_p1_e07"


def test_dynamic_qc_and_latent_convention():
    lat = pd.read_csv(P05 / "qc_latent_all_modes_summary.csv").set_index("mode")
    for mode in (3, 5, 6):
        assert int(lat.loc[mode, "n_nonzero"]) == 0
    assert int(lat.loc[7, "n_nonzero"]) == 33124
    assert round(float(lat.loc[7, "frac_nonzero_pct"]), 2) == 87.93

    win = pd.read_csv(P05 / "qc_fixed_vs_endpad_window.csv")
    assert int(win["decision_changed"].sum()) == 0

    dew = pd.read_csv(P05 / "qc_indoor_coil_dewpoint_check.csv").set_index("site")
    for site in (1, 2):
        assert float(dew.loc[site, "pct_mid_below_dew"]) == 0.0


def test_indoor_coil_persistence_monotonicity():
    p = pd.read_csv(P05 / "e02b_persistence_summary.csv")
    assert (p["mid_2K_ge1_n"] >= p["mid_2K_consec2_n"]).all()
    assert (p["mid_2K_consec2_n"] >= p["mid_2K_consec3_n"]).all()

    s1 = p[(p.group_type == "by_stratum") & (p.site == 1) & (p.stratum == "masked_v1")].iloc[0]
    s2 = p[(p.group_type == "by_stratum") & (p.site == 2) & (p.stratum == "masked_v1")].iloc[0]
    assert round(float(s1.mid_2K_ge1_pct), 2) == 100.00
    assert round(float(s1.mid_2K_consec2_pct), 2) == 93.52
    assert round(float(s2.mid_2K_ge1_pct), 2) == 92.01
    assert round(float(s2.mid_2K_consec2_pct), 2) == 46.28


def test_full_20cell_spatial_lag_identifiability():
    dec = pd.read_csv(P05 / "e04b_full_grid_decomposition.csv").set_index("site")
    all_row = dec.loc["ALL_EVENT_WEIGHTED"]
    parts = (
        int(all_row.always_masked_n)
        + int(all_row.always_unmasked_n)
        + int(all_row.probe_only_n)
        + int(all_row.lag_only_n)
        + int(all_row.dual_factor_n)
    )
    assert parts == int(all_row.n) == 11266
    assert round(float(all_row.always_masked_pct), 2) == 44.50
    assert round(float(all_row.always_unmasked_pct), 2) == 19.71
    assert round(float(all_row.probe_only_pct), 2) == 15.70
    assert round(float(all_row.lag_only_pct), 2) == 0.61
    assert round(float(all_row.dual_factor_pct), 2) == 19.48

    tau_df = pd.read_csv(P05 / "e04b_probe_sensitivity_vs_tau.csv").set_index("tau_s")
    assert list(tau_df["probe_sens_all_n"]) == [2185, 2447, 2574, 2916, 3041]

    ev_df = pd.read_csv(P05 / "e04b_full_grid_events.csv")
    assert len(ev_df) == 11266
    part_sum = (
        ev_df["always_masked"].astype(int)
        + ev_df["always_unmasked"].astype(int)
        + ev_df["probe_only"].astype(int)
        + ev_df["lag_only"].astype(int)
        + ev_df["dual_factor"].astype(int)
    )
    assert (part_sum == 1).all()
    assert int(ev_df["always_masked"].sum()) == 5013
    assert int(ev_df["dual_factor"].sum()) == 2195


def test_negative_controls_placebo_and_falsification():
    fg = pd.read_csv(P05 / "e05b_factorial_36_grid.csv")
    assert len(fg) == 36
    m2 = fg[(fg.gate == "mode") & (fg.d_min_K == 3.0) & (fg.k_sigma == 4.0) & (fg.confirm_m == 2)].iloc[0]
    e2 = fg[(fg.gate == "elec") & (fg.d_min_K == 3.0) & (fg.k_sigma == 4.0) & (fg.confirm_m == 2)].iloc[0]
    assert round(float(m2.cond_fa_per_100h_in_heat), 2) == 3.12
    assert round(float(e2.cond_fa_per_100h_in_heat), 2) == 3.19

    loso = pd.read_csv(P05 / "e05c_leave_one_site_out.csv")
    e60 = loso[(loso.cohort == "elec_m1_first") & (loso.offset_s == 60) & (loso.dropped_site != "NONE")]
    assert len(e60) == 9 and (e60["diff_ew_pp"] < 0).all()

    syn = pd.read_csv(P05 / "e05d_synthetic_lag_recovery.csv")
    s1_syn = syn[syn["site"] == 1]
    assert float(s1_syn["recovery_error_s"].abs().max()) <= 0.2


def test_zero_overlap_and_forecasting_benchmarks():
    ov = pd.read_csv(P06 / "e06_1_zero_overlap_audit.csv")
    strict = ov[ov["strict_pre_target"]]
    assert len(strict) == 21
    for col in ("overlap_YL_n", "overlap_ref_YL_n", "overlap_YT_n", "overlap_ref_YT_n"):
        assert int(strict[col].sum()) == 0

    e07 = pd.read_csv(P07 / "e07_all_metrics.csv")
    assert len(e07) == 650
    assert np.isfinite(e07[["Y_MAE_ew", "Y_MAE_eq", "G_MAE_ew", "G_MAE_eq"]].to_numpy()).all()

    zs30 = float(e07[(e07.experiment == "A1_fixed_ladder") & (e07.cutoff == "tL_m30") & (e07.scheme == "LOSO_ZeroShot") & (e07.model == "GBDT-Direct")].iloc[0].Y_MAE_ew)
    zs180 = float(e07[(e07.experiment == "A1_fixed_ladder") & (e07.cutoff == "tL_m180") & (e07.scheme == "LOSO_ZeroShot") & (e07.model == "GBDT-Direct")].iloc[0].Y_MAE_ew)
    assert round(zs30 - zs180, 1) == 420.3

    proj = e07[(e07.experiment == "A1_fixed_ladder") & (e07.cutoff == "tL_m30") & (e07.scheme == "LOSO_K20") & (e07.model == "GBDT+Offset+Proj (K20)")].iloc[0]
    assert float(proj.viol_pct) == 0.0

    # Check offline Fig 2(a) case waveform integrity
    wf = pd.read_csv(P0 / "fig2a_site02_case_waveform.csv")
    assert len(wf) == 20 and wf["event_id"].nunique() == 1
    assert wf["T_ref_indoor_mid"].min() < wf["DB_return"].min() - 10.0
