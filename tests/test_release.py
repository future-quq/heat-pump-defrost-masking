"""Validate public data and predictions without the original training machines."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from verify_release import ROOT, verify


def result(name):
    return pd.read_csv(ROOT / "results" / (name + ".csv"))


@pytest.fixture(scope="module")
def events():
    return pd.read_csv(ROOT / "data/processed/defrost_events.csv",
                       parse_dates=["start"]).set_index("event_id")


def test_inventory():
    verify()


def test_lag_and_uncertainty():
    lag = result("sprint2_lag").query("site == 'all' and window == 'defrost'").set_index("tau_s")
    assert lag.estimated_tau_s.eq(20).all()
    assert (100 * lag.loc[[0, 20], "mask_fraction"]).round(2).tolist() == [69.79, 68.33]
    scenarios = result("sprint3_uncertainty").query("metric == 'flip20_pct'")
    counts = scenarios.groupby(["error", "flow_fraction", "deltaT_K"]).draws
    assert len(scenarios) == 16 and counts.ngroups == 8
    assert counts.first().sum() == 2048 and counts.size().eq(2).all()
    bounds = scenarios.query("error == 'systematic' and flow_fraction == .1 and deltaT_K == .5")
    assert set(bounds.standby) == {"lo", "hi"}
    assert round(bounds.q025.min(), 2) == 65.85 and round(bounds.q975.max(), 2) == 71.71


def test_plot_inputs():
    cases = result("sprint2_cases").set_index(["event_id", "source"])
    curves = result("figure6_series")
    assert len(curves) == 60 and set(curves.event_id) == set(cases.index.get_level_values(0))
    for event, rows in curves.groupby("event_id"):
        np.testing.assert_array_equal(rows.time_s, np.arange(0, 600, 30))
        for key, column in [("true_", "delivery_kW"), ("pg_", "prediction_kW")]:
            assert 30 * rows[column].sum() == pytest.approx(cases.loc[(event, key), "total"], abs=.01)


def test_public_timestamps(events):
    assert result("sprint3_features").latest_s.dropna().max() == -30
    ledger = result("sprint3_temporal_ledger").set_index(["site", "K"])
    assert ledger.index.is_unique and len(ledger) == 60
    for site, rows in events.groupby("site"):
        starts = rows.start.sort_values()
        for k in [0, 5, 10, 20, 40, 80]:
            row = ledger.loc[(site, k)]
            test = starts
            if k:
                last = starts.iloc[k - 1]
                assert pd.Timestamp(row.last_cal_start) == last
                test = starts[starts > last + pd.Timedelta(minutes=80)]
            assert row.test_n == len(test) == row.n - k - row.purged
            assert pd.Timestamp(row.first_test_start) == test.iloc[0]


def test_strict_forecasts(events):
    table = result("sprint3_strict_pretrigger").set_index(["scheme", "model"])
    predictions = pd.read_csv(ROOT / "results/sprint3_predictions.csv.gz")
    groups = predictions.groupby(["scheme", "model"])
    assert table.index.is_unique and len(table) == 32 and set(table.index) == set(groups.groups)
    few = []
    for _, rows in events.groupby("site"):
        cutoff = rows.start.sort_values().iloc[19] + pd.Timedelta(minutes=80)
        few.extend(rows.index[rows.start > cutoff])
    winter = events.index[events.season == 2]
    expected = dict(LOSO=events.index, FewShot=few, S1_to_S2=winter, S1_to_S2_paired=winter)
    for key, pred in groups:
        pred = pred.set_index("event_id")
        assert pred.index.is_unique and set(pred.index) == set(expected[key[0]])
        obs = events.loc[pred.index]
        row = table.loc[key]
        assert row.n == len(obs) and row.n_rec == obs.rec_s.count()
        for target in ["del10_kJ", "deficit_kJ", "aux_peak_def_kW", "rec_s"]:
            assert np.isfinite(pred[target]).all()
            err = (obs[target] - pred[target]).abs().dropna()
            for stat, value in [("MAE", err.mean()), ("RMSE", np.sqrt((err**2).mean())),
                                ("P95", err.quantile(.95))]:
                assert value == pytest.approx(row[target + "_" + stat], abs=2e-5), (key, target, stat)
        if key[0] == "FewShot" and key[1] in {"PG-Decomp", "GBDT-Direct"}:
            error = (obs.del10_kJ - pred.del10_kJ).abs()
            reference = {"PG-Decomp": 1222.0, "GBDT-Direct": 1167.1}
            assert round(error.groupby(obs.site).mean().mean(), 1) == reference[key[1]]
        truth = obs.rec_onset_s <= 600
        assert f1_score(truth, pred.prob600 >= .5) == pytest.approx(row.F1, abs=1e-7)
        assert roc_auc_score(truth, pred.prob600) == pytest.approx(row.AUROC, abs=1e-6)


def test_workspace_isolation(tmp_path):
    from reproduce import ROOT, STAGES, prepare

    for forbidden in [ROOT / "never_create", tmp_path]:
        with pytest.raises(ValueError):
            prepare(forbidden)
    work = tmp_path / "isolated"
    prepare(work)
    assert not list((work / "results").rglob("*.csv"))
    assert not list((work / "data/processed").iterdir())
    assert not (work / "SHA256SUMS_RELEASE").exists()
    for stage in STAGES:
        for command in stage:
            script = work / command.split()[0]
            compile(script.read_bytes(), str(script), "exec")
