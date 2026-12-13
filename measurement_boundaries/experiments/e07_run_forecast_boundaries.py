"""Phase 1 — E07: Information-Boundary, Placebo, Alignment, and Cross-Logger
Misalignment Forecasting Experiments (A1, A2, A3, B, C1, C2).

Strictly consumes verified zero-overlap E06.1 feature caches ONLY.
Preserves V1-faithful core model family without hyperparameter fishing:
  - Fixed-Derate (zero-shot & K=20 offset)
  - GBDT-Direct (zero-shot, K=20 site-bias offset, & posterior Euclidean projection)
  - PG-Decomp (zero-shot, K=20 site-bias offset, & K=20 branch calibration)

Evaluates Zero-Shot LOSO, Cross-Winter (S1->S2), and Early Few-Shot LOSO (K=20)
with strict full-window purge, reporting BOTH event-weighted and equal-site MAE,
energy-balance violations, and 1,000-draw site-event cluster bootstrap 95% CIs.

Outputs strictly to HeatPumpDefrost_V2/results_p1_e07/.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.v2_io import V2_ROOT, V1_ROOT, LOCAL_BASE, DT, lag_filter

RES_E06 = V2_ROOT / "results_p1_e06_1"
FEAT_DIR = LOCAL_BASE / "v2_features_e06_1"
OUT = V2_ROOT / "results_p1_e07"
OUT.mkdir(parents=True, exist_ok=True)

# Feature index constants from E06.1 FEATURE_NAMES
IDX_PRE_KW = 0
IDX_RATED = 11


def estimate_fold_tau(steps_df: pd.DataFrame, train_global_idx: np.ndarray) -> int:
    """Exact V1 fold-internal thermal lag estimation restricted strictly to training events."""
    sub = steps_df[steps_df["row"].isin(train_global_idx)]
    if len(sub) < 10:
        return 30
    cols = [c for c in sub.columns if c.startswith("t") and c[1:].isdigit()]
    med = sub[cols].median()
    return int(med.idxmin()[1:])


def fit_predict_fixed_derate(
    X_tr: np.ndarray, site_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray
) -> np.ndarray:
    """Exact V1 Fixed-Derate: site-median-of-medians retention ratio on training sites only."""
    pre_tr = X_tr[:, IDX_PRE_KW]
    ratio = Y_tr / (600.0 * pre_tr)
    ret = float(np.clip(pd.Series(ratio).groupby(site_tr).median().median(), 0.0, 1.0))
    pre_te = X_te[:, IDX_PRE_KW]
    y_hat = 600.0 * ret * pre_te
    g_hat = np.maximum(0.0, 600.0 * pre_te - y_hat)
    return np.column_stack([y_hat, g_hat])


def fit_predict_gbdt(X_tr: np.ndarray, YG_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Exact V1 GBDT-Direct hyperparameters (HistGradientBoostingRegressor)."""
    preds = []
    for j in range(2):
        mdl = HistGradientBoostingRegressor(
            max_iter=140, learning_rate=0.065, max_leaf_nodes=23,
            min_samples_leaf=25, l2_regularization=1.0,
            early_stopping=False, random_state=730,
        )
        preds.append(mdl.fit(X_tr, YG_tr[:, j]).predict(X_te))
    out = np.column_stack(preds)
    out[:, 1] = np.maximum(0.0, out[:, 1])
    return out


def project_energy_balance(pred_yg: np.ndarray, base_kJ: np.ndarray) -> np.ndarray:
    """Exact V1 orthogonal Euclidean projection onto Y + G >= B_base (with G >= 0)."""
    out = pred_yg.copy()
    out[:, 1] = np.maximum(0.0, out[:, 1])
    viol = np.maximum(0.0, base_kJ - out[:, 0] - out[:, 1])
    out[:, 0] += 0.5 * viol
    out[:, 1] += 0.5 * viol
    return out


def fit_extratrees(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, seed: int) -> np.ndarray:
    """Exact V1 ExtraTreesRegressor hyperparameters with target standardization."""
    mean = Y_tr.mean(axis=0)
    sd = np.clip(Y_tr.std(axis=0), 0.001, None)
    target = (Y_tr - mean) / sd
    if Y_tr.shape[1] == 1:
        target = target.ravel()
    mdl = ExtraTreesRegressor(
        n_estimators=72, min_samples_leaf=6, max_features=0.5,
        max_depth=17, n_jobs=-1, random_state=seed,
    )
    return mdl.fit(X_tr, target).predict(X_te).reshape(len(X_te), -1) * sd + mean


def compose_pg(
    hp: np.ndarray, fan: np.ndarray, aux: np.ndarray,
    base_kW: np.ndarray, rated_kW: np.ndarray, prior_strip: np.ndarray, tau: int
) -> np.ndarray:
    """Exact V1 PG-Decomp synthesis: clipped aux/fan, lagged strip release, positive-part deficit."""
    a = np.clip(aux, 0.0, rated_kW[:, None])
    f = np.maximum(0.0, fan)
    pre = np.clip(prior_strip, 0.0, rated_kW[:, None])
    emit, _ = lag_filter(np.column_stack([pre, a]), tau)
    b = base_kW[:, None]
    q = b + hp + f + emit[:, -20:]
    net = q.sum(axis=1) * DT
    gap = np.maximum(0.0, b - q).sum(axis=1) * DT
    return np.column_stack([net, gap])


def fit_predict_pg(
    X_tr: np.ndarray, P_tr: np.ndarray, q_tr: np.ndarray, fan_tr: np.ndarray, strip_tr: np.ndarray,
    X_te: np.ndarray, P_te: np.ndarray, tau: int
) -> tuple[np.ndarray, dict]:
    """Fit exact V1 PG-Decomp branches strictly on training fold and synthesize test predictions."""
    rated_tr = X_tr[:, IDX_RATED]
    rated_te = X_te[:, IDX_RATED]
    pre_tr = X_tr[:, IDX_PRE_KW]
    pre_te = X_te[:, IDX_PRE_KW]

    # Latent training branch decomposition (strictly on training set!)
    emitted_tr, _ = lag_filter(np.column_stack([np.clip(P_tr, 0.0, rated_tr[:, None]), strip_tr]), tau)
    hp_tr = q_tr - fan_tr - emitted_tr[:, -20:] - pre_tr[:, None]
    aux_norm_tr = strip_tr / rated_tr[:, None]
    resp_tr = np.column_stack([aux_norm_tr, fan_tr])

    hp_hat = fit_extratrees(X_tr, hp_tr, X_te, seed=730)
    af_hat = fit_extratrees(X_tr, resp_tr, X_te, seed=731)
    aux_hat = af_hat[:, :20] * rated_te[:, None]
    fan_hat = af_hat[:, 20:40]

    pred = compose_pg(hp_hat, fan_hat, aux_hat, pre_te, rated_te, P_te, tau)
    bundle = dict(hp=hp_hat, fan=fan_hat, aux=aux_hat, base=pre_te, rated=rated_te, prior=P_te, tau=tau)
    return pred, bundle


def calibrate_pg_branch(
    bundle: dict, cal_local_idx: np.ndarray,
    q_te: np.ndarray, fan_te: np.ndarray, strip_te: np.ndarray
) -> np.ndarray:
    """Exact V1 K=20 branch-level calibration with 0.8 shrinkage using ONLY calibration indices."""
    tau = bundle["tau"]
    rated = bundle["rated"]
    base = bundle["base"]
    prior = bundle["prior"]
    # Compute true latent branches ONLY for the K=20 calibration events
    c = cal_local_idx
    emit_c, _ = lag_filter(np.column_stack([np.clip(prior[c], 0.0, rated[c, None]), strip_te[c]]), tau)
    hp_c = q_te[c] - fan_te[c] - emit_c[:, -20:] - base[c, None]

    hp_adj = bundle["hp"] + 0.8 * np.mean(hp_c - bundle["hp"][c], axis=0, keepdims=True)
    fan_adj = bundle["fan"] + 0.8 * np.mean(fan_te[c] - bundle["fan"][c], axis=0, keepdims=True)
    aux_adj = bundle["aux"] + 0.8 * np.mean(strip_te[c] - bundle["aux"][c], axis=0, keepdims=True)
    return compose_pg(hp_adj, fan_adj, aux_adj, base, rated, prior, tau)


def compute_purged_k20_splits(
    tgt: pd.DataFrame,
    cohort_idx: np.ndarray,
    cpos_dict: dict[str, np.ndarray],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """For each site in cohort_idx, return earliest K=20 calibration indices (global) and
    strictly non-overlapping test indices (global) shared identically across ALL cutoffs in cpos_dict.
    """
    cal_by_site: dict[int, np.ndarray] = {}
    test_by_site: dict[int, np.ndarray] = {}
    sites = sorted(tgt.loc[cohort_idx, "site"].unique())
    for s in sites:
        s_ix = cohort_idx[tgt.loc[cohort_idx, "site"].to_numpy() == s]
        order = np.argsort(tgt.loc[s_ix, "start"].to_numpy())
        s_ix = s_ix[order]
        cal = s_ix[:20]
        last_cal = cal[-1]
        last_cal_season = int(tgt.loc[last_cal, "season"])
        last_cal_end_pos = int(tgt.loc[last_cal, "tL_pos"]) + 40  # +20 min recovery window end
        t_cut = tgt.loc[last_cal, "start"] + pd.Timedelta(minutes=95)
        same_season = tgt.loc[s_ix, "season"].to_numpy() == last_cal_season

        keep = tgt.loc[s_ix, "start"].to_numpy() > t_cut.to_datetime64()
        for cname, cpos_arr in cpos_dict.items():
            hist_first = cpos_arr[s_ix] - 119
            keep &= (~same_season) | (hist_first > last_cal_end_pos)
        cal_by_site[int(s)] = cal
        test_by_site[int(s)] = s_ix[keep]
    return cal_by_site, test_by_site


def summarize_predictions(
    pred_dict: dict[str, np.ndarray],
    truth_yg: np.ndarray,
    sites: np.ndarray,
    base_kJ: np.ndarray,
    meta: dict,
) -> list[dict]:
    """Compute event-weighted & equal-site MAE, plus energy-balance violation metrics."""
    rows = []
    uniq_sites = sorted(np.unique(sites))
    for mname, pred in pred_dict.items():
        err_y = np.abs(pred[:, 0] - truth_yg[:, 0])
        err_g = np.abs(pred[:, 1] - truth_yg[:, 1])
        viol = np.maximum(0.0, base_kJ - pred[:, 0] - pred[:, 1])
        eq_y = float(np.mean([err_y[sites == s].mean() for s in uniq_sites]))
        eq_g = float(np.mean([err_g[sites == s].mean() for s in uniq_sites]))
        rows.append(dict(
            **meta, model=mname, n=len(truth_yg), n_sites=len(uniq_sites),
            Y_MAE_ew=float(err_y.mean()), G_MAE_ew=float(err_g.mean()),
            Y_MAE_eq=eq_y, G_MAE_eq=eq_g,
            viol_pct=100.0 * float((viol > 1e-6).mean()),
            mean_viol_kJ=float(viol.mean()),
        ))
    return rows


def cluster_bootstrap_contrast(
    err_a: np.ndarray, err_b: np.ndarray, sites: np.ndarray, n_boot: int = 1000, seed: int = 202607
) -> dict:
    """1,000-draw hierarchical site-event cluster bootstrap for paired MAE contrast (err_a - err_b).
    Negative diff means A has LOWER error than B.
    """
    diff = err_a - err_b
    uniq_sites = sorted(np.unique(sites))
    site_ix = {s: np.flatnonzero(sites == s) for s in uniq_sites}
    n_s = len(uniq_sites)
    rng = np.random.default_rng(seed)

    b_ew = np.empty(n_boot, dtype=np.float64)
    b_eq = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        drawn = rng.choice(uniq_sites, size=n_s, replace=True)
        tot_d = 0.0
        tot_n = 0
        s_means = []
        for ds in drawn:
            ix = site_ix[ds]
            pk = rng.choice(ix, size=len(ix), replace=True)
            vals = diff[pk]
            tot_d += float(vals.sum())
            tot_n += len(pk)
            s_means.append(float(vals.mean()))
        b_ew[b] = tot_d / tot_n
        b_eq[b] = float(np.mean(s_means))

    eq_pt = float(np.mean([diff[site_ix[s]].mean() for s in uniq_sites]))
    return dict(
        diff_ew=float(diff.mean()),
        ci95_lo_ew=float(np.quantile(b_ew, 0.025)),
        ci95_hi_ew=float(np.quantile(b_ew, 0.975)),
        diff_eq=eq_pt,
        ci95_lo_eq=float(np.quantile(b_eq, 0.025)),
        ci95_hi_eq=float(np.quantile(b_eq, 0.975)),
    )


def evaluate_cutoff(
    X_all: np.ndarray,
    P_all: np.ndarray,
    YG_all: np.ndarray,
    q_traj: np.ndarray,
    fan_traj: np.ndarray,
    strip_traj: np.ndarray,
    tgt: pd.DataFrame,
    steps_df: pd.DataFrame,
    cohort_idx: np.ndarray,
    cal_by_site: dict[int, np.ndarray],
    test_by_site: dict[int, np.ndarray],
    meta_base: dict,
    alt_YG_all: np.ndarray | None = None,
    alt_label: str | None = None,
) -> tuple[list[dict], dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Run Zero-Shot LOSO, Cross-Winter (S1->S2), and Early Few-Shot LOSO (K=20) on a single cutoff."""
    sites_all = tgt["site"].to_numpy()
    seasons_all = tgt["season"].to_numpy()
    uniq_sites = sorted(np.unique(sites_all[cohort_idx]))

    # Containers aligned to cohort_idx order for LOSO Zero-Shot
    n_c = len(cohort_idx)
    g2c = {int(g): i for i, g in enumerate(cohort_idx)}
    loso_preds = {
        "Fixed-Derate": np.empty((n_c, 2), dtype=np.float64),
        "GBDT-Direct": np.empty((n_c, 2), dtype=np.float64),
        "GBDT+Projection": np.empty((n_c, 2), dtype=np.float64),
        "PG-Decomp": np.empty((n_c, 2), dtype=np.float64),
    }

    # Containers for K=20 purged test cohort
    k20_test_global = np.concatenate([test_by_site[s] for s in uniq_sites])
    n_k20 = len(k20_test_global)
    k20_preds = {
        "Fixed-Derate (K20)": np.empty((n_k20, 2), dtype=np.float64),
        "GBDT+Offset (K20)": np.empty((n_k20, 2), dtype=np.float64),
        "GBDT+Offset+Proj (K20)": np.empty((n_k20, 2), dtype=np.float64),
        "PG+Offset (K20)": np.empty((n_k20, 2), dtype=np.float64),
        "PG-Decomp (K20 Branch)": np.empty((n_k20, 2), dtype=np.float64),
    }
    k20_cursor = 0

    for s in uniq_sites:
        te_g = cohort_idx[sites_all[cohort_idx] == s]
        tr_g = cohort_idx[sites_all[cohort_idx] != s]
        tau = estimate_fold_tau(steps_df, tr_g)

        X_tr, X_te = X_all[tr_g], X_all[te_g]
        P_tr, P_te = P_all[tr_g], P_all[te_g]
        YG_tr, YG_te = YG_all[tr_g], YG_all[te_g]
        base_te_kJ = 600.0 * X_te[:, IDX_PRE_KW]

        p_fix = fit_predict_fixed_derate(X_tr, sites_all[tr_g], YG_tr[:, 0], X_te)
        p_gb = fit_predict_gbdt(X_tr, YG_tr, X_te)
        p_gb_proj = project_energy_balance(p_gb, base_te_kJ)
        p_pg, bundle = fit_predict_pg(
            X_tr, P_tr, q_traj[tr_g], fan_traj[tr_g], strip_traj[tr_g], X_te, P_te, tau
        )

        # Store Zero-Shot LOSO predictions
        c_locs = np.array([g2c[int(g)] for g in te_g])
        loso_preds["Fixed-Derate"][c_locs] = p_fix
        loso_preds["GBDT-Direct"][c_locs] = p_gb
        loso_preds["GBDT+Projection"][c_locs] = p_gb_proj
        loso_preds["PG-Decomp"][c_locs] = p_pg

        # Early K=20 calibration on chronological earliest K=20 of held-out site s
        g2te = {int(g): i for i, g in enumerate(te_g)}
        cal_loc = np.array([g2te[int(g)] for g in cal_by_site[s]])
        test_loc = np.array([g2te[int(g)] for g in test_by_site[s]])
        n_te_s = len(test_loc)
        sl_k = slice(k20_cursor, k20_cursor + n_te_s)

        def bias_cal(p_arr: np.ndarray) -> np.ndarray:
            off = 0.8 * np.mean(YG_te[cal_loc] - p_arr[cal_loc], axis=0, keepdims=True)
            out = p_arr + off
            out[:, 1] = np.maximum(0.0, out[:, 1])
            return out

        k20_fix = bias_cal(p_fix)[test_loc]
        k20_gb = bias_cal(p_gb)[test_loc]
        k20_gb_proj = project_energy_balance(k20_gb, base_te_kJ[test_loc])
        k20_pg_off = bias_cal(p_pg)[test_loc]
        k20_pg_br = calibrate_pg_branch(bundle, cal_loc, q_traj[te_g], fan_traj[te_g], strip_traj[te_g])[test_loc]

        k20_preds["Fixed-Derate (K20)"][sl_k] = k20_fix
        k20_preds["GBDT+Offset (K20)"][sl_k] = k20_gb
        k20_preds["GBDT+Offset+Proj (K20)"][sl_k] = k20_gb_proj
        k20_preds["PG+Offset (K20)"][sl_k] = k20_pg_off
        k20_preds["PG-Decomp (K20 Branch)"][sl_k] = k20_pg_br
        k20_cursor += n_te_s

    assert k20_cursor == n_k20

    # Cross-Winter (Season 1 -> Season 2)
    tr_w = cohort_idx[seasons_all[cohort_idx] == 1]
    te_w = cohort_idx[seasons_all[cohort_idx] == 2]
    tau_w = estimate_fold_tau(steps_df, tr_w)
    base_w_kJ = 600.0 * X_all[te_w, IDX_PRE_KW]
    cw_fix = fit_predict_fixed_derate(X_all[tr_w], sites_all[tr_w], YG_all[tr_w, 0], X_all[te_w])
    cw_gb = fit_predict_gbdt(X_all[tr_w], YG_all[tr_w], X_all[te_w])
    cw_gb_proj = project_energy_balance(cw_gb, base_w_kJ)
    cw_pg, _ = fit_predict_pg(
        X_all[tr_w], P_all[tr_w], q_traj[tr_w], fan_traj[tr_w], strip_traj[tr_w],
        X_all[te_w], P_all[te_w], tau_w,
    )
    cw_preds = {
        "Fixed-Derate": cw_fix,
        "GBDT-Direct": cw_gb,
        "GBDT+Projection": cw_gb_proj,
        "PG-Decomp": cw_pg,
    }

    rows = []
    rows.extend(summarize_predictions(loso_preds, YG_all[cohort_idx], sites_all[cohort_idx], 600.0 * X_all[cohort_idx, IDX_PRE_KW], {**meta_base, "scheme": "LOSO_ZeroShot"}))
    rows.extend(summarize_predictions(cw_preds, YG_all[te_w], sites_all[te_w], base_w_kJ, {**meta_base, "scheme": "CrossWinter"}))
    rows.extend(summarize_predictions(k20_preds, YG_all[k20_test_global], sites_all[k20_test_global], 600.0 * X_all[k20_test_global, IDX_PRE_KW], {**meta_base, "scheme": "LOSO_K20"}))

    # Optional secondary target evaluation (e.g., G_T^(L) alongside primary G_T^(T) in Exp B)
    if alt_YG_all is not None and alt_label is not None:
        m_alt = {**meta_base, "target_def": alt_label}
        rows.extend(summarize_predictions(loso_preds, alt_YG_all[cohort_idx], sites_all[cohort_idx], 600.0 * X_all[cohort_idx, IDX_PRE_KW], {**m_alt, "scheme": "LOSO_ZeroShot"}))
        rows.extend(summarize_predictions(cw_preds, alt_YG_all[te_w], sites_all[te_w], base_w_kJ, {**m_alt, "scheme": "CrossWinter"}))
        rows.extend(summarize_predictions(k20_preds, alt_YG_all[k20_test_global], sites_all[k20_test_global], 600.0 * X_all[k20_test_global, IDX_PRE_KW], {**m_alt, "scheme": "LOSO_K20"}))

    saved_preds = {"LOSO_ZeroShot": loso_preds, "CrossWinter": cw_preds, "LOSO_K20": k20_preds}
    saved_idx = {"LOSO_ZeroShot": cohort_idx, "CrossWinter": te_w, "LOSO_K20": k20_test_global}
    return rows, saved_preds, saved_idx


def run_e07() -> None:
    t0 = time.time()
    print("=== Running E07: Information Boundaries, Placebo, Alignment & Cross-Logger Sensitivity ===", flush=True)
    tgt = pd.read_csv(RES_E06 / "e06_1_targets_and_cohorts.csv", parse_dates=["start"])
    steps_df = pd.read_csv(V1_ROOT / "results/sprint2_steps.csv")
    z_ab = np.load(FEAT_DIR / "e06_1_features_AB.npz", allow_pickle=False)
    z_c = np.load(FEAT_DIR / "e06_1_features_C.npz", allow_pickle=False)

    YG_L = tgt[["Y_L_kJ", "G_L_kJ"]].to_numpy(dtype=np.float64)
    q_L, fan_L, strip_L = z_ab["q_L"].astype(np.float64), z_ab["fan_L"].astype(np.float64), z_ab["strip_L"].astype(np.float64)
    sites_all = tgt["site"].to_numpy()

    all_rows = []
    contrast_rows = []

    # ------------------------------------------------------------------
    # EXPERIMENT A1: Fixed Target Y_L, G_L across 6 fixed cutoffs (10 sites)
    # ------------------------------------------------------------------
    print("\n--- [Exp A1] Fixed Label-Relative Cutoff Ladder (10 Sites, Common Cohort) ---", flush=True)
    ix_A1 = np.flatnonzero(tgt["in_A1_with_tL0"].to_numpy())
    a1_cutoffs = ["tL_0", "tL_m30", "tL_m60", "tL_m90", "tL_m120", "tL_m180"]
    cal_A1, test_A1 = compute_purged_k20_splits(tgt, ix_A1, {c: z_ab["cpos_" + c] for c in a1_cutoffs})
    a1_store = {}
    for c in a1_cutoffs:
        is_strict = (c != "tL_0")
        meta = dict(experiment="A1_fixed_ladder", cohort="A1_10sites", cutoff=c,
                    strict_pre_target=is_strict, target_def="Y_L_G_L")
        rows, preds, idx_map = evaluate_cutoff(
            z_ab["X_" + c].astype(np.float64), z_ab["P_" + c].astype(np.float64),
            YG_L, q_L, fan_L, strip_L, tgt, steps_df, ix_A1, cal_A1, test_A1, meta,
        )
        all_rows.extend(rows)
        a1_store[c] = (preds, idx_map)
        print(f"  A1 {c:8s} done ({time.time()-t0:.1f} s)", flush=True)

    # A1 Cluster Bootstrap Contrasts (Information decay: tL_m30 vs tL_m60 vs tL_m180; and G5 PG vs Fixed/GBDT)
    for scheme, models in [
        ("LOSO_ZeroShot", ["Fixed-Derate", "GBDT-Direct", "PG-Decomp"]),
        ("LOSO_K20", ["Fixed-Derate (K20)", "GBDT+Offset (K20)", "PG+Offset (K20)", "PG-Decomp (K20 Branch)"]),
    ]:
        ix_s = a1_store["tL_m30"][1][scheme]
        s_vec = sites_all[ix_s]
        for m in models:
            for c_a, c_b in [("tL_m60", "tL_m30"), ("tL_m180", "tL_m30"), ("tL_0", "tL_m30")]:
                pa = a1_store[c_a][0][scheme][m]
                pb = a1_store[c_b][0][scheme][m]
                for ti, tname in [(0, "Y_kJ"), (1, "G_kJ")]:
                    st = cluster_bootstrap_contrast(
                        np.abs(pa[:, ti] - YG_L[ix_s, ti]),
                        np.abs(pb[:, ti] - YG_L[ix_s, ti]), s_vec,
                    )
                    contrast_rows.append(dict(
                        experiment="A1_decay", scheme=scheme, model=m, target=tname,
                        compare=f"{c_a}_minus_{c_b}", **st,
                    ))
        # Gate G5 model contrasts at strict tL_m30 and tL_m180
        for c in ["tL_m30", "tL_m60", "tL_m180"]:
            if scheme == "LOSO_K20":
                pairs = [
                    ("PG-Decomp (K20 Branch)", "Fixed-Derate (K20)"),
                    ("PG-Decomp (K20 Branch)", "GBDT+Offset (K20)"),
                    ("PG-Decomp (K20 Branch)", "PG+Offset (K20)"),
                ]
            else:
                pairs = [("PG-Decomp", "Fixed-Derate"), ("PG-Decomp", "GBDT-Direct")]
            for ma, mb in pairs:
                pa = a1_store[c][0][scheme][ma]
                pb = a1_store[c][0][scheme][mb]
                for ti, tname in [(0, "Y_kJ"), (1, "G_kJ")]:
                    st = cluster_bootstrap_contrast(
                        np.abs(pa[:, ti] - YG_L[ix_s, ti]),
                        np.abs(pb[:, ti] - YG_L[ix_s, ti]), s_vec,
                    )
                    contrast_rows.append(dict(
                        experiment="G5_model_contrast", scheme=scheme, model=f"{ma}_vs_{mb}",
                        target=tname, compare=c, **st,
                    ))

    # ------------------------------------------------------------------
    # EXPERIMENTS A2 & A3: Event-Specific t_T vs 3-Seed Matched-Random Placebo
    #                      (Separately for FIRST and STRONGEST strict zero-overlap cohorts)
    # ------------------------------------------------------------------
    for det_tag, coh_col, fix_list in [
        ("first", "in_A23_first", ["tL_m30", "tL_m60", "tL_m90", "tL_m120", "tL_m180"]),
        ("strong", "in_A23_strong", ["tL_m30", "tL_m60"]),
    ]:
        print(f"\n--- [Exp A2/A3 ({det_tag})] Proxy vs 3-Seed Matched-Random Placebo (9 Sites, Zero Overlap) ---", flush=True)
        ix_coh = np.flatnonzero(tgt[coh_col].to_numpy())
        proxy_cuts = [f"tT_{det_tag}_m30", f"tT_{det_tag}_m60"]
        rand_cuts = [f"tRand_{det_tag}_s{i}_m{off}" for i in range(3) for off in (30, 60)]
        cuts_here = fix_list + proxy_cuts + rand_cuts
        cal_s, test_s = compute_purged_k20_splits(tgt, ix_coh, {c: z_ab["cpos_" + c] for c in cuts_here})

        store_a23 = {}
        for c in cuts_here:
            exp_name = f"A2_proxy_{det_tag}" if c.startswith("tT_") else (
                f"A3_placebo_{det_tag}" if c.startswith("tRand_") else f"A1_on_A23_{det_tag}"
            )
            meta = dict(experiment=exp_name, cohort=f"A23_{det_tag}_9sites", cutoff=c,
                        strict_pre_target=True, target_def="Y_L_G_L")
            rows, preds, idx_map = evaluate_cutoff(
                z_ab["X_" + c].astype(np.float64), z_ab["P_" + c].astype(np.float64),
                YG_L, q_L, fan_L, strip_L, tgt, steps_df, ix_coh, cal_s, test_s, meta,
            )
            all_rows.extend(rows)
            store_a23[c] = (preds, idx_map)
        print(f"  A2/A3 ({det_tag}) all {len(cuts_here)} cutoffs done ({time.time()-t0:.1f} s)", flush=True)

        # Paired cluster bootstrap: Actual t_T - {30,60} vs 3-seed averaged error of tRand - {30,60}
        for off in (30, 60):
            c_tT = f"tT_{det_tag}_m{off}"
            c_rands = [f"tRand_{det_tag}_s{i}_m{off}" for i in range(3)]
            for scheme, mlist in [
                ("LOSO_ZeroShot", ["Fixed-Derate", "GBDT-Direct", "PG-Decomp"]),
                ("LOSO_K20", ["Fixed-Derate (K20)", "GBDT+Offset (K20)", "PG-Decomp (K20 Branch)"]),
            ]:
                ix_s = store_a23[c_tT][1][scheme]
                s_vec = sites_all[ix_s]
                for m in mlist:
                    p_tT = store_a23[c_tT][0][scheme][m]
                    for ti, tname in [(0, "Y_kJ"), (1, "G_kJ")]:
                        err_tT = np.abs(p_tT[:, ti] - YG_L[ix_s, ti])
                        err_rand_mean = np.mean([
                            np.abs(store_a23[cr][0][scheme][m][:, ti] - YG_L[ix_s, ti])
                            for cr in c_rands
                        ], axis=0)
                        st = cluster_bootstrap_contrast(err_tT, err_rand_mean, s_vec)
                        contrast_rows.append(dict(
                            experiment=f"A2_vs_A3_placebo_{det_tag}", scheme=scheme, model=m,
                            target=tname, compare=f"{c_tT}_minus_3seedRand_m{off}", **st,
                        ))

        # ------------------------------------------------------------------
        # EXPERIMENT B: Re-Aligned Target Y_T, G_T^(T) (primary) & G_T^(L) (sensitivity)
        # ------------------------------------------------------------------
        print(f"--- [Exp B ({det_tag})] Re-Aligned Target Y_T & Dual Deficits G_T^(T) / G_T^(L) ---", flush=True)
        col_y = "Y_Tf_kJ" if det_tag == "first" else "Y_Ts_kJ"
        col_gt = "G_Tf_bT_kJ" if det_tag == "first" else "G_Ts_bT_kJ"
        col_gl = "G_Tf_bL_kJ" if det_tag == "first" else "G_Ts_bL_kJ"
        YG_T_bT = tgt[[col_y, col_gt]].to_numpy(dtype=np.float64)
        YG_T_bL = tgt[[col_y, col_gl]].to_numpy(dtype=np.float64)
        q_T = z_ab["q_Tf" if det_tag == "first" else "q_Ts"].astype(np.float64)
        fan_T = z_ab["fan_Tf" if det_tag == "first" else "fan_Ts"].astype(np.float64)
        strip_T = z_ab["strip_Tf" if det_tag == "first" else "strip_Ts"].astype(np.float64)

        for c in proxy_cuts:
            meta = dict(experiment=f"B_realigned_{det_tag}", cohort=f"A23_{det_tag}_9sites", cutoff=c,
                        strict_pre_target=True, target_def="Y_T_G_T_bT_primary")
            rows, _, _ = evaluate_cutoff(
                z_ab["X_" + c].astype(np.float64), z_ab["P_" + c].astype(np.float64),
                YG_T_bT, q_T, fan_T, strip_T, tgt, steps_df, ix_coh, cal_s, test_s, meta,
                alt_YG_all=YG_T_bL, alt_label="Y_T_G_T_bL_sensitivity",
            )
            all_rows.extend(rows)
        print(f"  Exp B ({det_tag}) done ({time.time()-t0:.1f} s)", flush=True)

    # ------------------------------------------------------------------
    # EXPERIMENTS C1 & C2: Artificial Cross-Logger Misalignment (+-30, +-60, +-90 s)
    #                      STRICTLY ISOLATED FROM PRE-LABEL FORECASTING RANKINGS
    # ------------------------------------------------------------------
    print("\n--- [Exp C1 & C2] Artificial Cross-Logger Misalignment Sensitivity (10 Sites, Isolated) ---", flush=True)
    ix_C = np.flatnonzero(tgt["in_C"].to_numpy())
    cal_C, test_C = compute_purged_k20_splits(tgt, ix_C, {"tL_m30": z_ab["cpos_tL_m30"]})

    # Reference 0 s shift on exact same ix_C cohort
    meta_c0 = dict(experiment="C_ref_0s", cohort="ExpC_10sites", cutoff="shift_+0s",
                   strict_pre_target=True, target_def="Y_L_G_L_ref")
    rows_c0, _, _ = evaluate_cutoff(
        z_ab["X_tL_m30"].astype(np.float64), z_ab["P_tL_m30"].astype(np.float64),
        YG_L, q_L, fan_L, strip_L, tgt, steps_df, ix_C, cal_C, test_C, meta_c0,
    )
    all_rows.extend(rows_c0)

    for sh in [-90, -60, -30, 30, 60, 90]:
        X_sh = z_c[f"X_shift_{sh:+d}s"].astype(np.float64)
        P_sh = z_c[f"P_shift_{sh:+d}s"].astype(np.float64)
        # C1: Shifted indoor inputs, FIXED unshifted target Y_L, G_L
        meta_c1 = dict(experiment="C1_input_shift_only", cohort="ExpC_10sites", cutoff=f"shift_{sh:+d}s",
                       strict_pre_target=False, target_def="Y_L_G_L_fixed")
        rows_c1, _, _ = evaluate_cutoff(
            X_sh, P_sh, YG_L, q_L, fan_L, strip_L, tgt, steps_df, ix_C, cal_C, test_C, meta_c1,
        )
        all_rows.extend(rows_c1)

        # C2: Shifted indoor inputs AND shifted indoor target Y_C2, G_C2
        YG_C2 = np.column_stack([
            z_c[f"Y_C2_{sh:+d}s"].astype(np.float64),
            z_c[f"G_C2_{sh:+d}s"].astype(np.float64),
        ])
        meta_c2 = dict(experiment="C2_joint_indoor_shift", cohort="ExpC_10sites", cutoff=f"shift_{sh:+d}s",
                       strict_pre_target=False, target_def="Y_C2_G_C2_shifted")
        rows_c2, _, _ = evaluate_cutoff(
            X_sh, P_sh, YG_C2,
            z_c[f"q_C2_{sh:+d}s"].astype(np.float64),
            z_c[f"fan_C2_{sh:+d}s"].astype(np.float64),
            z_c[f"strip_C2_{sh:+d}s"].astype(np.float64),
            tgt, steps_df, ix_C, cal_C, test_C, meta_c2,
        )
        all_rows.extend(rows_c2)
        print(f"  Exp C1 & C2 shift {sh:+3d}s done ({time.time()-t0:.1f} s)", flush=True)

    # Save full master tables
    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUT / "e07_all_metrics.csv", index=False)
    con_df = pd.DataFrame(contrast_rows)
    con_df.to_csv(OUT / "e07_bootstrap_contrasts.csv", index=False)

    # Also build clean 3-seed averaged A3 summary for easy reading
    a3_rows = res_df[res_df["experiment"].str.startswith("A3_placebo_")].copy()
    a3_rows["rand_group"] = a3_rows["cutoff"].str.replace(r"_s[0-2]_", "_3seedMean_", regex=True)
    a3_avg = a3_rows.groupby(
        ["experiment", "cohort", "rand_group", "scheme", "model", "target_def"], as_index=False
    )[["Y_MAE_ew", "G_MAE_ew", "Y_MAE_eq", "G_MAE_eq", "viol_pct"]].mean()
    a3_avg.to_csv(OUT / "e07_a3_placebo_3seed_mean.csv", index=False)

    print(f"\n=== E07 COMPLETE in {time.time()-t0:.1f} s | Rows={len(res_df)} | Contrasts={len(con_df)} ===")
    print("\n--- [Summary 1] Exp A1 Fixed Cutoff Ladder (LOSO Zero-Shot & LOSO K=20) ---")
    s1 = res_df[(res_df["experiment"] == "A1_fixed_ladder") & (res_df["scheme"].isin(["LOSO_ZeroShot", "LOSO_K20"]))]
    print(s1[["scheme", "cutoff", "model", "Y_MAE_ew", "Y_MAE_eq", "G_MAE_ew", "G_MAE_eq", "viol_pct"]].round(1).to_string(index=False))

    print("\n--- [Summary 2] Exp A2 vs A3 Bootstrap Contrasts (Negative = Proxy Beats Matched-Random) ---")
    print(con_df[con_df["experiment"].str.startswith("A2_vs_A3")][
        ["experiment", "scheme", "model", "target", "compare", "diff_ew", "ci95_lo_ew", "ci95_hi_ew", "diff_eq", "ci95_lo_eq", "ci95_hi_eq"]
    ].round(1).to_string(index=False))

    print("\n--- [Summary 3] Gate G5 Model Contrasts (Negative = First Model Lower MAE) ---")
    print(con_df[con_df["experiment"] == "G5_model_contrast"][
        ["scheme", "compare", "model", "target", "diff_ew", "ci95_lo_ew", "ci95_hi_ew", "diff_eq", "ci95_lo_eq", "ci95_hi_eq"]
    ].round(1).to_string(index=False))


if __name__ == "__main__":
    run_e07()
