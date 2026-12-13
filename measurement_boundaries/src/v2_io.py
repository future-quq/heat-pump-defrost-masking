"""Read-only I/O and V1 integrity utilities for HeatPumpDefrost V2."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import numpy as np
import pandas as pd

V2_ROOT = Path(__file__).resolve().parents[1]
V1_ROOT = V2_ROOT.parent
LOCAL_BASE = Path(os.environ.get("HP_DATA_DIR", os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache")))) / "HeatPumpDefrost"
V1_CLEAN = LOCAL_BASE / "clean"
V2_CLEAN = LOCAL_BASE / "clean_v2"
RAW_DIR = LOCAL_BASE / "raw"

PRIMARY_SITES = [1, 2, 4, 5, 6, 7, 8, 10, 11, 12]
ALL_SITES = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13]
SECOND_SEASON_SITES = {2, 3, 5, 6, 8, 10}
DT = 30


def verify_v1_frozen_checksums() -> tuple[int, list[str]]:
    """Verify all V1 Sprint 1-3 SHA256 manifests (109 entries) without modifying any V1 files."""
    mismatches: list[str] = []
    checked = 0
    for name in ("SHA256SUMS", "SHA256SUMS_SPRINT2", "SHA256SUMS_SPRINT3"):
        manifest = V1_ROOT / name
        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split("  ", 1)
            rel = rel.strip()
            if rel.startswith("LOCALAPPDATA/"):
                fpath = LOCAL_BASE / rel.replace("LOCALAPPDATA/", "")
            else:
                fpath = V1_ROOT / rel
            if not fpath.exists():
                mismatches.append(f"MISSING ({name}): {rel}")
                continue
            actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
            if actual != expected:
                mismatches.append(f"HASH_MISMATCH ({name}): {rel}")
            checked += 1
    return checked, mismatches


def load_v1_primary() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load V1 frozen primary defrost events, event_windows tensor, channels, and site_audit."""
    df = pd.read_csv(V1_ROOT / "data/processed/defrost_events.csv", parse_dates=["start", "end"])
    with np.load(V1_ROOT / "data/processed/event_windows.npz", allow_pickle=False) as f:
        assert np.array_equal(df["event_id"].to_numpy(), f["event_id"])
        windows = f["values"].astype(np.float64)
        channels = f["channels"]
    audit = pd.read_csv(V1_ROOT / "results/site_audit.csv")
    return df, windows, channels, audit


def load_v1_reference_cohorts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Site 03 gas reference and Site 13 meter_review frozen CSVs."""
    gas = pd.read_csv(V1_ROOT / "data/processed/gas_reference.csv", parse_dates=["start", "end"])
    meter = pd.read_csv(V1_ROOT / "data/processed/meter_review.csv", parse_dates=["start", "end"])
    return gas, meter


def load_season_combined(site: int, season: int) -> pd.DataFrame:
    """Load V1 clean cache + V2 extra sensor cache aligned on the exact 30 s winter grid."""
    p1 = V1_CLEAN / f"v2_{site}_{season}.npz"
    p2 = V2_CLEAN / f"extra_{site}_{season}.npz"
    with np.load(p1) as z1, np.load(p2) as z2:
        t1 = z1["time"]
        t2 = z2["time"]
        assert np.array_equal(t1, t2), f"Timestamp grid mismatch for site {site} season {season}"
        data = {}
        for k in z1.files:
            if k != "time":
                data[k] = z1[k].astype(np.float64)
        for k in z2.files:
            if k != "time":
                data[k] = z2[k].astype(np.float64)
    return pd.DataFrame(data, index=pd.to_datetime(t1, unit="s"))


def lag_filter(p: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact replica of V1 src/physics/mechanism_audit.py lag() operator."""
    if tau == 0:
        return p.copy(), np.zeros_like(p, dtype=np.float64)
    alpha = np.exp(-DT / float(tau))
    state = p[:, 0] * float(tau)
    stored = np.empty_like(p, dtype=np.float64)
    for i in range(p.shape[1]):
        new = alpha * state + (1.0 - alpha) * float(tau) * p[:, i]
        stored[:, i] = new - state
        state = new
    return p - stored / DT, stored
