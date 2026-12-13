"""Reproducible read-only builder for local V2 extra-channel 30 s caches.

Streams additional raw DOE/NREL channels from %LOCALAPPDATA%/HeatPumpDefrost/raw/
and aligns them strictly onto V1's exact 30 s winter grid (verified against
%LOCALAPPDATA%/HeatPumpDefrost/clean/v2_{site}_{season}.npz). Never modifies
raw ZIPs or V1 clean caches.
"""
from __future__ import annotations
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd

LOCAL_BASE = Path(os.environ["LOCALAPPDATA"]) / "HeatPumpDefrost"
RAW_DIR = LOCAL_BASE / "raw"
V1_CLEAN = LOCAL_BASE / "clean"
V2_CLEAN = LOCAL_BASE / "clean_v2"

SECOND_SEASON_SITES = {2, 3, 5, 6, 8, 10}
ALL_SITES = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13]
EXTRA_COLS = [
    "DB_supply_1", "DB_supply_2", "DB_supply_3", "DB_supply_RH", "DB_return_RH",
    "RH_supply", "RH_return",
    "T_ref_indoor_mid", "T_ref_indoor_htg_out",
    "T_ref_outdoor_mid", "T_ref_outdoor_clg_out",
    "inverter_freq", "current_outdoor_unit", "current_indoor_unit",
    "capacity_latent", "RECORD_x", "RECORD_y",
]


def season_bounds(season: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    y = 2020 + season
    return pd.Timestamp(y, 10, 1), pd.Timestamp(y + 1, 3, 31)


def build_cache(force: bool = False) -> None:
    V2_CLEAN.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for site in ALL_SITES:
        seasons = [1, 2] if site in SECOND_SEASON_SITES else [1]
        if not force and all((V2_CLEAN / f"extra_{site}_{s}.npz").exists() for s in seasons):
            print(f"Site {site:02d}: already cached", flush=True)
            continue
        zpath = RAW_DIR / f"site_{site}_hp_data_all.zip"
        blocks = []
        usecols = ["timestamp"] + EXTRA_COLS
        for part in pd.read_csv(zpath, usecols=lambda c: c in usecols, chunksize=100000, low_memory=False):
            t = pd.to_datetime(part.pop("timestamp"), errors="raise", format="mixed")
            part.index = t
            for col in EXTRA_COLS:
                if col not in part.columns:
                    part[col] = np.nan
            blocks.append(part[EXTRA_COLS].replace(-99, np.nan).astype("float32"))
        table = pd.concat(blocks)
        del blocks
        table = table[~table.index.duplicated(keep=False)].sort_index()
        for season in seasons:
            left, right = season_bounds(season)
            a = table.loc[(table.index >= left) & (table.index < right)]
            full = pd.date_range(left, right, freq="30s", inclusive="left")
            a = a.reindex(full)
            with np.load(V1_CLEAN / f"v2_{site}_{season}.npz") as z1:
                t1 = z1["time"]
                t2 = full.to_numpy("datetime64[s]").astype("int64")
                assert np.array_equal(t1, t2), f"Grid mismatch site {site} s{season}"
            np.savez_compressed(
                V2_CLEAN / f"extra_{site}_{season}.npz",
                time=t2,
                **{k: a[k].to_numpy("float32") for k in EXTRA_COLS},
            )
        print(f"Site {site:02d}: built ({time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    build_cache(force=False)
