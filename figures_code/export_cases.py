"""Extract just the three displayed air-side curves and held-out model traces."""
from pathlib import Path
import numpy as np
import pandas as pd

def export(root, cache, output):
    cases = pd.read_csv(root/'results/sprint2_cases.csv')
    events = pd.read_csv(root/'data/processed/defrost_events.csv')
    with np.load(root/'data/processed/event_windows.npz') as windows:
        np.testing.assert_array_equal(windows['event_id'], events.event_id)
        rates = windows['values'][:,120:140,0]
    frames = []
    for event in cases.event_id.unique():
        row, = events.index[events.event_id == event]
        site = events.loc[row, 'site']
        with np.load(cache/f'models_hold_{site:02d}.npz') as fold:
            loc, = np.flatnonzero(fold['idx'] == row)
            pred = fold['pg_q'][loc]
        totals = cases[cases.event_id == event].set_index('source').total
        for series, name in [(rates[row], 'true_'), (pred, 'pg_')]:
            np.testing.assert_allclose(series.sum()*30, totals[name], atol=.01)
        frames.append(pd.DataFrame(dict(event_id=event, time_s=np.arange(20)*30,
                                        delivery_kW=rates[row], prediction_kW=pred)))
    pd.concat(frames).to_csv(output, index=False, float_format='%.9g')

if __name__ == '__main__':
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from src.paths import CACHE_ROOT
    if (root/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Use reproduce.py to re-extract the cases in a separate workspace.')
    export(root, CACHE_ROOT/'sprint2', root/'results/figure6_series.csv')
