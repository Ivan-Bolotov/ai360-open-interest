"""Check exported labels, roles, statistical families, and point-in-time prefixes."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from oi_feature_audit import load_minutes, prepare_market


def validate(project, cache, stage):
    out = stage / 'results'
    data = pd.read_parquet(out / 'oi_prepared_features.parquet')
    roles = pd.read_csv(out / 'column_roles.csv')
    assert data.shape == (164116, 88)
    assert roles.column.tolist() == data.columns.tolist()
    assert int(roles.role.eq('feature').sum()) == 73
    assert not roles.loc[roles.role.eq('feature'), 'column'].str.contains(r'^target|^abs_target|^exit|^entry_open').any()
    assert not data.duplicated(['ticker', 'entry']).any()
    assert data.published.lt(data.entry).all()
    assert (data.exit - data.entry).eq(pd.Timedelta(minutes=15)).all()
    assert np.allclose(data.target_bps, 1e4 * np.log(data.exit_open / data.entry_open))
    expected_sizes = {'main_effects': 174, 'interactions': 54, 'timing_effects': 108,
                      'volume_surprise_sensitivity': 24}
    for name, count in expected_sizes.items():
        tests = pd.read_csv(out / f'{name}.csv')
        assert len(tests) == count
        assert (tests.p_holm.dropna() >= tests.loc[tests.p_holm.notna(), 'p'] - 1e-12).all()
        assert tests.p_holm.dropna().between(0, 1).all()
    prefixes = {}
    for ticker in ('NG', 'NR', 'BR'):
        full_input = pd.read_parquet(project / f'data/snapshots/{ticker}_cross_forecast_input.parquet')
        src = full_input.sort_values('snapshot').iloc[:17000]
        minutes, _, _ = load_minutes(project, cache, set(src.secid))
        prefix = prepare_market(src, ticker, minutes)
        cols = roles[roles.role.eq('feature')].column.tolist()
        original = data[data.ticker.eq(ticker)].iloc[:len(prefix)][cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix[cols], original, rtol=1e-12, atol=1e-12)
        prefixes[ticker] = len(prefix)
    return {'rows': len(data), 'feature_columns': 73, 'screen_sizes': expected_sizes,
            'prefix_invariance_rows_per_market': prefixes, 'label_arithmetic_and_roles': 'verified'}


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    a = p.parse_args()
    detail = validate(a.project, a.cache, root)
    (root / 'results/validation.json').write_text(json.dumps(detail, indent=2) + '\n')
    print(json.dumps(detail))
