"""Run ContractStudy for a set of families and record status for each."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

import httpx
import pandas as pd

from contract_study import ContractStudy
from download import table

ROOT = Path(__file__).resolve().parents[1]
PANEL_DIR = ROOT / 'data' / 'screening_panels'
CODE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,20}')


def discover(date):
    """Return family codes present in FUTOI on one exchange date."""
    date = pd.Timestamp(date).strftime('%Y-%m-%d')
    frame = table('/analyticalproducts/futoi/securities.json', {'date': date}, 'futoi', 1000)
    if frame.empty:
        raise ValueError(f'No FUTOI observations returned for {date}.')
    pairs = frame.assign(clgroup=frame.clgroup.str.lower()).groupby('ticker').clgroup.agg(set)
    return sorted(pairs[pairs.apply({'fiz','yur'}.issubset)].index)


def run(universe, panel_dir, out, *, online=False):
    """Use a prepared panel when available. Online entries declare eligible SECIDs."""
    out.mkdir(parents=True, exist_ok=True)
    records, combined = [], []
    for ticker, config in universe.items():
        if not CODE.fullmatch(ticker) or not isinstance(config, dict):
            raise ValueError(f'Invalid universe entry: {ticker!r}')
        path = panel_dir / f'{ticker}_panel.parquet'
        status = {'ticker': ticker, 'status': 'pending', 'snapshots': None, 'detail': ''}
        try:
            if path.is_file():
                study = ContractStudy.from_panel(ticker, path)
                source = 'archive'
            elif online and all(config.get(key) for key in ('secids','start','end')):
                study = ContractStudy.from_iss(ticker, config['secids'], config['start'], config['end'])
                source = 'ISS'
            else:
                status['detail'] = 'Готовая панель отсутствует. Для ISS нужны SECID и интервал.'
                records.append(status)
                continue
            coverage = study.export(out / ticker)
            status.update(status='calculated', snapshots=coverage['snapshots'], detail=source)
            combined.append(pd.read_csv(out / ticker / 'metric_summary.csv'))
        except (ValueError, KeyError, OSError, RuntimeError, httpx.HTTPError) as error:
            status.update(status='failed', detail=str(error))
        records.append(status)
    statuses = pd.DataFrame(records, columns=['ticker','status','snapshots','detail'])
    statuses.to_csv(out / 'status.csv', index=False)
    if combined:
        pd.concat(combined, ignore_index=True).to_csv(out / 'metrics_by_family.csv', index=False)
    return statuses


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--panel-dir', type=Path, default=PANEL_DIR)
    parser.add_argument('--out', type=Path, default=ROOT / 'results' / 'screening')
    parser.add_argument('--discover', metavar='DATE', help='List FUTOI families with both groups on DATE.')
    parser.add_argument('--online', action='store_true')
    args = parser.parse_args()
    if args.discover:
        print(json.dumps(discover(args.discover), ensure_ascii=False))
        return
    universe = json.loads(args.config.read_text()) if args.config else {
        path.name.removesuffix('_panel.parquet'): {} for path in sorted(args.panel_dir.glob('*_panel.parquet'))
    }
    if not universe:
        parser.error('No universe entries or local panels.')
    statuses = run(universe, args.panel_dir, args.out, online=args.online)
    print(statuses.to_string(index=False))
    if not statuses.status.eq('calculated').any():
        raise SystemExit(2)


if __name__ == '__main__':
    main()
