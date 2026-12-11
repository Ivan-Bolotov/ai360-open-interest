"""Rebuild the OI analysis, using local MOEX responses when they exist."""
from pathlib import Path
import argparse
import os
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
RESPONSE_PATH = re.compile(r'(data/raw|[a-z0-9_]+/raw_history)/([0-9a-f]{64}\.json)')


def prepare_cache(path):
    """Import response files from a packaged snapshot."""
    imported = 0
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            match = RESPONSE_PATH.fullmatch(entry.filename)
            if not match:
                continue
            directory, filename = match.groups()
            destination = ROOT / (directory if directory == 'data/raw' else 'level_analysis/raw_history')
            destination.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, (destination / filename).open('wb') as target:
                shutil.copyfileobj(source, target)
            imported += 1
    if not imported:
        raise ValueError(f'No MOEX responses found in {path}')
    print(f'Imported {imported} MOEX responses', flush=True)


def run(script, *arguments, cached_only=False):
    env = os.environ.copy()
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('OMP_NUM_THREADS', '1')
    if cached_only:
        env['MOEX_CACHE_ONLY'] = '1'
    print('Running', script, *arguments, flush=True)
    subprocess.run([sys.executable, str(ROOT / 'src' / script), *map(str, arguments)],
                   cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cached-only', action='store_true', help='Fail if any original response is missing from the cache.')
    parser.add_argument('--cache', type=Path, help='Read saved MOEX responses from this ZIP file.')
    args = parser.parse_args()
    if args.cache is not None:
        prepare_cache(args.cache)
    (ROOT / 'data/processed').mkdir(parents=True, exist_ok=True)
    for stage in ('oi','history','prices'):
        run('download.py', stage, cached_only=args.cached_only)
    run('level_history.py', cached_only=args.cached_only)
    for script in ('level_analysis.py','level_direction.py','level_sensitivity.py','level_verify.py',
                   'level_summary.py','level_plots.py','time_stability.py','regime_diagnostics.py'):
        run(script, cached_only=args.cached_only)
    for ticker in ('NG','NR','BR'):
        run('contract_study.py',ticker,'--panel',ROOT/'level_analysis/data'/f'{ticker}_panel.parquet',
            '--out',ROOT/'results'/f'contract_class_{ticker.lower()}')
    run('forecast_ablation.py', cached_only=args.cached_only)
    run('cross_group_oi.py', cached_only=args.cached_only)
    run('oi_cluster_diagnostics.py', cached_only=args.cached_only)


if __name__ == '__main__':
    main()
