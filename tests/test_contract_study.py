"""Regression tests for the entry points used by the screening notebook."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'src'))
from contract_study import ContractStudy, FEATURES, select_series


class ContractStudyTest(unittest.TestCase):
    def setUp(self):
        points = pd.date_range('2026-02-02 10:00', periods=48, freq='5min')
        n = len(points)
        self.panel = pd.DataFrame({'ticker': 'ANY', 'snapshot': points, 'publication_verified': True,
                                   'secid': 'ANYH6', 'p0': 100+np.arange(n)/10,
                                   'p15': 100+np.arange(n)/8, 'r15': np.arange(n)/40})
        for feature in FEATURES:
            self.panel[f'raw_{feature}'] = np.arange(n)/20 + np.sin(np.arange(n))

    def test_selected_series_uses_preceding_volume(self):
        raw = pd.DataFrame([
            ('2026-02-02','B',7), ('2026-02-02','A',7),
            ('2026-02-03','B',200), ('2026-02-03','A',2), ('2026-02-04','A',1),
        ], columns=['TRADEDATE','SECID','VOLUME'])
        schedule = select_series('ANY',raw,'2026-02-03','2026-02-04')
        self.assertEqual(list(schedule.secid),['A','B'])
        self.assertEqual(list(schedule.selection_date),['2026-02-02','2026-02-03'])

    def test_offline_input_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self.panel.to_parquet(path/'fixture.parquet')
            study = ContractStudy.from_panel('ANY',path/'fixture.parquet')
            result = study.export(path/'out',horizons=(15,))
            self.assertEqual(result['snapshots'],48)
            self.assertEqual(len(pd.read_csv(path/'out/day.csv')),4)
            self.assertTrue((path/'out/weekly.png').is_file())

    def test_repeated_timestamps_fail(self):
        duplicated = pd.concat([self.panel,self.panel.iloc[:1]],ignore_index=True)
        with self.assertRaisesRegex(ValueError,'repeated snapshot'):
            ContractStudy('ANY',duplicated)

    def test_clock_filter(self):
        self.panel.loc[:19,'publication_verified'] = False
        study = ContractStudy('ANY',self.panel)
        self.assertTrue(study.summarize('week',(15,)).empty)
        self.assertEqual(len(study.summarize('week',(15,),verified=False)),4)


if __name__ == '__main__':
    unittest.main()
