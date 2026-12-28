"""El dashboard admite cero pockets sin perder los datos de docking."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from crear_dashboard_pockets import create_dashboard, write_summary_csv


class EmptyPocketDashboardTests(unittest.TestCase):
    def test_no_predictions_preserves_both_docking_states(self):
        def pose(case_dir, state):
            return SimpleNamespace(
                atoms=[(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)],
                reference_rmsd=3.0 if state == 'apo' else 1.0,
                run=1, cluster_rank=1, energy=-5.0,
            )

        with TemporaryDirectory() as directory, patch('crear_dashboard_pockets.best_docking_pose', side_effect=pose):
            root = Path(directory)
            html = root / 'dashboard.html'
            summary = root / 'summary.csv'
            comparison = dict(holo_reference_detected=False, apo_predicted_pocket_count=0)
            count = write_summary_csv(summary, [], root, 2.0, comparison)
            create_dashboard(html, 'example', [], 4.0, 2.0, 'dcc_real', 12.0, 0.19,
                             comparison_metrics=comparison, case_dir=root)
            document = html.read_text()
            self.assertIn('Sin predicción disponible: APO p2rank, HOLO p2rank', document)
            self.assertIn('APO docking', document)
            self.assertIn('HOLO docking', document)
            self.assertIn('3.00 Å RMSD', document)
            self.assertIn('1.00 Å RMSD', document)
            self.assertEqual(count, 2)


if __name__ == '__main__':
    unittest.main()
