"""Tabla de decisión APO–HOLO: todas las combinaciones de detección."""

import unittest

from crear_dashboard_resumen_sistemas import (
    CLASSIFICATION_COLORS,
    CLASSIFICATION_ORDER,
    CLASSIFICATION_STYLES,
    CRYPTIC_CLASSES,
    system_status,
)


class ClassificationTests(unittest.TestCase):
    def test_decision_table(self):
        # Clave: docking APO, docking HOLO, P2Rank APO, P2Rank HOLO.
        expected = {
            (False, False, False, False): "cryptic",
            (False, False, False, True): "cryptic",
            (False, False, True, False): "discardable",
            (False, False, True, True): "discardable",
            (True, False, False, False): "cryptic",
            (True, False, False, True): "cryptic",
            (True, False, True, False): "discardable",
            (True, False, True, True): "discardable",
            (False, True, False, False): "cryptic",
            (False, True, False, True): "cryptic",
            (False, True, True, False): "unclassified",
            (False, True, True, True): "flexible",
            (True, True, False, False): "cryptic",
            (True, True, False, True): "cryptic",
            (True, True, True, False): "unclassified",
            (True, True, True, True): "rigid",
        }
        for (dock_apo, dock_holo, p2_apo, p2_holo), classification in expected.items():
            with self.subTest(docking=(dock_apo, dock_holo), p2rank=(p2_apo, p2_holo)):
                rows = [
                    {"system": "example", "state": "apo", "p2rank_detected": p2_apo,
                     "docking_rmsd_pass": dock_apo, "apo_selected_point_hull_volume_A3": 100.0},
                    {"system": "example", "state": "holo", "p2rank_detected": p2_holo,
                     "docking_rmsd_pass": dock_holo, "holo_selected_point_hull_volume_A3": 150.0},
                ]
                _, actual = system_status(rows)
                self.assertEqual(actual, classification)

    def test_dashboard_categories(self):
        self.assertEqual(set(CLASSIFICATION_ORDER), set(CLASSIFICATION_STYLES))
        self.assertEqual(set(CLASSIFICATION_ORDER), set(CLASSIFICATION_COLORS))
        self.assertEqual(CRYPTIC_CLASSES, {"cryptic"})

    def test_volume_does_not_affect_classification(self):
        for holo_volume in (161.0, 160.0, 159.0, 50.0, None, float('nan')):
            with self.subTest(holo_volume=holo_volume):
                rows = [
                    dict(system='case', state='apo', p2rank_detected=True,
                         docking_rmsd_pass=False, apo_selected_point_hull_volume_A3=100.0),
                    dict(system='case', state='holo', p2rank_detected=True,
                         docking_rmsd_pass=True, holo_selected_point_hull_volume_A3=holo_volume),
                ]
                self.assertEqual(system_status(rows)[1], 'flexible')
                rows[0]['docking_rmsd_pass'] = True
                self.assertEqual(system_status(rows)[1], 'rigid')


if __name__ == "__main__":
    unittest.main()
