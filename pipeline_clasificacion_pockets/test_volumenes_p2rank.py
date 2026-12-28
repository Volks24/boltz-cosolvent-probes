"""Reconstrucción SAS con coordenadas PDB redondeadas."""

from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

from calcular_volumenes_p2rank import reconstruct_extended_points, read_exact_sas_csv, state_volumes, selected_pocket, case_metrics, apo_real_pocket_coverage
from exportar_sas_p2rank import validate_predictions


class SasReconstructionTests(unittest.TestCase):
    def reconstruct(self, distances, reported):
        points = [(distance, 0.0, 0.0) for distance in distances]
        return reconstruct_extended_points(
            points, [(0.0, 0.0, 0.0)], reported, 1, Path("predictions.csv")
        )

    def test_unambiguous_count(self):
        result = self.reconstruct([0.0, 1.0, 3.499, 3.501], 4)
        self.assertEqual(len(result.points), 4)
        self.assertFalse(result.approximate)
        self.assertEqual(result.method, "count_resolved")

    def test_ambiguous_even_when_count_matches(self):
        with self.assertWarns(RuntimeWarning):
            result = self.reconstruct([0.0, 1.0, 3.499, 3.501], 3)
        self.assertTrue(result.approximate)
        self.assertEqual(result.method, "rounded_pdb_cutoff")
        self.assertEqual(result.points, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (3.499, 0.0, 0.0)])

    def test_ambiguous_count_mismatch_and_inclusive_cutoff(self):
        with self.assertWarns(RuntimeWarning):
            result = self.reconstruct([0.0, 1.0, 3.499, 3.5], 3)
        self.assertEqual(len(result.points), 4)
        self.assertTrue(result.approximate)

    def test_unrelated_mismatch_still_fails(self):
        with self.assertRaisesRegex(ValueError, "no puede explicarse"):
            self.reconstruct([0.0, 1.0, 2.0, 5.0], 2)


class ExactSasTests(unittest.TestCase):
    def test_header_only_comparison_has_no_selected_pocket(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'comparison.csv'
            path.write_text('pocket,p2rank_selected\n')
            self.assertIsNone(selected_pocket(path))
            path.write_text('pocket,p2rank_selected\n1,no\n')
            with self.assertRaises(ValueError):
                selected_pocket(path)

    def test_no_pockets_has_missing_volume_not_zero(self):
        with patch('calcular_volumenes_p2rank.state_volumes', return_value=[]), \
             patch('calcular_volumenes_p2rank.apo_real_pocket_coverage', return_value=(None, None, None, 0)):
            volumes, summary = case_metrics(Path('/unused'), 'case')
        self.assertEqual(volumes, [])
        for field in ('apo_selected_point_hull_volume_A3', 'holo_selected_point_hull_volume_A3',
                      'p2rank_volume_change_holo_minus_apo_A3'):
            self.assertIsNone(summary[field])

    def test_zero_apo_pockets_coverage_is_zero_if_holo_reference_exists(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'case').mkdir()
            (root / 'case/comparacion_p2rank_apo.csv').write_text('pocket,experimental_residue_ids\n')
            (root / 'case/comparacion_p2rank_holo.csv').write_text(
                'pocket,experimental_residue_ids\n1,A:LEU54;A:GLY58\n')
            self.assertEqual(apo_real_pocket_coverage(root, 'case'), (0.0, 0, 2, 0))

    def read(self, content, counts):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'exact.csv'
            path.write_text('pocket,point_index,x,y,z\n' + content)
            predictions = [dict(name=f'pocket{number}', sas_points=str(count))
                           for number, count in counts.items()]
            return read_exact_sas_csv(path, predictions)

    def test_preserves_precision_and_shared_memberships(self):
        points = self.read(
            '1,1,1.123456789012345,2,3\n2,1,1.123456789012345,2,3\n', {1: 1, 2: 1})
        self.assertEqual(points[1], points[2])
        self.assertEqual(points[1][0][0], 1.123456789012345)

    def test_rejects_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'esperados 2'):
            self.read('1,1,1,2,3\n', {1: 2})

    def test_rejects_duplicate_index(self):
        with self.assertRaisesRegex(ValueError, 'índice SAS'):
            self.read('1,1,1,2,3\n1,1,4,5,6\n', {1: 2})

    def test_rejects_nonfinite_coordinates(self):
        with self.assertRaisesRegex(ValueError, 'coordenadas inválidos'):
            self.read('1,1,nan,2,3\n', {1: 1})

    def test_no_silent_rounded_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = root / 'resultados-p2rank/example/apo/apo_target.pdb_predictions.csv'
            comparison = root / 'example/comparacion_p2rank_apo.csv'
            predictions.parent.mkdir(parents=True)
            comparison.parent.mkdir(parents=True)
            predictions.touch()
            comparison.touch()
            with self.assertRaisesRegex(FileNotFoundError, 'faltan puntos SAS exactos'):
                state_volumes(root, 'example', 'apo')

    def test_prediction_changes_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, actual = (Path(directory) / name for name in ('expected.csv', 'actual.csv'))
            expected.write_text('name,score\npocket1,1.23\n')
            actual.write_text('name,score\npocket1,1.24\n')
            with self.assertRaisesRegex(ValueError, 'no coincide'):
                validate_predictions(expected, actual)

    def test_volume_uses_exact_points_and_checks_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root / 'resultados-p2rank/example/apo'
            case = root / 'example'
            result.mkdir(parents=True)
            case.mkdir()
            target = case / 'apo_target.pdb'
            target.write_text('target fixture')
            predictions = result / 'apo_target.pdb_predictions.csv'
            predictions.write_text('name,rank,score,probability,sas_points\npocket1,1,2,0.8,4\n')
            (case / 'comparacion_p2rank_apo.csv').write_text('pocket,p2rank_selected\n1,yes\n')
            exact = result / 'apo_target.pdb_sas_exact.csv'
            exact.write_text('pocket,point_index,x,y,z\n1,1,0,0,0\n1,2,1,0,0\n1,3,0,1,0\n1,4,0,0,1\n')
            metadata = dict(format_version=1, method='p2rank_internal_sas', extended_pocket_cutoff_A=3.5)
            for key, path in (('target_sha256', target), ('predictions_sha256', predictions), ('sas_sha256', exact)):
                metadata[key] = hashlib.sha256(path.read_bytes()).hexdigest()
            (result / 'apo_target.pdb_sas_exact.json').write_text(json.dumps(metadata))
            volume = state_volumes(root, 'example', 'apo')[0]
            self.assertAlmostEqual(volume.point_hull_volume_A3, 1.0 / 6)
            self.assertFalse(volume.point_hull_volume_approximate)
            self.assertEqual(volume.sas_reconstruction_method, 'p2rank_internal_sas')
            self.assertEqual(volume.sas_points_count_delta, 0)
            exact.write_text(exact.read_text().replace('1,2,1,0,0', '1,2,2,0,0'))
            with self.assertRaisesRegex(ValueError, 'alterados'):
                state_volumes(root, 'example', 'apo')


if __name__ == "__main__":
    unittest.main()
