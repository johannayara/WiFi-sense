import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from localization_matrix_utils import TRANSFER_PAIRS, localization_folds
from src.data.hwild import HWILD_ROOMS, tx_frame_xy
from src.data.localization_domains import configure_localization_profiles, localization_profile_rooms
from src.data.localization_frame import WIMANS_BOUNDS, shared_tx_frame_bounds_m


class LocalizationMatrixTests(unittest.TestCase):
    def test_requested_profile_pairs_are_present(self):
        self.assertEqual(len(TRANSFER_PAIRS), 9)
        self.assertIn(("wimans_synth", "wimans"), TRANSFER_PAIRS)
        self.assertIn(("anywhere", "mix"), TRANSFER_PAIRS)
        self.assertIn(("mix", "mix"), TRANSFER_PAIRS)

    def test_same_domain_and_mixed_folds_exclude_the_target_room(self):
        for var_source, var_target in (("wimans", "wimans"), ("mix", "mix"),
                                       ("mix", "wimans")):
            var_source_rooms = set(localization_profile_rooms(var_source))
            for var_test_room, var_train_rooms, var_test_rooms in localization_folds(
                    var_source, var_target):
                self.assertEqual(var_test_rooms, [var_test_room])
                self.assertNotIn(var_test_room, var_train_rooms)
                self.assertTrue(set(var_train_rooms).issubset(var_source_rooms))

    def test_synthetic_source_and_target_profiles_expand(self):
        configure_localization_profiles(("wimans_synth", "wimans"))
        var_synth = localization_profile_rooms("wimans_synth")
        var_real = localization_profile_rooms("wimans")
        self.assertTrue(var_synth)
        self.assertTrue(all(var_room.endswith("_synth") for var_room in var_synth))
        self.assertTrue(set(var_real).isdisjoint(var_synth))

    def test_shared_frame_covers_dataset_geometry_without_labels(self):
        var_x0, var_x1, var_y0, var_y1 = shared_tx_frame_bounds_m()
        self.assertLess(var_x0, WIMANS_BOUNDS[0])
        self.assertGreater(var_x1, WIMANS_BOUNDS[1])
        self.assertLess(var_y0, WIMANS_BOUNDS[2])
        self.assertGreater(var_y1, WIMANS_BOUNDS[3])
        for var_room, var_meta in HWILD_ROOMS.items():
            var_rx0, var_rx1 = var_meta["x_range"]
            var_ry0, var_ry1 = var_meta["y_range"]
            for var_ap in var_meta["aps"]:
                for var_x in (var_rx0, var_rx1):
                    for var_y in (var_ry0, var_ry1):
                        var_tx_x, var_tx_y = tx_frame_xy([[var_x, var_y]], var_room,
                                                         var_ap)[0]
                        self.assertGreaterEqual(var_tx_x, var_x0)
                        self.assertLessEqual(var_tx_x, var_x1)
                        self.assertGreaterEqual(var_tx_y, var_y0)
                        self.assertLessEqual(var_tx_y, var_y1)


if __name__ == "__main__":
    unittest.main()
