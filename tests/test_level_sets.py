import numpy as np
import pytest

from sand_atlas.level_sets import save_yade_level_set


@pytest.mark.unit
def test_yade_level_set_carries_spacing_and_signed_distances(tmp_path):
    filename = tmp_path / "grain.npy"
    save_yade_level_set(np.ones((3, 3, 3), dtype=bool), 2.5, filename)

    field = np.load(filename, allow_pickle=False)
    distances = field["distance_um"]
    assert field["spacing_um"] == 2.5
    assert distances.shape == (5, 5, 5)
    assert distances[0, 2, 2] == 1.25
    assert distances[1, 2, 2] == -1.25
    assert distances[2, 2, 2] == -3.75


@pytest.mark.unit
def test_yade_export_binning_preserves_physical_size(tmp_path):
    filename = tmp_path / "grain.npy"
    save_yade_level_set(np.ones((130, 8, 8), dtype=bool), 2.5, filename)

    field = np.load(filename, allow_pickle=False)
    assert field["spacing_um"].item() == 5.0
    assert field["distance_um"].shape == (67, 6, 6)
    assert np.count_nonzero(field["distance_um"] < 0) * 5.0**3 == 130 * 8 * 8 * 2.5**3
