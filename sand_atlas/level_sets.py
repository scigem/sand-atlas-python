"""Export particle occupancy as a signed distance field for YADE."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.measure import block_reduce


def save_yade_level_set(occupancy, microns_per_voxel, path):
    """Save a NumPy record with grid spacing and signed distances in micrometres."""
    if not np.isfinite(microns_per_voxel) or microns_per_voxel <= 0:
        raise ValueError("Voxel size in micrometres must be finite and positive.")
    solid = np.asarray(occupancy, dtype=bool)
    if solid.ndim != 3 or not solid.any():
        raise ValueError("A YADE level set requires a non-empty 3D occupancy mask.")

    # YADE consumes a dense grid. Limit its largest dimension before adding padding.
    voxels_across = 128
    binning = (max(solid.shape) + voxels_across - 1) // voxels_across
    if binning > 1:
        binned = block_reduce(solid, block_size=(binning,) * 3, func=np.mean) > 0.5
        if binned.any():
            solid = binned
            microns_per_voxel *= binning

    # The exterior layer lets YADE interpolate the surface at the crop boundary.
    solid = np.pad(solid, 1)
    field = np.empty((), dtype=[("spacing_um", "<f8"), ("distance_um", "<f4", solid.shape)])
    field["spacing_um"] = microns_per_voxel

    # Locate the surface halfway between neighbouring inside and outside voxel centres.
    distances = field["distance_um"]
    distances[:] = distance_transform_edt(~solid)
    distances -= distance_transform_edt(solid)
    distances[solid] += 0.5
    distances[~solid] -= 0.5
    distances *= microns_per_voxel
    np.save(path, field, allow_pickle=False)
