"""Export particle occupancy as a signed distance field for YADE."""

import numpy as np
from scipy.ndimage import affine_transform, center_of_mass, distance_transform_edt
from skimage.measure import block_reduce


def _align_principal_axes(solid):
    coordinates = np.argwhere(solid)
    center = coordinates.mean(axis=0)
    centered = coordinates - center
    moment = centered.T @ centered
    inertia_diagonal = np.trace(moment) - np.diag(moment)
    cross_terms = moment - np.diag(np.diag(moment))
    if np.linalg.norm(cross_terms) <= 0.003 * np.linalg.norm(inertia_diagonal):
        return solid

    _, axes = np.linalg.eigh(moment)
    # A proper rotation preserves handedness.
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1

    principal = centered @ axes
    lower = np.floor(principal.min(axis=0)).astype(int)
    upper = np.ceil(principal.max(axis=0)).astype(int)
    rotated = affine_transform(
        solid.astype(np.float32), axes, offset=center + axes @ lower,
        output_shape=tuple(upper - lower + 1), order=1,
    )
    aligned = rotated >= 0.5
    return aligned if aligned.any() else solid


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
    solid = np.pad(_align_principal_axes(solid), 1)
    # Locate the surface halfway between neighbouring inside and outside voxel centres.
    distances = distance_transform_edt(~solid).astype(np.float32)
    distances -= distance_transform_edt(solid)
    distances[solid] += 0.5
    distances[~solid] -= 0.5
    distances *= microns_per_voxel

    origin = -microns_per_voxel * np.asarray(center_of_mass(solid))
    field = np.empty((), dtype=[
        ("spacing_um", "<f8"), ("origin_um", "<f8", (3,)), ("distance_um", "<f4", solid.shape),
    ])
    field["spacing_um"] = microns_per_voxel
    field["origin_um"] = origin
    field["distance_um"] = distances
    np.save(path, field, allow_pickle=False)
