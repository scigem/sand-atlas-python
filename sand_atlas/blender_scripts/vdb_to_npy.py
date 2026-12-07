"""Export the active bounding box of an OpenVDB density grid as a NumPy array."""

import argparse
from pathlib import Path
import sys

import numpy as np

try:
    import openvdb as vdb
except ModuleNotFoundError:
    import pyopenvdb as vdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vdb_file", type=Path)
    args = sys.argv[1:]
    if "--" in args:
        args = args[args.index("--") + 1 :]
    path = parser.parse_args(args).vdb_file

    grid = vdb.read(str(path), "density")
    if grid.activeVoxelCount() == 0:
        raise ValueError(f"The density grid in {path} has no active voxels.")
    lower, upper = grid.evalActiveVoxelBoundingBox()
    array = np.empty(tuple(high - low + 1 for low, high in zip(lower, upper)))
    grid.copyToArray(array, ijk=lower)
    np.save(path.with_suffix(".npy").name, array)


if __name__ == "__main__":
    main()
