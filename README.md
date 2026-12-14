# Sand Atlas
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![codecov](https://codecov.io/gh/scigem/sand-atlas-python/graph/badge.svg?branch=main)](https://codecov.io/gh/scigem/sand-atlas-python)

[Documentation here](https://scigem.github.io/sand-atlas-python/), or compile it yourself following the details below.

## Installation

```sh
python -m pip install sand-atlas
```

To work with a local source checkout, run `python -m pip install -e .` from the checkout.
Install Blender and FFmpeg when using the full dataset processing pipeline. You can download existing
files and regenerate clump CSVs without those executables.

## Usage

### Minimum particle volume

Set `"minimum_voxels": 1000` in a dataset's JSON file or override it on either command line.

```sh
sand_atlas_properties sample.json labelled.tif --minimum-voxels 1000 --output summary.csv
sand_atlas_process sample.json --label labelled.tif --minimum-voxels 1000
```

The cutoff is inclusive and counts voxels after binning. At 15 µm per voxel, 1,000 voxels
represent 3,375,000 µm³. Use 1 to keep every nonempty interior label. Without a setting,
new binary segmentations retain the 100-voxel default and existing labels have no size cutoff.
Edge-touching particles are still excluded from measurements and meshes.

With a configured cutoff, full processing writes to `output/<sample>/min-<minimum_voxels>/`
to keep cached results separate. The exported label image, meshes and CSV use consecutive
IDs in ascending source-label order. Keep the original input for runs with a lower cutoff.
Python callers can pass `minimum_voxels` to `full_analysis`, `get_particle_properties`,
`labelled_image_to_mesh` or `label_binary_data`.

### Downloading particles from Python

Use the full dataset slug from the [Sand Atlas catalogue](https://sand-atlas.scigem.com/all_sands.html).
The download functions save files in the current directory by default and return their paths on success. Use
`output_dir` to save them elsewhere. Downloading files requires neither Blender nor FFmpeg.

```python
from sand_atlas import data

print(data.list())
one_mesh = data.get_by_id("hostun-0000005", 3, 1)
two_meshes = data.get_by_ids("hostun-0000005", 3, [1, 2], output_dir="meshes")
all_meshes = data.get_all("hostun-0000005", 3)

one_clump = data.get_clump("couscous-0000003", 1, 1)
all_clumps = data.get_clumps("couscous-0000003", 1)
one_level_set = data.get_level_set("couscous-0000003", "vdb", 1)
level_sets = data.get_level_sets("couscous-0000003")
```

Single-particle downloads use the `Particle ID` in the properties summary. The server streams each requested
STL, clump CSV, or level set. A whole-set download is available through `get_all`, `get_clumps`, or
`get_level_sets`. Level sets support `"vdb"` and `"yade"` where the format is published.
See the [download and clump generation guide](https://scigem.github.io/sand-atlas-python/downloads.html)
for file formats, units, and regeneration instructions.

### Processing particles
If you are interested in reproducing a dataset that is available in the Sand Atlas, you can use the installed script `sand_atlas_process`, like so:

```
sand_atlas_process <path_to_json_file> --label <path_to_labelled_image> --raw <path_to_raw_image>
```

If you supply only the raw image, the script will attempt to label the image for you. If you supply the labelled image, the script will use that to generate the dataset. The `json` file contains the metadata for the dataset you are interested in. The `json` files for the datasets in the Sand Atlas are available [here](https://github.com/scigem/sand-atlas/tree/main/_data/json).

### VDB files
VDB files are the industry standard for level set data. They can be viewed in recent versions of the open source software `blender`, via `Add -> Volume -> Import OpenVDB`. If you would like to use these files in a python environment that doesn't include the `pyopenvdb` package, you can use the `vdb_to_npy` script provided by the `sand_atlas` package to convert the VDB file to a numpy array:
```
vdb_to_npy <path_to_vdb_file>
```

This will produce a `.npy` file in the same directory where you run the script. You can then load this file in python with `np.load`:
```python
import numpy as np
data = np.load('path_to_npy_file.npy')
```
