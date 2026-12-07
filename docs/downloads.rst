Download particles
==================

The `Sand Atlas catalogue <https://sand-atlas.scigem.com/all_sands.html>`_ gives each dataset a
slug such as ``hostun-0000005``. Use the full slug when downloading data. The functions below
save files in the current directory and return their paths on success. Set ``output_dir`` to
choose another directory. Blender and FFmpeg are used for processing workflows. They are
unnecessary for downloads.

.. code-block:: python

   from sand_atlas import data

   print(data.list())

   # One STL, selected STLs, or the full STL ZIP
   one_mesh = data.get_by_id("hostun-0000005", 3, 1)
   two_meshes = data.get_by_ids("hostun-0000005", 3, [1, 2], output_dir="meshes")
   all_meshes = data.get_all("hostun-0000005", 3)

   # One multisphere CSV or the full clump ZIP
   one_clump = data.get_clump("couscous-0000003", 1, 1)
   all_clumps = data.get_clumps("couscous-0000003", 1)
   # One level set or the full level-set ZIP
   one_level_set = data.get_level_set("couscous-0000003", "vdb", 1)
   level_sets = data.get_level_sets("couscous-0000003")

Mesh qualities ``3``, ``10``, ``30``, and ``100`` refer to approximate resolution
across the smallest grain dimension. ``ORIGINAL`` uses the source resolution.
Use the ``Particle ID`` in the properties summary for meshes, clumps, and level sets. The server
streams one file for each requested particle. Clump quality numbers identify successive fitting
passes. Both level-set functions accept ``"vdb"`` and ``"yade"`` where the format is published.
``get_level_sets`` defaults to OpenVDB.

STL vertex coordinates, multisphere centres and radii, and OpenVDB world-space coordinates
are in micrometres (µm). The OpenVDB transform gives the physical voxel spacing. The
grids contain occupancy values. A simulation that expects a signed-distance field must
compute distances using that spacing. If Blender with OpenVDB support is available,
``vdb_to_npy particle_00001.vdb`` exports the active grid's values to
``particle_00001.npy`` in the working directory. The array retains the grid values and
uses the lower active voxel as its origin. The NumPy array stores only the grid values.
Keep the OpenVDB voxel spacing for use with that array.

Use Sand Atlas particles in YADE
-------------------------------

Install the Python package with ``pip install "sand-atlas>=1.4.1"`` and download the particles
from a Python environment with that package installed.

.. code-block:: python

   from sand_atlas import data

   data.get_by_ids("hostun-0000005", 3, [1, 2])
   data.get_clump("couscous-0000003", 1, 1)

Start YADE in the same directory. Convert the mesh coordinates and all four clump columns
from micrometres to metres.

.. code-block:: python

   import numpy as np
   from yade import utils, ymport

   micrometres_to_metres = 1e-6
   for i, particle_id in enumerate([1, 2]):
       O.bodies.append(ymport.stl(
           f"hostun-0000005_3_{particle_id}.stl",
           scale=micrometres_to_metres, shift=(i * 0.001, 0, 0), wire=False,
       ))

   spheres = np.loadtxt(
       "couscous-0000003_clump_1_1.csv", delimiter=",", skiprows=1, ndmin=2,
   ) * micrometres_to_metres
   O.bodies.appendClumped([utils.sphere((x + 0.003, y, z), r) for x, y, z, r in spheres])

Load a Hostun level set directly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Hostun YADE archive contains signed-distance fields with their grid spacing.
The dense YADE grids are downsampled and aligned with the particle’s principal inertia axes.
Use OpenVDB for original-resolution occupancy. Download one YADE grain from a
Python environment with Sand Atlas installed.

.. code-block:: python

   from sand_atlas import data

   data.get_level_set("hostun-0000005", "yade", 1)

Start YADE in the download directory with ``ENABLE_LS_DEM=ON``. The file stores
both the distances and spacing in micrometres. Convert them to metres when
constructing the body.

.. code-block:: python

   import numpy as np
   from yade import utils
   from yade.wrapper import RegularGrid

   grain = np.load("hostun-0000005_level_set_1.npy", allow_pickle=False)
   spacing = grain["spacing_um"].item() * 1e-6
   distance = grain["distance_um"] * 1e-6
   grid = RegularGrid(
       min=tuple(grain["origin_um"] * 1e-6),
       nGP=distance.shape, spacing=spacing,
   )
   O.bodies.append(utils.levelSetBody(
       grid=grid, distField=distance.tolist(), smearCoeff=2, nodesPath=1,
   ))

Regenerate clump CSVs
---------------------

Clump generation works directly from a labelled volume. Read the voxel size in micrometres
from the dataset metadata. For an isotropically binned image, multiply that voxel size by
the binning factor first.

.. code-block:: python

   import json
   from pathlib import Path

   from sand_atlas.io import load_data
   from sand_atlas.multisphere import labelled_image_to_multipheres

   metadata = json.loads(Path("couscous-0000003.json").read_text())
   labels = load_data("labelled.tif")
   labelled_image_to_multipheres(
       labels, "couscous-0000003", float(metadata["microns_per_pixel"]), "clump-output"
   )

The generator writes one CSV per grain and pass under ``clump-output/multisphere/``.
The four columns contain the sphere centre and radius in micrometres. Multiply all four
columns by ``1e-6`` to use metres.

Older exports may contain voxel coordinates despite the micrometre header. Regenerate
those files when possible. If using a known legacy export, multiply its centre coordinates
and radii by the dataset's voxel size in micrometres before converting to metres.
