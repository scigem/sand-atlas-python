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

An OpenVDB archive can contain occupancy grids. A simulation that expects a signed-distance
field must convert occupancy to distance values. If Blender with OpenVDB support is available,
``vdb_to_npy particle_00001.vdb`` exports the active grid's values to
``particle_00001.npy`` in the working directory. The array retains the grid values and
uses the lower active voxel as its origin.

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
