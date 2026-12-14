import os
import numpy
import argparse
import subprocess
import pandas as pd
from tqdm import tqdm
from skimage.measure import label, regionprops, regionprops_table
from skimage.morphology import closing
from skimage.filters import threshold_otsu, gaussian
import sand_atlas.io
from sand_atlas.level_sets import save_yade_level_set
import sand_atlas.video
import sand_atlas.particle
import sand_atlas.clean
import sand_atlas.preflight

# import sand_atlas.multisphere
import spam.label


def gray_to_bw(data, threshold=None, blur=None):
    """
    Apply a threshold to the data loaded from a file.

    Parameters:
    filename (str): The path to the file containing the data.
    threshold (float, optional): The threshold value to apply. If None, Otsu's method is used to determine the threshold.
    blur (float, optional): The sigma value for Gaussian blur. If provided, the data will be blurred before thresholding.

    Returns:
    numpy.ndarray: A binary array where values above the threshold are True and values below are False.
    """

    if threshold is None:
        threshold = threshold_otsu(data)

    if blur is not None:
        data = gaussian(data, sigma=blur)

    print(f"Thresholding at {threshold}")
    binary = data > threshold

    return binary


def _minimum_voxels(metadata, override):
    """An explicit CLI or Python argument takes precedence over the dataset setting."""
    value = metadata.get("minimum_voxels") if override is None else override
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, numpy.integer)) or value < 1):
        raise ValueError("minimum_voxels must be a positive integer")
    return value


def _add_minimum_voxels(parser):
    parser.add_argument(
        "--minimum-voxels",
        type=int,
        default=None,
        help="Minimum particle size in voxels after binning (inclusive). Overrides JSON minimum_voxels.",
    )


def label_binary_data(binary_data, minimum_voxels=100):
    """
    Labels connected components in a binary data array.

    This function takes a binary data array, performs a morphological closing operation
    using a 3x3x3 structuring element, and then labels the connected components in the
    closed binary data. Labelled areas smaller than minimum_voxels are then removed and the
    array is relabelled sequentially.

    Parameters:
    binary_data (numpy.ndarray): A 3D binary data array where the connected components are to be labeled.
    minimum_voxels (int): Minimum number of voxels to retain a particle, inclusive.

    Returns:
    numpy.ndarray: A 3D array with the same shape as `binary_data`, where each connected component is assigned a unique integer label.
    """

    _minimum_voxels({}, minimum_voxels)
    cube = numpy.ones((3, 3, 3), dtype="uint8")
    closed = closing(binary_data, cube)

    labelled = label(closed)
    print(f"Labelled {labelled.max()} regions. Filtering out regions less than {minimum_voxels} voxels.")

    sizes = numpy.bincount(labelled.ravel())
    keep = sizes >= minimum_voxels
    keep[0] = False
    mapping = numpy.cumsum(keep, dtype=labelled.dtype)
    mapping[~keep] = 0
    return mapping[labelled]


def filter_particles_touching_edges(labelled_data, minimum_voxels=1):
    """
    Remove particles that touch the image boundary and relabel the remaining particles sequentially.

    :param numpy.ndarray labelled_data: A 3D array of integer particle labels.
    :param int minimum_voxels: Keep labels with at least this many voxels.
    :returns: The interior particles, with consecutive labels starting at 1.
    :rtype: numpy.ndarray
    """

    _minimum_voxels({}, minimum_voxels)
    filtered_data = numpy.zeros_like(labelled_data)
    props = regionprops(labelled_data)
    nx, ny, nz = labelled_data.shape
    next_label = 1

    for prop in props:
        x_min, y_min, z_min, x_max, y_max, z_max = prop.bbox

        if x_min == 0 or y_min == 0 or z_min == 0 or x_max == nx or y_max == ny or z_max == nz:
            continue

        if minimum_voxels > 1 and prop.num_pixels < minimum_voxels:
            continue

        crop = labelled_data[x_min:x_max, y_min:y_max, z_min:z_max]
        filtered_crop = filtered_data[x_min:x_max, y_min:y_max, z_min:z_max]
        filtered_crop[crop == prop.label] = next_label
        next_label += 1

    num_remaining = next_label - 1
    print(f"Removed {len(props) - num_remaining} edge or undersized labels. {num_remaining} labels remain.")
    return filtered_data


def safe_true_sphericity(labelled_data, boundingBoxes=None, centresOfMass=None):
    """
    Calculate sphericity while tolerating degenerate particles that cannot be surfaced.

    Some particles can collapse to a constant-valued cropped volume inside
    ``spam.label.trueSphericity``. In that case ``skimage.measure.marching_cubes`` raises
    ``ValueError('Surface level must be within volume data range.')``. Rather than aborting the
    whole sample, fall back to per-particle evaluation and mark only the problematic particles as
    missing.
    """

    try:
        return spam.label.trueSphericity(
            labelled_data,
            boundingBoxes=boundingBoxes,
            centresOfMass=centresOfMass,
        )
    except ValueError as exc:
        if "Surface level must be within volume data range." not in str(exc):
            raise

    num_particles = int(numpy.amax(labelled_data))
    sphericity = numpy.full(num_particles + 1, numpy.nan, dtype=float)
    sphericity[0] = 0.0
    failed_particles = []

    for label_id in range(1, num_particles + 1):
        single_particle = (labelled_data == label_id).astype(numpy.uint8)

        if not numpy.any(single_particle):
            continue

        single_bounding_boxes = spam.label.boundingBoxes(single_particle)
        single_centres_of_mass = spam.label.centresOfMass(single_particle, boundingBoxes=single_bounding_boxes)

        try:
            single_sphericity = spam.label.trueSphericity(
                single_particle,
                boundingBoxes=single_bounding_boxes,
                centresOfMass=single_centres_of_mass,
            )
            sphericity[label_id] = single_sphericity[1]
        except ValueError as particle_exc:
            if "Surface level must be within volume data range." not in str(particle_exc):
                raise
            failed_particles.append(label_id)

    if failed_particles:
        print(
            f" Warning: skipped true sphericity for {len(failed_particles)} degenerate particle(s):"
            f" {failed_particles}"
        )

    return sphericity


def safe_compactness(labelled_data, volumes=None, boundingBoxes=None, centresOfMass=None):
    """
    Calculate compactness while tolerating particles that cannot be surfaced.

    Some particles can collapse to a constant-valued cropped volume inside
    ``sand_atlas.particle.compactness``. In that case ``skimage.measure.marching_cubes`` raises
    ``ValueError('Surface level must be within volume data range.')``. Rather than aborting the
    whole sample, fall back to per-particle evaluation and mark only the problematic particles as
    missing.
    """

    try:
        return sand_atlas.particle.compactness(
            labelled_data,
            volumes=volumes,
            boundingBoxes=boundingBoxes,
            centresOfMass=centresOfMass,
        )
    except ValueError as exc:
        if "Surface level must be within volume data range." not in str(exc):
            raise

    num_particles = int(numpy.amax(labelled_data))
    compactness = numpy.full(num_particles + 1, numpy.nan, dtype=float)
    compactness[0] = 0.0
    failed_particles = []

    for label_id in range(1, num_particles + 1):
        single_particle = (labelled_data == label_id).astype(numpy.uint8)

        if not numpy.any(single_particle):
            continue

        single_bounding_boxes = spam.label.boundingBoxes(single_particle)
        single_centres_of_mass = spam.label.centresOfMass(single_particle, boundingBoxes=single_bounding_boxes)
        single_volumes = spam.label.volumes(single_particle, boundingBoxes=single_bounding_boxes)

        try:
            single_compactness = sand_atlas.particle.compactness(
                single_particle,
                volumes=single_volumes,
                boundingBoxes=single_bounding_boxes,
                centresOfMass=single_centres_of_mass,
            )
            compactness[label_id] = single_compactness[1]
        except ValueError as particle_exc:
            if "Surface level must be within volume data range." not in str(particle_exc):
                raise
            failed_particles.append(label_id)

    if failed_particles:
        print(
            f" Warning: skipped compactness for {len(failed_particles)} degenerate particle(s):" f" {failed_particles}"
        )

    return compactness


def labelled_image_to_mesh(labelled_data, sand_type, microns_per_voxel, output_dir, debug=False, minimum_voxels=1):
    """
    Exports labelled particles as STL meshes, OpenVDB occupancy and YADE distance fields.

    Parameters:
    labelled_data (numpy.ndarray): 3D array where each voxel is labelled with an integer indicating the particle it belongs to.
    sand_type (str): Type of sand being processed.
    microns_per_voxel (float): Size of each voxel in microns.
    output_dir (str): Directory where output files will be saved.
    debug (bool, optional): If True, enables debug mode. Default is False.
    minimum_voxels (int): Minimum number of voxels to retain a particle, inclusive.

    Returns:
    None

    This function processes the labelled image data to identify individual particles, filters out particles touching the edges,
    and saves each particle as a .npy file. It then calls a Blender script to convert these .npy files into 3D mesh files.
    """
    blender_script_path = sand_atlas.video.resolve_path_for_blender("blender_scripts/vdb.py")

    os.makedirs(output_dir, exist_ok=True)

    for subfolder in ["npy", "stl_3", "stl_10", "stl_30", "stl_100", "stl_ORIGINAL", "vdb", "yade"]:
        if not os.path.exists(f"{output_dir}/{subfolder}/"):
            os.mkdir(f"{output_dir}/{subfolder}/")

    filtered_labelled_data = filter_particles_touching_edges(labelled_data, minimum_voxels)

    num_particles = numpy.amax(filtered_labelled_data)
    print(f"Found {num_particles} labels")

    spacing = (microns_per_voxel,) * 3
    props = regionprops(filtered_labelled_data, spacing=spacing)
    print("Calculated region properties")

    j = 0

    for i in tqdm(range(num_particles)):
        x_min, y_min, z_min, x_max, y_max, z_max = props[i].bbox

        crop = filtered_labelled_data[x_min:x_max, y_min:y_max, z_min:z_max]

        this_particle = crop == props[i].label

        this_particle = remove_disconnected_regions(this_particle)
        particle_name = f"particle_{props[i].label:05}"
        save_yade_level_set(this_particle, microns_per_voxel, f"{output_dir}/yade/{particle_name}.npy")

        this_particle = numpy.pad(this_particle, 1, mode="constant")

        outname = f"{output_dir}/npy/{particle_name}.npy"
        numpy.save(outname, this_particle)

        subprocess.run(
            [
                "blender",
                "--background",
                "-noaudio",
                "--python",
                blender_script_path,
                "--",
                outname,
                str(microns_per_voxel),
            ]
        )

        j += 1
    print(f"{j} out of {num_particles} particles saved to disk")


def remove_disconnected_regions(crop):
    """
    Remove disconnected regions from a binary mask, keeping only the largest connected component.
    Parameters:
    crop (numpy.ndarray): A binary mask where the connected components are to be identified.
    Returns:
    numpy.ndarray: A binary mask with only the largest connected component retained.
    """

    # Label connected components within this mask
    connected_components = label(crop > 0)

    # Find the size of each connected component
    component_sizes = numpy.bincount(connected_components.ravel())

    # Ignore the background (component 0)
    component_sizes[0] = 0

    # Find the largest connected component
    largest_component = numpy.argmax(component_sizes)

    # Add the largest component to the cleaned labels
    cleaned_crop = numpy.zeros_like(crop, dtype=bool)
    cleaned_crop[connected_components == largest_component] = True

    return cleaned_crop


def _validate_compactness(sphericity, compactness):
    """Check the shared surface-area identity, skipping unsurfaced particles."""
    expected = numpy.asarray(sphericity[1:], dtype=float) ** 3
    actual = compactness[1:]
    measured = ~numpy.isnan(expected) & ~numpy.isnan(actual)
    # Both descriptors are stored as float32. An absolute tolerance could hide underflow to zero.
    valid = numpy.isfinite(expected) & numpy.isfinite(actual) & numpy.isclose(actual, expected, rtol=1e-6, atol=0)
    invalid = numpy.flatnonzero(measured & ~valid) + 1
    if invalid.size:
        raise ValueError(
            f"Compactness differs from true sphericity cubed for {invalid.size} particle(s). "
            f"First affected labels: {invalid[:10].tolist()}"
        )


def get_particle_properties(labelled_data, microns_per_voxel, minimum_voxels=1):
    """
    Calculate particle properties from labelled and raw image data.

    Parameters:
    labelled_data (ndarray): The labelled image data where each particle is assigned a unique label.
    microns_per_voxel (float): The size of each voxel in microns.
    minimum_voxels (int): Minimum number of voxels to retain a particle, inclusive.

    Returns:
    DataFrame: A pandas DataFrame containing the calculated properties for each particle:
    - Volume (µm³): The volume of each particle.
    - Equivalent Diameter (µm): The diameter of a sphere with the same volume as the particle.
    - Major Axis Length (µm): The length of the major axis of the particle.
    - Minor Axis Length (µm): The length of the minor axis of the particle.
    - Aspect Ratio: The ratio of the major axis length to the minor axis length.
    """

    import spam.label

    header = [
        "Volume (µm³)",
        "Equivalent Diameter (µm)",
        "Major Axis Length (µm)",
        "Middle Axis Length (µm)",
        "Minor Axis Length (µm)",
        # 'Major Eigenvector','Middle Eigenvector','Minor Eigenvector',
        "True Sphericity (-)",
        "Convexity (-)",
        "Flatness (-)",
        "Elongation (-)",
        "Compactness (-)",
    ]

    filtered_labelled_data = filter_particles_touching_edges(labelled_data, minimum_voxels)
    num_particles = numpy.amax(filtered_labelled_data)

    if num_particles == 0:
        return pd.DataFrame(columns=header)

    print("\nCalculating particle properties...")
    # output[:, 0] = numpy.unique(labelled_data) # labels
    print("\tboundingBoxes...", end="")
    boundingBoxes = spam.label.boundingBoxes(filtered_labelled_data)
    print(" Done.")
    print("\tcentresOfMass...", end="")
    centresOfMass = spam.label.centresOfMass(filtered_labelled_data, boundingBoxes=boundingBoxes)
    print(" Done.")
    print("\tvolumes...", end="")
    volumes = spam.label.volumes(filtered_labelled_data, boundingBoxes=boundingBoxes)
    print(" Done.")

    if len(volumes) != num_particles + 1:
        raise ValueError(
            f"Expected {num_particles + 1} volume entries (background + {num_particles} particles),"
            f" but got {len(volumes)}."
        )

    output = numpy.zeros((num_particles, len(header)))
    print("\tradii...", end="")
    radii = spam.label.equivalentRadii(filtered_labelled_data, boundingBoxes=boundingBoxes, volumes=volumes)
    print(" Done.")
    print("\tellipse_axes...", end="")
    ellipse_axes = spam.label.ellipseAxes(filtered_labelled_data, volumes)  # ellipse_axes
    print(" Done.")
    print("\tsphericity...", end="")
    sphericity = safe_true_sphericity(filtered_labelled_data, boundingBoxes=boundingBoxes, centresOfMass=centresOfMass)
    print(" Done.")
    nProcesses_convex_volume = 4
    print(f"\tconvex_volume (using {nProcesses_convex_volume} processes)...", end="")
    convex_volume = spam.label.convexVolume(
        filtered_labelled_data,
        boundingBoxes=boundingBoxes,
        centresOfMass=centresOfMass,
        nProcesses=nProcesses_convex_volume,
    )
    print(" Done.")
    print("\tcompactness...", end="")
    compactness = safe_compactness(
        filtered_labelled_data, boundingBoxes=boundingBoxes, centresOfMass=centresOfMass, volumes=volumes
    )  # compactness
    print(" Done.")

    _validate_compactness(sphericity, compactness)
    output[:, 0] = (float(microns_per_voxel)**3) * volumes[1:]  # volume
    output[:, 1] = 2 * microns_per_voxel * radii[1:]  # diameter
    output[:, 2:5] = 2 * microns_per_voxel * ellipse_axes[1:]  # major, middle, minor axes
    output[:, 5] = sphericity[1:]  # true_sphericity
    output[:, 6] = volumes[1:] / convex_volume[1:]  # convexity
    output[:, 7] = ellipse_axes[1:, 2] / ellipse_axes[1:, 1]  # flatness
    output[:, 8] = ellipse_axes[1:, 1] / ellipse_axes[1:, 0]  # elongation
    output[:, 9] = compactness[1:]  # compactness

    # numpy.savetxt(filename, output, header=','.join(header), delimiter=',', comments='')
    df = pd.DataFrame(output, columns=header)
    df.index = df.index + 1  # Start indexing at 1
    return df

    # props = regionprops_table(
    #     labelled_data,
    #     intensity_image=raw_data,
    #     spacing=(microns_per_voxel, microns_per_voxel, microns_per_voxel),
    #     properties=("area", "equivalent_diameter", "major_axis_length", "minor_axis_length"),
    # )

    # df = pd.DataFrame(props)
    # df.index = df.index + 1  # Start indexing at 1
    # df["Aspect Ratio"] = df["major_axis_length"] / df["minor_axis_length"]

    # return df.rename(
    #     columns={
    #         "area": "Volume (µm³)",
    #         "equivalent_diameter": "Equivalent Diameter (µm)",
    #         "major_axis_length": "Major Axis Length (µm)",
    #         "minor_axis_length": "Minor Axis Length (µm)",
    #     }
    # )


def clean_labels_script():
    """
    Parses command-line arguments and performs label cleaning on a sand sample.
    This script takes a file containing labelled data and processes it using the specified
    number of processors and verbosity level.

    Command-line arguments:
    - label (str): The path to the file containing the labelled data.
    - --num_processors (int, optional): The number of processors to use (default is 4).
    - --verbosity (int, optional): The verbosity level of the output (default is 0).

    Returns:
    None
    """

    parser = argparse.ArgumentParser(description="Perform a full analysis of a sand sample.")
    parser.add_argument("label", type=str, help="The path to the file containing the labelled data.")
    parser.add_argument("--num_processors", type=int, help="The number of processors to use", default=4)
    parser.add_argument("--verbosity", type=int, help="How noisy", default=0)

    args = parser.parse_args()

    sand_atlas.clean.clean_labels(args.label, num_processors=args.num_processors, verbosity=args.verbosity)


def full_analysis_script():
    """
    Perform a full analysis of a sand sample based on provided arguments.

    This function sets up an argument parser to handle command-line arguments for analyzing a sand sample.
    It requires a JSON file describing the data and optionally accepts paths to raw and labelled data files,
    a threshold value, a sigma value for Gaussian blur, and a binning factor.

    Command-line Arguments:
    - json (str): The path to the JSON file containing the description of the data.
    - --raw (str, optional): The path to the file containing the raw data. Default is None.
    - --label (str, optional): The path to the file containing the labelled data. Default is None.
    - --threshold (int, optional): The threshold value to use. Default is None.
    - --blur (float, optional): The sigma value for Gaussian blur. Default is None.
    - --binning (int, optional): The binning factor to use. Default is None.

    Returns:
    None

    Raises:
    SystemExit: If neither raw data file nor labelled data file is provided.
    """
    parser = argparse.ArgumentParser(description="Perform a full analysis of a sand sample.")
    parser.add_argument("json", type=str, help="The path to the json file containing the description of the data.")
    parser.add_argument("--raw", type=str, help="The path to the file containing the raw data.", default=None)
    parser.add_argument("--label", type=str, help="The path to the file containing the labelled data.", default=None)
    parser.add_argument("--threshold", type=int, help="The threshold value to use.", default=None)
    parser.add_argument("--blur", type=float, help="The sigma value for Gaussian blur.", default=None)
    _add_minimum_voxels(parser)
    parser.add_argument("--binning", type=int, help="The binning factor to use.", default=None)

    args = parser.parse_args()

    if args.raw is None and args.label is None:
        print("You must provide a raw data file, a labelled data file or both. Try `sand_atlas_process --help`.")
        return

    full_analysis(
        args.json,
        raw_data_filename=args.raw,
        labelled_data_filename=args.label,
        threshold=args.threshold,
        blur=args.blur,
        binning=args.binning,
        minimum_voxels=args.minimum_voxels,
    )


def properties_script():
    """
    Perform a full analysis of a sand sample based on provided JSON and label data files.

    This script processes the input JSON file to extract metadata and uses the label data file
    to compute particle properties. Optionally, raw data and binning factor can be provided
    to adjust the analysis.

    Command-line Arguments:
    - json (str): The path to the JSON file containing the description of the data.
    - label (str): The path to the file containing the labelled data.
    - --binning (int, optional): The binning factor to use. Default is None.
    - --output (str, optional): The path to the output file. Default is "summary.csv".

    The script performs the following steps:
    1. Parses command-line arguments.
    2. Validates the existence of the JSON file.
    3. Loads and processes the JSON data to extract the microns per voxel.
    4. Loads and optionally bins the label data.
    5. Loads and optionally bins the raw data if provided.
    6. Computes particle properties using the label and raw data.
    7. Saves the computed properties to a CSV file.

    Returns:
    None
    """
    parser = argparse.ArgumentParser(description="Perform a full analysis of a sand sample.")
    parser.add_argument("json", type=str, help="The path to the json file containing the description of the data.")
    parser.add_argument("label", type=str, help="The path to the file containing the labelled data.", default=None)
    # parser.add_argument("--raw", type=str, help="The path to the file containing the raw data.", default=None)
    _add_minimum_voxels(parser)
    parser.add_argument("--binning", type=int, help="The binning factor to use.", default=None)
    parser.add_argument("--output", type=str, help="The path to the output file.", default="summary.csv")

    args = parser.parse_args()

    if not os.path.exists(args.json):
        print("The JSON file does not exist.")
        return
    else:
        json_data = sand_atlas.io.load_json(args.json)
        microns_per_voxel = float(json_data["microns_per_pixel"])
        if args.binning is not None:
            microns_per_voxel *= float(args.binning)

    minimum_voxels = _minimum_voxels(json_data, args.minimum_voxels)
    label_data = sand_atlas.io.load_data(args.label)
    label_data = spam.label.label.makeLabelsSequential(label_data)

    if args.binning is not None:
        label_data = bin_data(label_data, args.binning)
    # if args.raw is not None:
    #     raw_data = sand_atlas.io.load_data(args.raw)
    #     if args.binning is not None:
    #         raw_data = bin_data(raw_data, args.binning)
    # else:
    #     raw_data = None

    df = get_particle_properties(label_data, microns_per_voxel, minimum_voxels=minimum_voxels or 1)
    # df.to_csv(f"{json_data["URI"]}-summary.csv", index_label="Particle ID")
    df.to_csv(args.output, index_label="Particle ID")


def vdb_to_npy():
    """
    Converts a VDB file to a NumPy .npy file using a Blender script.

    This function checks if the Blender command is available, parses the command-line arguments to get the VDB filename,
    constructs the path to the Blender script, and runs the Blender script in the background to perform the conversion.

    Args:
        None

    Command-line Arguments:
        vdb_filename (str): The path to the VDB file to be converted.

    Raises:
        SystemExit: If the Blender command is not available or if there are issues with the command-line arguments.
    """
    sand_atlas.io.check_blender_command()

    parser = argparse.ArgumentParser(description="Convert a VDB file to a NumPy .npy file.")
    parser.add_argument("vdb_filename", type=str, help="The path to the VDB file.")

    args = parser.parse_args()

    blender_script_path = sand_atlas.video.resolve_path_for_blender("blender_scripts/vdb_to_npy.py")

    subprocess.run(
        ["blender", "--background", "-noaudio", "--python-exit-code", "1", "--python", blender_script_path,
         "--", args.vdb_filename],
        check=True,
    )


def full_analysis(
    json_filename,
    raw_data_filename=None,
    labelled_data_filename=None,
    threshold=None,
    blur=None,
    binning=None,
    minimum_voxels=None,
):
    """
    Perform a full analysis of sand particle data.

    This function performs a comprehensive analysis of sand particle data, including loading raw and labelled data,
    processing the data, generating 3D meshes, creating videos, and saving results.

    Parameters:
    -----------
    json_filename : str
        Path to the JSON file containing metadata and configuration.
    raw_data_filename : str, optional
        Path to the raw data file. If None, the function will skip loading raw data.
    labelled_data_filename : str, optional
        Path to the labelled data file. If None, the function will generate labelled data from raw data.
    threshold : float, optional
        Threshold value for converting grayscale images to binary images. Used if labelled data needs to be generated.
    blur : float, optional
        Blur value for preprocessing the raw data before thresholding. Used if labelled data needs to be generated.
    minimum_voxels : int, optional
        Minimum label size after binning. Overrides the dataset metadata.
    binning : int, optional
        Binning factor to downsample the data. If provided, the data will be downsampled by this factor.

    Returns:
    --------
    None
    """
    sand_atlas.io.check_blender_command()
    sand_atlas.io.check_ffmpeg_command()

    if not os.path.exists(json_filename):
        print("The JSON file does not exist.")
        return
    else:
        sand_type = json_filename.split("/")[-1].split(".")[0]
        json_data = sand_atlas.io.load_json(json_filename)
        microns_per_voxel = float(json_data["microns_per_pixel"])
        if binning is not None:
            microns_per_voxel *= float(binning)

    minimum_voxels = _minimum_voxels(json_data, minimum_voxels)
    output_dir = f"output/{sand_type}"
    if minimum_voxels is not None:
        # Keep cached labels, CSVs and mesh archives from different cutoffs separate.
        output_dir += f"/min-{minimum_voxels}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if not os.path.exists(f"{output_dir}/upload"):
        os.makedirs(f"{output_dir}/upload")

    if raw_data_filename is not None:
        raw_data = sand_atlas.io.load_data(raw_data_filename)
        if binning is not None:
            raw_data = bin_data(raw_data, binning)
    else:
        raw_data = None

    if labelled_data_filename is None:
        labelled_data_filename = f"{output_dir}/upload/{sand_type}-labelled.tif"

    properties_filename = f"{output_dir}/{sand_type}.csv"

    if os.path.exists(labelled_data_filename):
        labelled_data = sand_atlas.io.load_data(labelled_data_filename)
        if binning is not None:
            labelled_data = bin_data(labelled_data, binning)
    else:
        if raw_data is None:
            raise ValueError("Raw data is required to generate labelled data.")
        binary_data = gray_to_bw(raw_data, threshold, blur)
        labelled_data = label_binary_data(binary_data, minimum_voxels=minimum_voxels or 100)

    if minimum_voxels is not None:
        # Keep exported image IDs aligned with both the mesh and property pipelines.
        labelled_data = filter_particles_touching_edges(labelled_data, minimum_voxels)
        if not numpy.any(labelled_data):
            raise ValueError("No interior particles meet the minimum voxel count")
    if not os.path.exists(labelled_data_filename):
        sand_atlas.io.save_data(labelled_data, labelled_data_filename, microns_per_voxel=microns_per_voxel)

    labelled_image_to_mesh(labelled_data, sand_type, microns_per_voxel, output_dir, debug=False)

    # os.makedirs(f"{output_dir}/multisphere/", exist_ok=True)
    # sand_atlas.multisphere.labelled_image_to_multipheres(
    #     labelled_data, sand_type, microns_per_voxel, output_dir, debug=False
    # )

    sand_atlas.io.make_zips(output_dir, output_dir + "/upload/")

    if not os.path.exists(properties_filename):
        df = get_particle_properties(labelled_data, microns_per_voxel)
        df.to_csv(properties_filename, index_label="Particle ID")

    stl_foldername = f"{output_dir}/stl_ORIGINAL"
    print("Making website videos")
    sand_atlas.video.make_website_video(stl_foldername, f"{output_dir}/upload/")
    # print("Making individual videos")
    # sand_atlas.video.make_individual_videos(stl_foldername, f"{output_dir}/media/")

    if raw_data is not None and not os.path.exists(f"{output_dir}/upload/{sand_type}-raw.tif"):
        sand_atlas.io.save_data(
            raw_data, f"{output_dir}/upload/{sand_type}-raw.tif", microns_per_voxel=microns_per_voxel
        )
    if not os.path.exists(f"{output_dir}/upload/{sand_type}-labelled.tif"):
        sand_atlas.io.save_data(
            labelled_data, f"{output_dir}/upload/{sand_type}-labelled.tif", microns_per_voxel=microns_per_voxel
        )


def bin_data(data, factor):
    """
    Downsample a 3D data array by a given factor.

    Parameters:
    data (numpy.ndarray): The 3D data array to be downsampled.
    factor (int): The downsampling factor.

    Returns:
    numpy.ndarray: The downsampled 3D data array.
    """

    # return data[::factor, ::factor, ::factor]

    # Trim the array to make each dimension divisible by the factor
    trimmed_shape = (
        data.shape[0] - data.shape[0] % factor,
        data.shape[1] - data.shape[1] % factor,
        data.shape[2] - data.shape[2] % factor,
    )

    trimmed_array = data[: trimmed_shape[0], : trimmed_shape[1], : trimmed_shape[2]]

    # Calculate the shape of the downscaled array
    new_shape = (trimmed_shape[0] // factor, trimmed_shape[1] // factor, trimmed_shape[2] // factor)

    # Reshape and compute the median for each block
    original_dtype = data.dtype  # Preserve the original data type

    downscaled_array = numpy.median(
        trimmed_array.reshape(new_shape[0], factor, new_shape[1], factor, new_shape[2], factor), axis=(1, 3, 5)
    ).astype(original_dtype)

    return downscaled_array
