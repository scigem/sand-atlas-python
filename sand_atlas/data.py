"""Download public Sand Atlas dataset files."""

from contextlib import contextmanager
from operator import index
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import requests

__all__ = [
    "server_url",
    "list",
    "get_all",
    "get_by_id",
    "get_by_ids",
    "get_clump",
    "get_clumps",
    "get_level_set",
    "get_level_sets",
]

server_url = "https://data.scigem-eng.sydney.edu.au/"
_TIMEOUT = (10, 60)
_MESH_QUALITIES = ("ORIGINAL", "100", "30", "10", "3")
_CLUMP_QUALITIES = ("1", "2", "3", "4", "5")
_LEVEL_SET_SUFFIXES = {"vdb": "vdb", "yade": "npy"}


def list():
    """Return full slugs for downloadable datasets, or None on a request error."""
    try:
        response = requests.get(f"{_base_url()}/api/datasets", timeout=_TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        print(f"An error occurred: {error}")
        return None


def _base_url():
    return f"{server_url.rstrip('/')}/sand-atlas"


def _dataset_url(sand, name, *, api=False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sand):
        raise ValueError("Use a dataset slug from the Sand Atlas catalogue.")
    directory = "api/datasets" if api else "sands"
    return f"{_base_url()}/{directory}/{sand}/{name}"


def _quality(value, allowed, label="Quality"):
    quality = str(value)
    if quality not in allowed:
        raise ValueError(f"{label} must be one of " + ", ".join(allowed) + ".")
    return quality


def _particle_id(value):
    # The original single-particle endpoint also accepted decimal strings.
    particle_id = int(value) if isinstance(value, str) else index(value)
    if particle_id < 1:
        raise ValueError("Particle IDs start at 1.")
    return particle_id


def _download(url, destination):
    with requests.get(url, stream=True, timeout=_TIMEOUT) as response:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=64 * 1024):
            destination.write(chunk)


@contextmanager
def _output_file(path):
    """Write to a temporary file before replacing the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            yield temporary
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _save_file(url, destination):
    with _output_file(destination) as output:
        _download(url, output)
    return destination


def _save_archive(url, destination):
    with _output_file(destination) as output:
        _download(url, output)
        # Reject a non-ZIP response before replacing an existing download.
        with ZipFile(output):
            pass
    return destination


def get_all(sand, quality, *, output_dir="."):
    """Save the mesh archive as <sand>_<quality>.zip and return its Path.

    Use the full dataset slug, such as 'hostun-0000005'. On an HTTP or
    connection error, report the error and return None.
    """
    quality = _quality(quality, _MESH_QUALITIES)
    url = _dataset_url(sand, f"meshes_{quality}.zip")
    try:
        return _save_archive(url, Path(output_dir) / f"{sand}_{quality}.zip")
    except requests.RequestException as error:
        print(f"An error occurred: {error}")
        return None


def get_by_ids(sand, quality, ids, *, output_dir="."):
    """Download the selected STLs by canonical particle ID and return Paths in input order.

    The server returns one STL per unique ID. A missing ID raises FileNotFoundError
    before any STL files are saved.
    """
    quality = _quality(quality, _MESH_QUALITIES)
    mesh_url = _dataset_url(sand, f"meshes/{quality}", api=True)
    ids = [_particle_id(value) for value in ids]
    if not ids:
        return []

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {particle_id: output_dir / f"{sand}_{quality}_{particle_id}.stl" for particle_id in ids}
    with TemporaryDirectory(dir=output_dir) as temporary:
        staging = Path(temporary)
        for particle_id, path in paths.items():
            try:
                with (staging / path.name).open("wb") as output:
                    _download(f"{mesh_url}/{particle_id}", output)
            except requests.HTTPError as error:
                if error.response is not None and error.response.status_code == 404:
                    raise FileNotFoundError(f"Particle ID {particle_id} is not in {sand} at quality {quality}.") from error
                raise
        for path in paths.values():
            (staging / path.name).replace(path)
    return [paths[particle_id] for particle_id in ids]


def get_by_id(sand, quality, id, *, output_dir="."):
    """Save one mesh as <sand>_<quality>_<id>.stl and return its Path or None."""
    try:
        return get_by_ids(sand, quality, [id], output_dir=output_dir)[0]
    except (requests.RequestException, FileNotFoundError) as error:
        print(f"An error occurred: {error}")
        return None


def get_clump(sand, quality, id, *, output_dir="."):
    """Download one multisphere CSV by canonical particle ID and return its Path."""
    quality = _quality(quality, _CLUMP_QUALITIES)
    particle_id = _particle_id(id)
    url = _dataset_url(sand, f"clumps/{quality}/{particle_id}", api=True)
    path = Path(output_dir) / f"{sand}_clump_{quality}_{particle_id}.csv"
    return _save_file(url, path)


def get_clumps(sand, quality, *, output_dir="."):
    """Download all clump CSVs at a published quality as a ZIP and return its Path."""
    quality = _quality(quality, _CLUMP_QUALITIES)
    url = _dataset_url(sand, f"multisphere_{quality}.zip")
    return _save_archive(url, Path(output_dir) / f"{sand}_clumps_{quality}.zip")


def get_level_set(sand, format, particle_id, *, output_dir="."):
    """Download one level set by canonical particle ID and return its Path."""
    format = _quality(format, _LEVEL_SET_SUFFIXES, "Format")
    particle_id = _particle_id(particle_id)
    url = _dataset_url(sand, f"level-sets/{format}/{particle_id}", api=True)
    suffix = _LEVEL_SET_SUFFIXES[format]
    path = Path(output_dir) / f"{sand}_level_set_{particle_id}.{suffix}"
    return _save_file(url, path)


def get_level_sets(sand, format="vdb", *, output_dir="."):
    """Download a dataset's VDB or YADE level-set archive and return its Path."""
    format = _quality(format, _LEVEL_SET_SUFFIXES, "Format")
    url = _dataset_url(sand, f"level-sets/{format}", api=True)
    suffix = "" if format == "vdb" else f"_{format}"
    return _save_archive(url, Path(output_dir) / f"{sand}_level_sets{suffix}.zip")
