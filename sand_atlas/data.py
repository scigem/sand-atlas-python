"""Download public Sand Atlas dataset files."""

from contextlib import contextmanager
from operator import index
from pathlib import Path, PurePosixPath
import re
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryFile
from urllib.parse import urlsplit
from xml.etree import ElementTree
from zipfile import ZipFile

import requests

__all__ = ["server_url", "list", "get_all", "get_by_id", "get_by_ids", "get_clump", "get_clumps", "get_level_sets"]

server_url = "https://data.scigem-eng.sydney.edu.au/"
_SITEMAP_URL = "https://sand-atlas.scigem.com/sitemap.xml"
_TIMEOUT = (10, 60)
_MESH_QUALITIES = ("ORIGINAL", "100", "30", "10", "3")
_CLUMP_QUALITIES = ("1", "2", "3", "4", "5")


def list():
    """Return the full dataset slugs from the public catalogue, or None on a request error."""
    try:
        response = requests.get(_SITEMAP_URL, timeout=_TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as error:
        print(f"An error occurred: {error}")
        return None
    sitemap = ElementTree.fromstring(response.content)
    paths = (PurePosixPath(urlsplit(location.text or "").path) for location in sitemap.iterfind(".//{*}loc"))
    return sorted({path.name for path in paths if path.parent == PurePosixPath("/sands")})


def _dataset_url(sand, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sand):
        raise ValueError("Use a dataset slug from the Sand Atlas catalogue.")
    base = server_url.rstrip("/")
    return f"{base}/sand-atlas/sands/{sand}/{name}"


def _quality(value, allowed):
    quality = str(value)
    if quality not in allowed:
        raise ValueError("Quality must be one of " + ", ".join(allowed) + ".")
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
    """Download a mesh archive once and save the selected STLs in ID order.

    Return a list of Paths. A missing ID raises FileNotFoundError before any
    STL files are saved. The dataset slug includes its numeric suffix.
    """
    quality = _quality(quality, _MESH_QUALITIES)
    url = _dataset_url(sand, f"meshes_{quality}.zip")
    ids = [_particle_id(value) for value in ids]
    if not ids:
        return []
    members = [f"particle_{particle_id:05d}.stl" for particle_id in ids]
    paths = [Path(output_dir) / f"{sand}_{quality}_{particle_id}.stl" for particle_id in ids]
    with TemporaryFile() as archive:
        _download(url, archive)
        with ZipFile(archive) as meshes:
            available = set(meshes.namelist())
            missing = [particle_id for particle_id, member in zip(ids, members) if member not in available]
            if missing:
                raise FileNotFoundError(f"Particle IDs {missing} are not in {sand} at quality {quality}.")
            for member, path in zip(members, paths):
                with meshes.open(member) as mesh, _output_file(path) as output:
                    copyfileobj(mesh, output)
    return paths


def get_by_id(sand, quality, id, *, output_dir="."):
    """Save one mesh as <sand>_<quality>_<id>.stl and return its Path or None."""
    try:
        return get_by_ids(sand, quality, [id], output_dir=output_dir)[0]
    except (requests.RequestException, FileNotFoundError) as error:
        print(f"An error occurred: {error}")
        return None


def get_clump(sand, quality, id, *, output_dir="."):
    """Download one public multisphere CSV and return the saved Path."""
    quality = _quality(quality, _CLUMP_QUALITIES)
    particle_id = _particle_id(id)
    member = f"particle_{particle_id:06d}.csv"
    url = _dataset_url(sand, f"multisphere/quality_{quality}/{member}")
    path = Path(output_dir) / f"{sand}_clump_{quality}_{particle_id}.csv"
    with _output_file(path) as output:
        _download(url, output)
    return path


def get_clumps(sand, quality, *, output_dir="."):
    """Download all clump CSVs at a published quality as a ZIP and return its Path."""
    quality = _quality(quality, _CLUMP_QUALITIES)
    url = _dataset_url(sand, f"multisphere_{quality}.zip")
    return _save_archive(url, Path(output_dir) / f"{sand}_clumps_{quality}.zip")


def get_level_sets(sand, *, output_dir="."):
    """Download a dataset's OpenVDB archive and return the saved Path."""
    url = _dataset_url(sand, "level_sets.zip")
    return _save_archive(url, Path(output_dir) / f"{sand}_level_sets.zip")
