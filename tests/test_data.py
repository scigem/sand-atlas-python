import json
from io import BytesIO
from zipfile import BadZipFile, ZipFile

import pytest

from sand_atlas import data


class DummyResponse:
    def __init__(self, content=b"", status_code=200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise data.requests.HTTPError(response=self)

    def json(self):
        return json.loads(self.content)

    def iter_content(self, chunk_size):
        midpoint = len(self.content) // 2
        yield self.content[:midpoint]
        yield self.content[midpoint:]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None


@pytest.fixture
def mesh_zip():
    contents = BytesIO()
    with ZipFile(contents, "w") as archive:
        archive.writestr("particle_00019.stl", b"first STL")
        archive.writestr("particle_00020.stl", b"second STL")
        archive.writestr("../ignored.stl", b"unselected")
    return contents.getvalue()


def mock_download(monkeypatch, response):
    calls = []

    def fake_get(url, **options):
        calls.append((url, options))
        return response[url.rsplit("/", 1)[-1]] if isinstance(response, dict) else response

    monkeypatch.setattr(data.requests, "get", fake_get)
    return calls


def test_list_returns_full_unique_slugs(monkeypatch):
    response = DummyResponse(b'["ottawa-0000008", "ottawa-0000009"]')
    calls = mock_download(monkeypatch, response)
    assert data.list() == ["ottawa-0000008", "ottawa-0000009"]
    assert calls[0][0].endswith("/sand-atlas/api/datasets")

def test_get_all_rejects_invalid_quality():
    with pytest.raises(ValueError, match="Quality must be one of"):
        data.get_all("hostun-0000005", "BAD")


def test_get_all_streams_zip_to_disk(monkeypatch, tmp_path, mesh_zip):
    calls = mock_download(monkeypatch, DummyResponse(mesh_zip))
    path = data.get_all("hostun-0000005", 3, output_dir=tmp_path)
    assert path == tmp_path / "hostun-0000005_3.zip"
    assert path.read_bytes() == mesh_zip
    assert calls[0][0].endswith("/hostun-0000005/meshes_3.zip")
    assert calls[0][1]["stream"] is True


def test_get_by_ids_downloads_one_file_per_unique_id_in_requested_order(monkeypatch, tmp_path):
    calls = mock_download(monkeypatch, {"20": DummyResponse(b"second STL"), "19": DummyResponse(b"first STL")})
    paths = data.get_by_ids("hostun-0000005", "3", [20, 19, 20], output_dir=tmp_path)
    assert [path.name for path in paths] == [
        "hostun-0000005_3_20.stl", "hostun-0000005_3_19.stl", "hostun-0000005_3_20.stl",
    ]
    assert [path.read_bytes() for path in paths] == [b"second STL", b"first STL", b"second STL"]
    assert [url.rsplit("/", 1)[-1] for url, _ in calls] == ["20", "19"]
    assert all("/api/datasets/hostun-0000005/meshes/3/" in url for url, _ in calls)
    assert set(tmp_path.iterdir()) == set(paths)


def test_get_by_id_keeps_the_original_filename(monkeypatch, tmp_path):
    calls = mock_download(monkeypatch, DummyResponse(b"first STL"))
    path = data.get_by_id("hostun-0000005", "3", "00019", output_dir=tmp_path)
    assert path == tmp_path / "hostun-0000005_3_19.stl"
    assert path.read_bytes() == b"first STL"
    assert calls[0][0].endswith("/api/datasets/hostun-0000005/meshes/3/19")


def test_missing_id_does_not_replace_or_save_other_files(monkeypatch, tmp_path):
    mock_download(monkeypatch, {"19": DummyResponse(b"first STL"), "7": DummyResponse(status_code=404)})
    path = tmp_path / "hostun-0000005_3_19.stl"
    path.write_bytes(b"previous STL")
    with pytest.raises(FileNotFoundError, match=r"ID 7"):
        data.get_by_ids("hostun-0000005", "3", [19, 7], output_dir=tmp_path)
    assert path.read_bytes() == b"previous STL"
    assert set(tmp_path.iterdir()) == {path}


def test_bad_archive_preserves_previous_file(monkeypatch, tmp_path):
    mock_download(monkeypatch, DummyResponse(b"<html>unexpected response</html>"))
    path = tmp_path / "hostun-0000005_3.zip"
    path.write_bytes(b"previous archive")
    with pytest.raises(BadZipFile):
        data.get_all("hostun-0000005", 3, output_dir=tmp_path)
    assert path.read_bytes() == b"previous archive"
    assert set(tmp_path.iterdir()) == {path}


def test_clump_download_uses_single_particle_endpoint(monkeypatch, tmp_path):
    content = b"x,y,z,radius\n0,0,0,1\n"
    calls = mock_download(monkeypatch, DummyResponse(content))
    path = data.get_clump("couscous-0000003", 1, 7, output_dir=tmp_path)
    assert path.read_bytes() == content
    assert calls[0][0].endswith("/api/datasets/couscous-0000003/clumps/1/7")


@pytest.mark.parametrize(
    ("get_archive", "filename", "url_path"),
    [
        (lambda: data.get_clumps("couscous-0000003", 1), "couscous-0000003_clumps_1.zip", "/sands/couscous-0000003/multisphere_1.zip"),
        (lambda: data.get_level_sets("couscous-0000003"), "couscous-0000003_level_sets.zip", "/api/datasets/couscous-0000003/level-sets/vdb"),
    ],
)
def test_dataset_archives(monkeypatch, tmp_path, mesh_zip, get_archive, filename, url_path):
    monkeypatch.chdir(tmp_path)
    calls = mock_download(monkeypatch, DummyResponse(mesh_zip))
    path = get_archive()
    assert path.name == filename
    assert path.read_bytes() == mesh_zip
    assert calls[0][0].endswith(url_path)


@pytest.mark.parametrize(("format_name", "extension"), [("vdb", "vdb"), ("yade", "npy")])
def test_single_level_set_uses_particle_endpoint(monkeypatch, tmp_path, format_name, extension):
    calls = mock_download(monkeypatch, DummyResponse(b"level set"))
    path = data.get_level_set("caicos-0000001", format_name, "075", output_dir=tmp_path)
    assert path == tmp_path / f"caicos-0000001_level_set_75.{extension}"
    assert path.read_bytes() == b"level set"
    assert calls[0][0].endswith(f"/api/datasets/caicos-0000001/level-sets/{format_name}/75")


def test_yade_archive_uses_format_endpoint(monkeypatch, tmp_path, mesh_zip):
    calls = mock_download(monkeypatch, DummyResponse(mesh_zip))
    path = data.get_level_sets("caicos-0000001", "yade", output_dir=tmp_path)
    assert path == tmp_path / "caicos-0000001_level_sets_yade.zip"
    assert path.read_bytes() == mesh_zip
    assert calls[0][0].endswith("/api/datasets/caicos-0000001/level-sets/yade")
