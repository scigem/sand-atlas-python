from io import BytesIO
from zipfile import BadZipFile, ZipFile

import pytest

from sand_atlas import data


class DummyResponse:
    def __init__(self, content=b""):
        self.content = content

    def raise_for_status(self):
        return None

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
        return response

    monkeypatch.setattr(data.requests, "get", fake_get)
    return calls


def test_list_returns_full_unique_slugs(monkeypatch):
    response = DummyResponse(
        b'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        b"<url><loc>https://sand-atlas.scigem.com/</loc></url>"
        b"<url><loc>https://sand-atlas.scigem.com/sands/ottawa-0000008/</loc></url>"
        b"<url><loc>https://sand-atlas.scigem.com/sands/ottawa-0000009/</loc></url>"
        b"<url><loc>https://sand-atlas.scigem.com/sands/ottawa-0000008/</loc></url>"
        b"</urlset>"
    )
    calls = mock_download(monkeypatch, response)
    assert data.list() == ["ottawa-0000008", "ottawa-0000009"]
    assert calls[0][0].endswith("/sitemap.xml")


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


def test_get_by_ids_downloads_once_in_requested_order(monkeypatch, tmp_path, mesh_zip):
    calls = mock_download(monkeypatch, DummyResponse(mesh_zip))
    paths = data.get_by_ids("hostun-0000005", "3", [20, 19], output_dir=tmp_path)
    assert [path.name for path in paths] == ["hostun-0000005_3_20.stl", "hostun-0000005_3_19.stl"]
    assert [path.read_bytes() for path in paths] == [b"second STL", b"first STL"]
    assert len(calls) == 1
    assert set(tmp_path.iterdir()) == set(paths)


def test_get_by_id_keeps_the_original_filename(monkeypatch, tmp_path, mesh_zip):
    mock_download(monkeypatch, DummyResponse(mesh_zip))
    path = data.get_by_id("hostun-0000005", "3", "00019", output_dir=tmp_path)
    assert path == tmp_path / "hostun-0000005_3_19.stl"
    assert path.read_bytes() == b"first STL"


def test_missing_id_does_not_save_other_members(monkeypatch, tmp_path, mesh_zip):
    mock_download(monkeypatch, DummyResponse(mesh_zip))
    with pytest.raises(FileNotFoundError, match=r"IDs \[7\]"):
        data.get_by_ids("hostun-0000005", "3", [19, 7], output_dir=tmp_path)
    assert not any(tmp_path.iterdir())


def test_bad_archive_preserves_previous_file(monkeypatch, tmp_path):
    mock_download(monkeypatch, DummyResponse(b"<html>unexpected response</html>"))
    path = tmp_path / "hostun-0000005_3.zip"
    path.write_bytes(b"previous archive")
    with pytest.raises(BadZipFile):
        data.get_all("hostun-0000005", 3, output_dir=tmp_path)
    assert path.read_bytes() == b"previous archive"
    assert set(tmp_path.iterdir()) == {path}


def test_clump_download_uses_published_csv_path(monkeypatch, tmp_path):
    content = b"x,y,z,radius\n0,0,0,1\n"
    calls = mock_download(monkeypatch, DummyResponse(content))
    path = data.get_clump("couscous-0000003", 1, 7, output_dir=tmp_path)
    assert path.read_bytes() == content
    assert calls[0][0].endswith("/couscous-0000003/multisphere/quality_1/particle_000007.csv")


@pytest.mark.parametrize(
    ("get_archive", "filename", "url_basename"),
    [
        (lambda: data.get_clumps("couscous-0000003", 1), "couscous-0000003_clumps_1.zip", "multisphere_1.zip"),
        (lambda: data.get_level_sets("couscous-0000003"), "couscous-0000003_level_sets.zip", "level_sets.zip"),
    ],
)
def test_dataset_archives(monkeypatch, tmp_path, mesh_zip, get_archive, filename, url_basename):
    monkeypatch.chdir(tmp_path)
    calls = mock_download(monkeypatch, DummyResponse(mesh_zip))
    path = get_archive()
    assert path.name == filename
    assert path.read_bytes() == mesh_zip
    assert calls[0][0].endswith("/couscous-0000003/" + url_basename)
