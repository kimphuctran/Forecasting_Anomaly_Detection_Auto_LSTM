"""Offline tests for local FD001 resolution and the opt-in downloader."""

from hashlib import sha256
from io import BytesIO

import pytest

from bench import fd001


@pytest.mark.parametrize(
    "kind,legacy", [("train", "TRAIN_01.txt"), ("test", "test_01.TXT"), ("RUL", "Truth_01.txt")]
)
def test_one_file_at_a_time(tmp_path, kind, legacy):
    with pytest.raises(FileNotFoundError):
        fd001.resolve(tmp_path, kind)
    (tmp_path / legacy).touch()
    assert fd001.resolve(tmp_path, kind).name == legacy
    preferred = tmp_path / f"{kind}_fd001.TXT"
    preferred.touch()
    assert fd001.resolve(tmp_path, kind) == preferred


def test_verified_download_and_reuse(tmp_path, monkeypatch):
    data = tmp_path / "fd001"
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return BytesIO(url.split("/")[-1].encode())

    monkeypatch.setattr(fd001, "urlopen", fetch)
    for kind in fd001.HASHES:
        digest = sha256(f"{kind}_FD001.txt".encode()).hexdigest()
        monkeypatch.setitem(fd001.HASHES, kind, digest)
    fd001.download(data)
    fd001.download(data)
    assert calls == [f"{fd001.MIRROR}/{kind}_FD001.txt" for kind in fd001.HASHES]
    for kind, expected in fd001.HASHES.items():
        assert fd001.sha256(fd001.resolve(data, kind)) == expected


def test_existing_data_preserved_before_network_access(tmp_path, monkeypatch):
    path = tmp_path / "truth_01.txt"
    path.write_bytes(b"local")
    monkeypatch.setattr(fd001, "urlopen", lambda *a, **kw: pytest.fail("Unexpected download"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fd001.download(tmp_path)
    assert path.read_bytes() == b"local"


def test_corrupt_download_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(fd001, "urlopen", lambda *a, **kw: BytesIO(b"incomplete"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fd001.download(tmp_path)
    assert not list(tmp_path.iterdir())
