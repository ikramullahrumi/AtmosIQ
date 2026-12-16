from hashlib import sha256
from pathlib import Path

import pytest

from atmosiq.pipeline_store import Dataset


class FakeDataset:
    def __init__(self):
        self.data = {}
        self.folders = set()

    def exists(self, path):
        return path in self.data or path in self.folders

    def upload(self, source, folder, overwrite, simultaneous_chunks):
        key = f"{folder}/{Path(source).name}"
        assert key not in self.data and not overwrite
        self.data[key] = Path(source).read_bytes()

    def mkdir(self, folder):
        self.folders.add(folder)

    def download(self, key, *, local_path, overwrite):
        path = Path(local_path)
        path.write_bytes(self.data[key])
        return path


def test_exact_durable_readback_and_idempotent_put(tmp_path):
    backend = FakeDataset()
    dataset = Dataset("Resources/fixture", lambda: backend)
    path = tmp_path / "local"
    identity = "20261214T05Z/capture.json"
    value = b'{"fixture": true}'
    expected = sha256(value).hexdigest()
    assert dataset.get(identity, path) is False
    path.write_bytes(value)
    dataset.put(identity, path, expected)
    dataset.put(identity, path, expected)
    assert len(backend.data) == 1
    fetched = tmp_path / "readback"
    assert dataset.get(identity, fetched) and fetched.read_bytes() == value
    backend.data[dataset.remote(identity)] = b"not the captured bytes"
    with pytest.raises(ValueError, match="readback"):
        dataset.put(identity, path, expected)
    with pytest.raises(ValueError, match="checkpoint key"):
        dataset.get("../credential", path)
