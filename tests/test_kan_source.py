import hashlib
import json

import pytest

from soh import soh_models


def test_pinned_kan_accepts_plain_checkout_and_validates_legacy_manifest(tmp_path, monkeypatch):
    source = b'class KAN:\n    pass\n'
    expected = hashlib.sha256(source).hexdigest()
    monkeypatch.setattr(soh_models, 'LIU_KAN_LAYER_SHA256', expected)
    layer = tmp_path / 'Model' / 'efficient_kan.py'
    layer.parent.mkdir()
    layer.write_bytes(source.replace(b'\n', b'\r\n'))
    assert soh_models.pinned_kan(tmp_path).__name__ == 'KAN'

    manifest = {'commit': soh_models.LIU_COMMIT,
                'files': [{'path': 'Model/efficient_kan.py', 'sha256': hashlib.sha256(layer.read_bytes()).hexdigest()}]}
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    assert soh_models.pinned_kan(tmp_path).__name__ == 'KAN'
    manifest['files'][0]['sha256'] = expected
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='manifest'):
        soh_models.pinned_kan(tmp_path)
    manifest_path.unlink()
    layer.write_bytes(source + b'# different implementation\n')
    with pytest.raises(ValueError, match='pinned source'):
        soh_models.pinned_kan(tmp_path)
