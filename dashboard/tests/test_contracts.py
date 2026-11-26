"""Real safety checks; no invented detector output."""
from pathlib import Path
import json, subprocess, sys
import pytest
from scripts.train import validate_model
from backend.provenance import has_scratch_origin


def test_scratch_continuation_requires_matching_ancestry():
    parent = {
        "status": "completed",
        "config": {"pretrained": False},
        "initial_state_sha256": "initial-state",
        "checkpoint_sha256": "parent-weights",
    }
    continuation = {
        "status": "completed",
        "config": {"pretrained": True},
        "initial_checkpoint_sha256": "parent-weights",
        "scratch_parent": parent,
    }
    assert has_scratch_origin(parent)
    assert has_scratch_origin(continuation)
    assert not has_scratch_origin({**continuation, "initial_checkpoint_sha256": "other-weights"})
    assert not has_scratch_origin({**continuation, "scratch_parent": {**parent, "config": {"pretrained": True}}})

@pytest.mark.parametrize('model',['yolov8n.pt','foreign.pt','yolov8s.yaml','../weights.pt'])
def test_pretrained_rejected(model):
    with pytest.raises(ValueError,match='checkpoint input rejected'): validate_model(model)
def test_cli_rejects_checkpoint_without_loading():
    p=subprocess.run([sys.executable,'scripts/train.py','--model','yolov8n.pt'],capture_output=True,text=True)
    assert p.returncode!=0 and 'pretrained checkpoint input rejected' in p.stderr
def test_prepared_splits_are_disjoint_and_originals_unchanged(tmp_path):
    from scripts.prepare import prepare, sha
    original_root=Path('../data/data')
    if not (original_root/'data.yaml').is_file():
        pytest.skip('The supplied Roboflow archive is not installed.')
    prepared_root=tmp_path/'prepared'
    records=tmp_path/'records'
    prepare(original_root,prepared_root,records)
    rows=json.loads((records/'manifest.json').read_text());pixel=set();source=set()
    audit=json.loads((records/'audit.json').read_text())
    archived=json.loads(Path('records/audit.json').read_text())
    assert audit['dataset_version']==archived['dataset_version']
    for row in rows:
        original=Path(audit['source'])/row['split']/'images'/row['file']
        assert sha(original)==row['image_sha256']
        if row['excluded']:continue
        assert row['pixel_sha256'] not in pixel
        assert row['source_id'] not in source
        pixel.add(row['pixel_sha256']);source.add(row['source_id'])
        prepared=Path(audit['prepared'])/row['split']/'images'/row['file']
        assert sha(prepared)==row['image_sha256']
def test_path_traversal():
    from backend.storage import storage
    with pytest.raises(ValueError): storage.directory('../../etc')
def test_scratch_model_accepted(): validate_model('yolov8n.yaml')
