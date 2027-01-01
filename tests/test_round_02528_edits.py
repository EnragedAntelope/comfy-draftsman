"""0.25.28: malformed edits answer with the operation and what it needs; an empty model
list means a missing file, as ComfyUI sees it."""

from __future__ import annotations

import itertools
import json
import os
import re
import time

import pytest

from comfy_draftsman import server
from comfy_draftsman.comfy.catalog import node_summary, search_nodes
from comfy_draftsman.config import Config
from comfy_draftsman.graph.model import Workflow
from comfy_draftsman.graph.validate import check_widget_value, validate
from comfy_draftsman.outputs import SWEEP_SHEET_MAX_AGE_S, prune_sweep_sheets
from comfy_draftsman.session import Session

with open("tests/fixtures/object_info_trimmed.json", encoding="utf-8") as _fh:
    OI = json.load(_fh)

_BAD = [None, -1, 99999, "", "x", [], {}, [None], 1.5, True, {"a": 1}]


@pytest.fixture
def wid(monkeypatch, tmp_path):
    class _Client:
        async def get_object_info(self, refresh=False):
            return OI

        async def get_node_schemas(self, names):
            return OI

        async def list_model_paths(self):
            return []

    monkeypatch.setattr(server._State, "client", _Client())
    monkeypatch.setattr(server._State, "config", Config(session_dir=tmp_path))
    monkeypatch.setattr(server._State, "session", Session(tmp_path))
    wf = Workflow.new()
    wf.add_node("CLIPTextEncode", object_info=OI)
    wf.add_node("KSampler", object_info=OI)
    return server._session().create(wf, title="t")


_GOOD = {
    "node_id": 1, "from_node": 1, "to_node": 2, "from_output": 0, "to_input": "positive", "input": "text", "value": "hi",
    "class_type": "KSampler", "title": "t", "node_ids": [1], "group_id": 1, "pos": [0, 0], "mode": 0, "color": "#222",
    "width": 512, "height": 512, "old": "h", "new": "j", "definition_id": "nope", "from_workflow": "nope", "index": 0,
    "widgets": {"steps": 20}, "ref": "r", "size": [10, 10], "bgcolor": "#111", "bounding": [0, 0, 1, 1], "force": False,
    "file_path": "nope",
}


@pytest.mark.parametrize("kind", sorted(server._OP_SPECS))
async def test_no_malformed_op_raises(wid, kind):
    """Any value in any key: an answer, never a Python error."""
    required, optional = server._OP_SPECS[kind]
    for key, bad in itertools.product(sorted(required | optional), _BAD):
        result = await server.edit_workflow(wid, [{"op": kind, **{k: _GOOD[k] for k in required}, key: bad}])
        assert "applied" in result
    json.dumps(server._wf(wid).to_ui())


@pytest.mark.parametrize("op, says", [
    ({"op": "remove_node", "node_id": None}, r"operation 0 \(remove_node\): 'node_id' must be a node id or a ref, got None"),
    ({"op": "add_group", "title": "t", "node_ids": 3}, r"'node_ids' must be a list of node ids, got 3"),
    ({"op": "set_title", "node_id": 1, "title": 5}, r"'title' must be a string, got 5"),
    ({"op": "add_node", "class_type": "KSampler", "widgets": ["steps"]}, r"'widgets' must be an object"),
    ({"op": "set_mode", "node_id": 1, "mode": 9}, r"'mode' must be 0 \(normal\), 2 \(mute\) or 4 \(bypass\), got 9"),
    ("remove_node", r"operation 0: must be an object with an 'op' key"),
])
async def test_the_error_names_the_operation_and_the_key(wid, op, says):
    result = await server.edit_workflow(wid, [op])
    assert result["applied"] == []
    assert re.search(says, result["error"]), result["error"]


async def test_operations_that_are_not_a_list_are_refused(wid):
    assert "must be a list" in (await server.edit_workflow(wid, {"op": "remove_node"}))["error"]


async def test_a_null_optional_key_counts_as_not_given(wid):
    result = await server.edit_workflow(wid, [
        {"op": "add_node", "class_type": "KSampler", "title": None, "widgets": None, "ref": None},
        {"op": "set_widget", "node_id": 1, "input": "text", "index": None, "value": "x"},
    ])
    assert len(result["applied"]) == 2


async def test_null_resets_a_title_or_a_color(wid):
    await server.edit_workflow(wid, [{"op": "set_title", "node_id": 1, "title": "Mine"},
                                     {"op": "set_color", "node_id": 1, "color": "#222"}])
    result = await server.edit_workflow(wid, [{"op": "set_title", "node_id": 1, "title": None},
                                              {"op": "set_color", "node_id": 1, "color": None}])
    node = server._wf(wid).nodes[1]
    assert len(result["applied"]) == 2 and (node.title, node.color) == (None, None)


async def test_an_edit_inside_a_definition_does_not_list_an_unrelated_node(wid):
    """`changed` named the top-level node that happened to share the inner node's id."""
    wf = server._wf(wid)
    inner = Workflow.new()
    inner.add_node("KSampler", object_info=OI)
    raw = inner.to_ui()
    data = wf.to_ui()
    data["definitions"] = {"subgraphs": [{
        "id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee", "name": "s", "inputs": [], "outputs": [],
        "nodes": raw["nodes"], "links": []}]}
    sid = server._session().create(Workflow.from_ui(data), title="s")
    result = await server.edit_workflow(sid, [{
        "op": "set_widget_in_definition", "definition_id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee", "node_id": 1,
        "input": "steps", "value": 7}])
    assert result["applied"] and result["changed"] == []


# --- an empty list is a missing file -----------------------------------------


def _loader(module, options, name="model_name", **cfg):
    return {"input": {"required": {name: [options, cfg]}}, "input_order": {"required": [name]}, "output": ["MODEL"],
            "output_name": ["MODEL"], "python_module": module}


def _check(class_type, schema, value):
    wf = Workflow.from_ui({"nodes": [{"id": 1, "type": class_type, "widgets_values": [value]}], "links": []})
    found = [f for f in validate(wf, {class_type: schema}) if f.get("input")]
    return found[0] if found else None


def test_a_model_is_missing_when_its_folder_is_empty():
    """Nothing installed of that kind read as nothing to check: the run went out and
    ComfyUI refused it."""
    core = _loader("nodes", [])
    found = _check("UNETLoader", core, "wan.safetensors")
    assert (found["level"], found["code"]) == ("error", "invalid-combo-value") and "no file" in found["message"]
    assert "no file" in check_widget_value("UNETLoader", "model_name", "wan.safetensors", {"UNETLoader": core})
    lora = _check("LoraLoader", _loader("nodes", [], "lora_name"), "style.safetensors")
    assert lora["level"] == "error" and "bypass this loader" in lora["message"]


def test_an_empty_list_only_the_editor_fills_is_left_alone():
    assert _check("CustomCombo", _loader("comfy_extras.nodes_logic", []), "my option") is None
    assert _check("LoadImageOutput", _loader("nodes", [], remote={"route": "/x"}), "a.png") is None
    assert _check("LoadImage", _loader("nodes", [], image_upload=True), "sub/a.png") is None  # upload_image(subfolder=)


def test_a_pack_with_an_empty_list_gets_a_warning_not_a_block():
    pack = _loader("custom_nodes.gguf", [])
    assert _check("UnetLoaderGGUF", pack, "wan.gguf")["level"] == "warning"
    assert _check("UnetLoaderGGUF", pack, "some style")["level"] == "info"
    assert check_widget_value("UnetLoaderGGUF", "model_name", "wan.gguf", {"UnetLoaderGGUF": pack}) is None


# --- search, old versions, sheets --------------------------------------------


def _class(name, **extra):
    return {"display_name": name, "description": "", "category": "x", "python_module": "nodes", "input": {}, **extra}


def test_search_reads_the_nodes_own_aliases():
    """"ckpt" finds the checkpoint loader in the editor and found nothing here."""
    nodes = {
        "CheckpointLoaderSimple": _class("Load Checkpoint", search_aliases=["ckpt", "load model"]),
        "Other": _class("Other"),
    }
    hit = search_nodes(nodes, "ckpt")[0]
    assert (hit["class_type"], hit["matched_alias"]) == ("CheckpointLoaderSimple", "ckpt")
    assert [h["class_type"] for h in search_nodes(nodes, "sdxl ckpt")] == ["CheckpointLoaderSimple"]
    assert "matched_alias" not in search_nodes(nodes, "other")[0]


def test_deprecated_nodes_come_last_and_say_so():
    nodes = {
        "ImageCropOld": _class("Crop", deprecated=True),
        "ZCropNew": _class("Crop", python_module="custom_nodes.x"),
    }
    hits = search_nodes(nodes, "crop")
    assert [(h["class_type"], h.get("deprecated")) for h in hits] == [("ZCropNew", None), ("ImageCropOld", True)]
    assert search_nodes(nodes, "imagecropold")[0]["class_type"] == "ImageCropOld"
    assert "deprecated" in node_summary(nodes, "ImageCropOld") and "deprecated" not in node_summary(nodes, "ZCropNew")


@pytest.mark.parametrize("version, noted", [
    ("0.3.49", True), ("v0.2.7", True), ("0.3.50", False), ("0.50.0", False), (None, False), ("nightly", False),
])
def test_only_a_comfyui_older_than_tested_is_noted(version, noted):
    assert bool(server._version_note(version)) is noted


def test_old_video_frame_sheets_are_pruned_too(tmp_path):
    old = time.time() - SWEEP_SHEET_MAX_AGE_S - 60
    for name in ("frames-1.png", "contact-1.png", "mine.png"):
        (tmp_path / name).write_bytes(b"x")
        os.utime(tmp_path / name, (old, old))
    (tmp_path / "frames-2.png").write_bytes(b"x")
    prune_sweep_sheets(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["frames-2.png", "mine.png"]


async def test_an_edit_inside_a_nested_subgraph_is_answered(wid):
    """Not supported yet: the reply says so and that nothing changed, as for any other edit."""
    wf = server._wf(wid)
    wf.definitions = {"subgraphs": [
        {"id": "outer", "name": "Outer", "inputs": [], "outputs": [], "links": [], "nodes": [{"id": 7, "type": "inner"}]},
        {"id": "inner", "name": "Inner", "inputs": [], "outputs": [], "links": [], "nodes": []},
    ]}
    op = {"op": "remove_node_from_definition", "definition_id": "outer", "node_id": 7}
    result = await server.edit_workflow(wid, [op])
    assert result["applied"] == [] and "nested" in result["error"] and "nothing was changed" in result["note"]
