"""0.25.23: index writes are checked where the position maps to a named widget,
inspect_workflow names every widget (subgraph inner nodes too), and a template's
bare model file names resolve to the one installed file in a subfolder."""

from __future__ import annotations

import copy
import json

import pytest

from comfy_draftsman import server
from comfy_draftsman.graph.model import Workflow
from comfy_draftsman.graph.validate import listed_spelling
from comfy_draftsman.session import Session

FIXTURE_OI = "tests/fixtures/object_info_trimmed.json"
SUBGRAPH_TEMPLATE = "tests/fixtures/subgraph_real_template.json"
UNET = "zimage\\z_image_turbo_bf16.safetensors"


@pytest.fixture(scope="module")
def oi():
    with open(FIXTURE_OI, encoding="utf-8") as fh:
        info = json.load(fh)
    info = copy.deepcopy(info)
    info["UNETLoader"]["input"]["required"]["unet_name"][0] = [UNET, "other.safetensors"]
    return info


@pytest.fixture
def sub_wf():
    with open(SUBGRAPH_TEMPLATE, encoding="utf-8") as fh:
        wf = Workflow.from_ui(json.load(fh))
    inst = next(n for n in wf.nodes.values() if n.type in wf.subgraph_defs())
    return wf, inst


def test_listed_spelling_finds_the_one_file_in_a_subfolder(oi):
    assert listed_spelling("UNETLoader", "unet_name", "z_image_turbo_bf16.safetensors", oi) == UNET
    assert listed_spelling("UNETLoader", "unet_name", "nope.safetensors", oi) == "nope.safetensors"
    twice = copy.deepcopy(oi)
    twice["UNETLoader"]["input"]["required"]["unet_name"][0] = [UNET, "b/z_image_turbo_bf16.safetensors"]
    assert listed_spelling("UNETLoader", "unet_name", "z_image_turbo_bf16.safetensors", twice) == (
        "z_image_turbo_bf16.safetensors"
    )


def test_index_write_is_checked_like_a_named_write(oi):
    wf = Workflow.new()
    ks = wf.add_node("KSampler", object_info=oi)
    names = server._widget_names("KSampler", ks.widgets_values, ks.properties, set(), oi)
    assert names
    pos = names.index("sampler_name")
    with pytest.raises(ValueError, match="not an available option"):
        server._apply_ops(wf, [{"op": "set_widget", "node_id": ks.id, "index": pos, "value": "bogus"}], oi, [], set())
    applied: list[str] = []
    server._apply_ops(wf, [{"op": "set_widget", "node_id": ks.id, "index": pos, "value": "euler"}], oi, applied, set())
    assert "(sampler_name)" in applied[0] and "unchecked" not in applied[0]
    server._apply_ops(
        wf, [{"op": "set_widget", "node_id": ks.id, "index": pos, "value": "bogus", "force": True}], oi, [], set()
    )
    assert ks.widgets_values[pos] == "bogus"


def test_index_write_past_the_schema_stays_raw(oi):
    wf = Workflow.new()
    vae = wf.add_node("VAELoader", object_info=oi)
    vae.widgets_values.append("pack state")  # a value no schema slot names
    applied: list[str] = []
    server._apply_ops(wf, [{"op": "set_widget", "node_id": vae.id, "index": 1, "value": "x"}], oi, applied, set())
    assert "raw, unchecked" in applied[0]


def test_proxy_index_write_checks_the_inner_widget(sub_wf, oi):
    wf, inst = sub_wf
    pos = [p[1] for p in inst.properties["proxyWidgets"]].index("unet_name")
    inst.widgets_values = [None] * len(inst.properties["proxyWidgets"])
    with pytest.raises(ValueError, match="UNETLoader"):
        server._apply_ops(wf, [{"op": "set_widget", "node_id": inst.id, "index": pos, "value": "bad.safetensors"}], oi, [], set())
    applied: list[str] = []
    server._apply_ops(
        wf, [{"op": "set_widget", "node_id": inst.id, "index": pos, "value": "z_image_turbo_bf16.safetensors"}],
        oi, applied, set(),
    )
    assert inst.widgets_values[pos] == UNET and "(unet_name)" in applied[0]


def test_template_model_names_resolve_into_subfolders(sub_wf, oi):
    wf, _ = sub_wf
    moved = server._resolve_subfolder_files(wf, oi)
    assert moved == [f"{next(iter(wf.subgraph_defs().values()))['name']} #89.unet_name: "
                     f"z_image_turbo_bf16.safetensors -> {UNET}"]
    inner = next(n for sg in wf.subgraph_defs().values() for n in sg["nodes"] if n["id"] == 89)
    assert inner["widgets_values"][0] == UNET


async def test_inspect_names_widgets_inside_subgraphs(sub_wf, oi, config, monkeypatch):
    wf, _ = sub_wf
    monkeypatch.setattr(server._State, "config", config)
    monkeypatch.setattr(server._State, "session", Session(config.session_dir))

    async def cached(refresh=False):
        return oi

    monkeypatch.setattr(server, "_object_info", cached)
    wf_id = server._session().create(wf, title="sg")
    result = await server.inspect_workflow(wf_id)
    inner = {n["id"]: n for n in result["subgraphs"][0]["nodes"]}
    assert inner[90]["widget_names"] == ["text"]
    assert inner[89]["widget_names"] == ["unet_name", "weight_dtype"]
    save = next(n for n in result["nodes"] if n["class_type"] == "SaveImage")
    assert save["widget_names"] == ["filename_prefix"]
