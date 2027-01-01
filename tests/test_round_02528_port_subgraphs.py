"""0.25.28: port_workflow looks inside subgraphs. Loaders and latent nodes are swapped
in the definition; a setting is changed where the value that runs is held."""

from __future__ import annotations

import copy
import json

import pytest

from comfy_draftsman.graph.model import Workflow
from comfy_draftsman.graph.port import port_workflow
from comfy_draftsman.graph.subgraph import flatten

DEF, OUTER = "aaaaaaaa-1111-4ccc-8ddd-eeeeeeeeeeee", "bbbbbbbb-2222-4ddd-8eee-ffffffffffff"
CKPT = "sd_xl_base_1.0.safetensors"
FILES = {
    ("CheckpointLoaderSimple", "ckpt_name"): [CKPT, "flux1-dev-fp8.safetensors", "sam3.safetensors"],
    ("UNETLoader", "unet_name"): ["flux1-dev.safetensors", "z_image_turbo.safetensors"],
    ("DualCLIPLoader", "clip_name1"): ["clip_l.safetensors", "t5xxl_fp16.safetensors"],
    ("DualCLIPLoader", "clip_name2"): ["clip_l.safetensors", "t5xxl_fp16.safetensors"],
    ("VAELoader", "vae_name"): ["ae.safetensors"],
}


@pytest.fixture(scope="module")
def oi():
    with open("tests/fixtures/object_info_trimmed.json", encoding="utf-8") as fh:
        info = json.load(fh)
    for (kind, name), files in FILES.items():
        info[kind]["input"]["required"][name][0] = files
    # a helper model: takes MODEL, never samples
    info["SAM3_Detect"] = {
        "input": {"required": {"model": ["MODEL", {}], "image": ["IMAGE", {}]}},
        "output": ["MASK"], "output_name": ["masks"], "category": "image/detection", "output_node": False,
    }
    return info


def _widget(name, kind, link):
    return {"name": name, "type": kind, "widget": {"name": name}, "link": link}


def _socket(name, kind, link=None):
    return {"name": name, "type": kind, "link": link}


def _node(nid, kind, values=(), inputs=(), outputs=(), pos=(0, 0)):
    return {
        "id": nid, "type": kind, "pos": list(pos), "size": [300, 100], "flags": {}, "order": 0, "mode": 0,
        "properties": {"Node name for S&R": kind}, "widgets_values": list(values), "inputs": list(inputs),
        "outputs": [{"name": n, "type": t, "links": list(links)} for n, t, links in outputs],
    }


def definition(exposed=True):
    """SDXL text to image. ``exposed``: text, ckpt_name and steps are boundary inputs."""
    def feed(lid):
        return lid if exposed else None

    links = [
        (1, 1, 0, 5, 0, "MODEL"), (2, 1, 1, 2, 0, "CLIP"), (3, 1, 1, 3, 0, "CLIP"), (4, 1, 2, 6, 1, "VAE"),
        (5, 2, 0, 5, 1, "CONDITIONING"), (6, 3, 0, 5, 2, "CONDITIONING"), (7, 4, 0, 5, 3, "LATENT"),
        (8, 5, 0, 6, 0, "LATENT"), (9, 6, 0, -20, 0, "IMAGE"), (10, 1, 0, -20, 1, "MODEL"),
    ]
    inputs = []
    if exposed:
        links += [(11, -10, 1, 1, 0, "COMBO"), (12, -10, 0, 2, 1, "STRING"), (13, -10, 2, 5, 4, "INT")]
        inputs = [
            {"id": "11111111-0000-4000-8000-000000000001", "name": "text", "type": "STRING", "linkIds": [12]},
            {"id": "11111111-0000-4000-8000-000000000002", "name": "ckpt_name", "type": "COMBO", "linkIds": [11]},
            {"id": "11111111-0000-4000-8000-000000000003", "name": "steps", "type": "INT", "linkIds": [13]},
        ]
    names = ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")
    return {
        "id": DEF, "version": 1, "revision": 0, "config": {}, "groups": [], "extra": {}, "name": "Text to image",
        "state": {"lastGroupId": 0, "lastNodeId": 6, "lastLinkId": 13, "lastRerouteId": 0},
        "inputNode": {"id": -10, "bounding": [-300, 0, 120, 100]}, "outputNode": {"id": -20, "bounding": [1600, 0, 120, 100]},
        "inputs": inputs,
        "outputs": [
            {"id": "22222222-0000-4000-8000-000000000001", "name": "IMAGE", "type": "IMAGE", "linkIds": [9]},
            {"id": "22222222-0000-4000-8000-000000000002", "name": "MODEL", "type": "MODEL", "linkIds": [10]},
        ],
        "widgets": [],
        "nodes": [
            _node(1, "CheckpointLoaderSimple", [CKPT], [_widget("ckpt_name", "COMBO", feed(11))],
                  [("MODEL", "MODEL", [1, 10]), ("CLIP", "CLIP", [2, 3]), ("VAE", "VAE", [4])], (40, 60)),
            _node(2, "CLIPTextEncode", ["inner text"], [_socket("clip", "CLIP", 2), _widget("text", "STRING", feed(12))],
                  [("CONDITIONING", "CONDITIONING", [5])], (420, 0)),
            _node(3, "CLIPTextEncode", ["blurry"], [_socket("clip", "CLIP", 3)], [("CONDITIONING", "CONDITIONING", [6])], (420, 200)),
            _node(4, "EmptyLatentImage", [1024, 832, 1], [], [("LATENT", "LATENT", [7])], (420, 400)),
            _node(5, "KSampler", [5, "fixed", 20, 8.0, "euler", "normal", 1.0], [
                _socket("model", "MODEL", 1), _socket("positive", "CONDITIONING", 5), _socket("negative", "CONDITIONING", 6),
                _socket("latent_image", "LATENT", 7), _widget("steps", "INT", feed(13)),
            ], [("LATENT", "LATENT", [8])], (800, 0)),
            _node(6, "VAEDecode", [], [_socket("samples", "LATENT", 8), _socket("vae", "VAE", 4)], [("IMAGE", "IMAGE", [9])], (1200, 0)),
        ],
        "links": [dict(zip(names, ln, strict=True)) for ln in links],
    }


def workflow(*values, proxies=None, sg=None, instances=1):
    """``instances`` subgraph nodes, #1 up, each saving its image."""
    nodes, links = [], []
    for i in range(1, instances + 1):
        inst = _node(i, DEF, values, [], [("IMAGE", "IMAGE", [i]), ("MODEL", "MODEL", [])], (0, 400 * i))
        inst["properties"] = {"proxyWidgets": proxies} if proxies else {}
        nodes += [inst, _node(100 + i, "SaveImage", ["img"], [_socket("images", "IMAGE", i)], [], (500, 400 * i))]
        links.append([i, i, 0, 100 + i, 0, "IMAGE"])
    return {
        "version": 0.4, "last_node_id": 110, "last_link_id": 10, "config": {}, "extra": {}, "groups": [],
        "nodes": nodes, "links": links, "definitions": {"subgraphs": [sg or definition()]},
    }


def _wf(ui):
    return Workflow.from_ui(copy.deepcopy(ui))


def _runs(wf, oi):
    """{path in the workflow: [class, inputs]} of what runs, from the saved file."""
    saved = Workflow.from_ui(json.loads(json.dumps(wf.to_ui())))
    flat, provenance, diagnostics = flatten(saved, oi)
    assert not diagnostics
    path = {str(i): provenance[i]["path"] if i in provenance else str(i) for i in flat.nodes}
    return {
        path[k]: (n["class_type"], {q: [path[v[0]], v[1]] if isinstance(v, list) else v for q, v in n["inputs"].items()})
        for k, n in flat.to_api(oi).items()
    }


def _only(runs, kind):
    (found,) = [(path, inputs) for path, (k, inputs) in runs.items() if k == kind]
    return found


# --- where a setting is written ----------------------------------------------


def test_an_exposed_setting_is_changed_on_the_subgraph_node(oi):
    wf = _wf(workflow("a cat", CKPT, 50))
    report = port_workflow(wf, "flux", oi)
    _, sampler = _only(_runs(wf, oi), "KSampler")
    assert (sampler["steps"], sampler["cfg"], sampler["scheduler"]) == (26, 1.0, "simple")
    assert wf.nodes[1].widgets_values == ["a cat", "flux1-dev.safetensors", 26]
    assert "KSampler #1:5: steps 50 -> 26 [on subgraph node #1, input 'steps']" in report["changes"]
    assert "KSampler #1:5: cfg 8.0 -> 1.0" in report["changes"]  # not exposed: in the definition


def test_an_older_file_keeps_its_exposed_settings(oi):
    ui = workflow("a cat", CKPT, 50, proxies=[["2", "text"], ["1", "ckpt_name"], ["5", "steps"]], sg=definition(exposed=False))
    wf = _wf(ui)
    port_workflow(wf, "flux", oi)
    runs = _runs(wf, oi)
    loader, inputs = _only(runs, "UNETLoader")
    assert inputs["unet_name"] == "flux1-dev.safetensors"
    assert wf.nodes[1].properties["proxyWidgets"][1] == [loader.split(":")[1], "unet_name"]
    assert _only(runs, "KSampler")[1]["steps"] == 26
    assert runs["1:2"][1]["text"] == "a cat"


def test_every_instance_gets_the_settings_and_the_definition_is_changed_once(oi):
    wf = _wf(workflow("a cat", CKPT, 50, instances=2))
    wf.nodes[2].widgets_values[2] = None  # holds none: the definition's value runs there
    report = port_workflow(wf, "flux", oi)
    runs = _runs(wf, oi)
    assert [runs[p][1]["steps"] for p in ("1:5", "2:5")] == [26, 26]
    assert [n.widgets_values[1] for n in (wf.nodes[1], wf.nodes[2])] == ["flux1-dev.safetensors"] * 2
    assert sum("cfg 8.0 -> 1.0" in c for c in report["changes"]) == 1
    assert len(report["changes"]) == len(set(report["changes"]))


def test_a_nested_subgraph_is_ported(oi):
    """Steps are held by the inner subgraph node, which sits in the outer definition."""
    ui = workflow("a cat", CKPT, 50)
    inner_node, save = ui["nodes"]
    inner_node["outputs"][0]["links"] = [40]
    outer = {
        "id": OUTER, "name": "Outer", "inputs": [], "outputs": [{"name": "IMAGE", "type": "IMAGE", "linkIds": [40]}],
        "nodes": [inner_node],
        "links": [{"id": 40, "origin_id": 1, "origin_slot": 0, "target_id": -20, "target_slot": 0, "type": "IMAGE"}],
    }
    ui["nodes"] = [_node(7, OUTER, [], [], [("IMAGE", "IMAGE", [1])]), save]
    ui["links"] = [[1, 7, 0, 101, 0, "IMAGE"]]
    ui["definitions"]["subgraphs"].append(outer)
    wf = _wf(ui)
    report = port_workflow(wf, "flux", oi)
    runs = _runs(wf, oi)
    assert (runs["7:1:5"][1]["steps"], runs["7:1:5"][1]["cfg"]) == (26, 1.0)
    assert _only(runs, "UNETLoader")[1]["unet_name"] == "flux1-dev.safetensors"
    assert any("[on subgraph node #7:1, input 'steps']" in c for c in report["changes"])


def test_a_bypassed_subgraph_is_ported_like_a_bypassed_node(oi):
    ui = workflow("a cat", CKPT, 50)
    ui["nodes"][0]["mode"] = 4
    wf = _wf(ui)
    port_workflow(wf, "flux", oi)
    assert wf.nodes[1].mode == 4 and wf.nodes[1].widgets_values[2] == 26


def test_a_wired_setting_is_flagged_not_reported_as_changed(oi):
    """A link wins over the widget, so setting the widget would change nothing."""
    ui = workflow("a cat", CKPT, 50)
    ui["nodes"][0]["inputs"] = [_widget("steps", "INT", 8)]
    ui["nodes"].append(_node(9, "PrimitiveNode", [50, "fixed"], [], [("INT", "INT", [8])]))
    ui["links"].append([8, 9, 0, 1, 0, "INT"])
    wf = _wf(ui)
    report = port_workflow(wf, "flux", oi)
    assert "KSampler #1:5: steps comes from PrimitiveNode #9 - set 26 there" in report["flags"]
    assert not any("steps" in c for c in report["changes"])


def test_a_setting_wired_inside_a_shared_definition_is_flagged_once(oi):
    sg = definition()
    sg["nodes"][4]["inputs"].append(_widget("cfg", "FLOAT", 20))
    sg["nodes"].append(_node(9, "PrimitiveNode", [8.0, "fixed"], [], [("FLOAT", "FLOAT", [20])]))
    sg["links"].append({"id": 20, "origin_id": 9, "origin_slot": 0, "target_id": 5, "target_slot": 5, "type": "FLOAT"})
    report = port_workflow(_wf(workflow("a cat", CKPT, 50, sg=sg, instances=2)), "flux", oi)
    assert [f for f in report["flags"] if "cfg" in f] == ["KSampler #1:5: cfg comes from PrimitiveNode #1:9 - set 1.0 there"]


# --- loaders -----------------------------------------------------------------


def test_the_loaders_are_swapped_inside_the_definition(oi):
    wf = _wf(workflow("a cat", CKPT, 50))
    port_workflow(wf, "flux", oi)
    runs = _runs(wf, oi)
    assert not any(kind == "CheckpointLoaderSimple" for kind, _ in runs.values())
    (unet, model), (clip, clips), (vae, _) = (_only(runs, k) for k in ("UNETLoader", "DualCLIPLoader", "VAELoader"))
    assert model["unet_name"] == "flux1-dev.safetensors"
    assert (clips["clip_name1"], clips["clip_name2"], clips["type"]) == ("clip_l.safetensors", "t5xxl_fp16.safetensors", "flux")
    assert runs["1:5"][1]["model"] == [unet, 0]
    assert [runs[p][1]["clip"] for p in ("1:2", "1:3")] == [[clip, 0]] * 2
    assert runs["1:6"][1]["vae"] == [vae, 0]
    assert runs["1:4"] == ("EmptySD3LatentImage", {"width": 1024, "height": 832, "batch_size": 1})
    assert runs["1:2"][1]["text"] == "a cat"  # the other exposed settings keep their places


def test_the_exposed_checkpoint_becomes_the_exposed_model(oi):
    wf = _wf(workflow("a cat", CKPT, 50))
    port_workflow(wf, "flux", oi)
    sg = wf.subgraph_defs()[DEF]
    (loader,) = [n for n in sg["nodes"] if n["type"] == "UNETLoader"]
    (link,) = [ln for ln in sg["links"] if ln["origin_id"] == -10 and ln["origin_slot"] == 1]
    assert (link["id"], link["target_id"]) == (11, loader["id"])
    assert sg["inputs"][1]["label"] == "unet_name"
    # the subgraph's own MODEL output comes from the new loader
    assert [ln["origin_id"] for ln in sg["links"] if ln["id"] == 10] == [loader["id"]]


def test_an_exposed_file_another_loader_also_uses_stays_with_that_one(oi):
    sg = definition()
    sg["nodes"].append(_node(8, "VAELoader", ["ae.safetensors"], [_widget("vae_name", "COMBO", 14)], [("VAE", "VAE", [])]))
    sg["links"].append({"id": 14, "origin_id": -10, "origin_slot": 1, "target_id": 8, "target_slot": 0, "type": "COMBO"})
    sg["inputs"][1]["linkIds"].append(14)
    wf = _wf(workflow("a cat", CKPT, 50, sg=sg))
    port_workflow(wf, "flux", oi)
    assert wf.nodes[1].widgets_values == ["a cat", CKPT, 26]
    assert wf.subgraph_defs()[DEF]["inputs"][1]["linkIds"] == [14]
    assert _only(_runs(wf, oi), "UNETLoader")[1]["unet_name"] == "flux1-dev.safetensors"


def test_a_checkpoint_file_is_picked_where_the_subgraph_node_holds_it(oi):
    wf = _wf(workflow("a cat", "flux1-dev-fp8.safetensors", 50))
    port_workflow(wf, "sdxl", oi)
    assert wf.nodes[1].widgets_values[1] == CKPT
    assert _only(_runs(wf, oi), "CheckpointLoaderSimple")[1]["ckpt_name"] == CKPT


@pytest.mark.parametrize("family", ["flux", "sdxl"])
def test_a_helper_model_keeps_its_checkpoint(oi, family):
    """A SAM3 or pose checkpoint is not the image model."""
    wf = Workflow.new()
    loader = wf.add_node("CheckpointLoaderSimple", object_info=oi)
    wf.set_widget(loader.id, "ckpt_name", "sam3.safetensors", oi)
    detect = wf.add_node("SAM3_Detect", object_info=oi)
    wf.connect(loader.id, "MODEL", detect.id, "model")
    report = port_workflow(wf, family, oi)
    assert wf.get_widget(loader.id, "ckpt_name", oi) == "sam3.safetensors" and not report["changes"]
    assert any("left CheckpointLoaderSimple #1 alone" in f and "SAM3_Detect" in f for f in report["flags"])


def test_a_separate_loader_that_keeps_its_file_is_named(oi):
    """Steps and CFG for one family on another family's model is not a finished port."""
    wf = Workflow.new()
    loader, sampler = (wf.add_node(k, object_info=oi) for k in ("UNETLoader", "KSampler"))
    wf.set_widget(loader.id, "unet_name", "z_image_turbo.safetensors", oi)
    wf.connect(loader.id, "MODEL", sampler.id, "model")
    assert any("z_image_turbo.safetensors" in f for f in port_workflow(wf, "flux", oi)["flags"])
    wf.set_widget(loader.id, "unet_name", "flux1-dev.safetensors", oi)
    assert not any("still loads" in f for f in port_workflow(wf, "flux", oi)["flags"])


def test_a_definition_that_cannot_be_opened_is_reported(oi):
    ui = workflow("a cat", CKPT, 50)
    ui["definitions"]["subgraphs"][0]["nodes"] = []
    ui["nodes"].append(_node(9, "KSampler", [5, "fixed", 20, 8.0, "euler", "normal", 1.0]))
    wf = _wf(ui)
    report = port_workflow(wf, "flux", oi)
    assert any("subgraphs not ported" in f for f in report["flags"])
    assert wf.get_widget(9, "cfg", oi) == 1.0  # the rest still is
