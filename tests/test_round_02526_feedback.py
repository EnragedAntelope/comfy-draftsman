"""0.25.26: name-alikes stay inside the model family, imports resolve bare model
names, titles count toward a node's width, knob tables list a few options, notes
use plain characters, and a file import is named after its file."""

from __future__ import annotations

import json

import pytest

from comfy_draftsman import knowledge, server
from comfy_draftsman.comfy.client import ComfyConnectionError
from comfy_draftsman.graph import knobs
from comfy_draftsman.graph.annotate import _short_name, annotate
from comfy_draftsman.graph.layout import fit_size, title_width, visible_box
from comfy_draftsman.graph.model import Workflow
from comfy_draftsman.graph.validate import _name_alikes
from comfy_draftsman.session import Session

FIXTURE_OI = "tests/fixtures/object_info_trimmed.json"
UNET = "zimage\\z_image_turbo_bf16.safetensors"
LONG = "krea2_raw_int8_convrot_scaled_experimental_build.safetensors"


@pytest.fixture
def oi():
    with open(FIXTURE_OI, encoding="utf-8") as fh:
        info = json.load(fh)
    info["UNETLoader"]["input"]["required"]["unet_name"][0] = [UNET, LONG]
    return info


@pytest.fixture
def live(oi, config, monkeypatch):
    monkeypatch.setattr(server._State, "config", config)
    monkeypatch.setattr(server._State, "session", Session(config.session_dir))

    async def cached(refresh=False):
        return oi

    monkeypatch.setattr(server, "_object_info", cached)
    return oi


def _unet_graph(oi, name="z_image_turbo_bf16.safetensors"):
    wf = Workflow.new()
    node = wf.add_node("UNETLoader", object_info=oi)
    node.widgets_values[0] = name
    return wf, node


def test_name_alike_never_crosses_model_families():
    wanted = "minimax_h3_image_pruned_int8_convrot.safetensors"
    video = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    assert _name_alikes(wanted, [video], 1) == []
    # a worse-scoring file of the right family is still found behind the wrong one
    image = "h3/minimax_h3_image_fp16.safetensors"
    assert _name_alikes(wanted, [video, image], 1) == [image]
    assert _name_alikes("eulr", ["euler", "heun"], 1) == ["euler"]  # not a file list


async def test_import_resolves_bare_model_names(live):
    wf, _ = _unet_graph(live)
    result = await server.import_workflow(workflow_json=wf.to_ui())
    assert result["model_paths_resolved"] == [f"#1.unet_name: z_image_turbo_bf16.safetensors -> {UNET}"]
    assert server._wf(result["workflow_id"]).nodes[1].widgets_values[0] == UNET


async def test_ui_import_still_works_offline(live, monkeypatch):
    wf, _ = _unet_graph(live)

    async def down(refresh=False):
        raise ComfyConnectionError("down")

    monkeypatch.setattr(server, "_object_info", down)
    result = await server.import_workflow(workflow_json=wf.to_ui())
    assert result["workflow_id"] and "model_paths_resolved" not in result


async def test_file_import_is_named_after_the_file(live, tmp_path):
    wf, _ = _unet_graph(live)
    path = tmp_path / "my portrait.json"
    path.write_text(json.dumps(wf.to_ui()), encoding="utf-8")
    result = await server.import_workflow(file_path=str(path))
    assert server._session().title(result["workflow_id"]) == "my portrait"
    named = await server.import_workflow(file_path=str(path), title="mine")
    assert server._session().title(named["workflow_id"]) == "mine"


def test_short_name_ends_at_a_word():
    assert _short_name("qwen_image_vae") == "qwen_image_vae"
    assert _short_name(LONG.removesuffix(".safetensors")) == "krea2_raw_int8_convrot_scaled"
    assert _short_name("a" * 32 + "_tail") == "a" * 32  # the cut falls on the separator
    assert _short_name("x" * 50) == "x" * 32


def test_title_width_matches_the_editor(oi):
    _, node = _unet_graph(oi)
    node.title = "Load Diffusion Model: krea2_raw_int8_convrot"
    assert 345 <= title_width(node, oi) <= 365  # the editor loads it 354 wide
    assert fit_size(node, oi)[0] == title_width(node, oi)
    node.size = [250.0, 100.0]
    assert 250 < visible_box(node, oi)[2] - node.pos[0] <= title_width(node, oi)
    node.size = [340.0, 100.0]  # close to what the editor saves: no false overlap
    assert visible_box(node, oi)[2] - node.pos[0] == 340.0
    wf = Workflow.new()
    for drawn_by_itself in ("Reroute", "Label (rgthree)"):
        assert title_width(wf.add_node(drawn_by_itself, title="x" * 60), oi) == 0


def test_organize_leaves_room_for_long_titles(oi):
    wf, loader = _unet_graph(oi, LONG)
    lora = wf.add_node("LoraLoader", object_info=oi)
    wf.connect(loader.id, 0, lora.id, "model", oi)
    lora.title = "A hand-written title that is far wider than the node itself"
    annotate(wf, oi)
    assert (loader.title or "").endswith(": krea2_raw_int8_convrot_scaled")
    for node in (loader, lora):
        assert node.size[0] >= title_width(node, oi)
    assert loader.pos[0] + loader.size[0] <= lora.pos[0] or loader.pos[1] != lora.pos[1]


def test_knob_table_lists_a_few_options(oi):
    wf = Workflow.new()
    row = next(r for r in knobs.knob_rows([wf.add_node("KSampler", object_info=oi)], oi) if "sampler_name" in r)
    choices = row.split("|")[3]
    total = len(oi["KSampler"]["input"]["required"]["sampler_name"][0])
    assert choices.count(",") == knobs._ROW_CHOICES - 1
    assert f"(+{total - knobs._ROW_CHOICES} more)" in choices


def test_generated_notes_use_plain_characters(oi, tmp_path):
    knowledge.save_learning(
        tmp_path, "krea2", {"notes": {"loaders": "Keep CFG at 1 \u2014 it\u2019s distilled\u2026"}}, "test"
    )
    wf, loader = _unet_graph(oi, LONG)
    sampler = wf.add_node("KSampler", object_info=oi)
    wf.connect(loader.id, 0, sampler.id, "model", oi)
    annotate(wf, oi, learned_dir=tmp_path)
    notes = [n.widgets_values[0] for n in wf.nodes.values() if n.type == "MarkdownNote"]
    assert any("it's distilled..." in " ".join(t.split()) for t in notes)
    assert all(t.isascii() for t in notes)
