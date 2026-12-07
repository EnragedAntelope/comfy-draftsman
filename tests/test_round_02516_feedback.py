"""0.25.16: reference-identity session - API import keeps titles and LoRA
Manager nodes, export returns an error instead of raising, nudge moves the newer
node, frozen sweeps drop stage-only outputs, sweep cells carry data outputs."""

from __future__ import annotations

import json
from typing import Any

import pytest

import test_round45_fixes as r45
from comfy_draftsman import server
from comfy_draftsman.graph import widgets as w
from comfy_draftsman.graph.layout import nudge_overlaps
from comfy_draftsman.graph.model import OutputSlot, Workflow
from comfy_draftsman.session import Session
from test_round_02514_feedback import OI as LM_OI


@pytest.fixture(scope="module")
def object_info() -> dict[str, Any]:
    info = json.loads((r45.FIXTURES / "object_info_trimmed.json").read_text(encoding="utf-8"))
    return {**info, **LM_OI}


@pytest.fixture
def wired(tmp_path, config, monkeypatch, object_info):
    session = Session(tmp_path / "sessions")
    monkeypatch.setattr(server._State, "config", config)
    monkeypatch.setattr(server._State, "client", r45.FakeClient(object_info))
    monkeypatch.setattr(server._State, "session", session)
    return session


def test_add_node_gives_randomizer_and_pool_their_fresh_values(object_info):
    wf = Workflow.new()
    rand = wf.add_node("Lora Randomizer (LoraManager)", object_info=object_info)
    pool = wf.add_node("Lora Pool (LoraManager)", object_info=object_info)
    assert rand.properties[w.SAVED_WIDGET_NAMES_PROPERTY] == ["randomizer_config", "loras"]
    assert rand.widgets_values[0]["count_mode"] == "range" and rand.widgets_values[1] == []
    assert pool.widgets_values[0]["filters"]["tags"] == {"include": [], "exclude": []}
    # each node gets its own copy
    rand.widgets_values[0]["count_fixed"] = 1
    assert w.LM_FRESH_VALUES["Lora Randomizer (LoraManager)"][0]["count_fixed"] == 5
    api = wf.to_api(object_info)
    assert api[str(rand.id)]["inputs"]["randomizer_config"]["count_mode"] == "range"


def test_from_api_keeps_titles_and_lora_manager_values(object_info):
    api = {
        "1": {"class_type": "Lora Randomizer (LoraManager)", "_meta": {"title": "Pick a style"},
              "inputs": {"randomizer_config": {"count_mode": "fixed", "count_fixed": 1},
                         "loras": {"__value__": [{"name": "a", "strength": 1, "active": True}]}}},
        "2": {"class_type": "KSampler", "_meta": {"title": "KSampler"},
              "inputs": {"seed": 1, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                         "denoise": 1.0}},
    }
    wf = Workflow.from_api(api, object_info)
    rand, ks = wf.nodes[1], wf.nodes[2]
    assert rand.title == "Pick a style" and not ks.title
    assert rand.widgets_values[0]["count_fixed"] == 1
    assert rand.widgets_values[1] == [{"name": "a", "strength": 1, "active": True}]
    assert wf.to_api(object_info)["1"]["inputs"]["loras"] == {"__value__": rand.widgets_values[1]}


async def test_export_api_returns_an_error_for_a_missing_node(wired):
    wf = Workflow.new()
    n = wf.add_node("NoSuchPack", raw_widgets=[1])
    n.outputs.append(OutputSlot(name="IMAGE", type="IMAGE", slot_index=0))
    wf_id = wired.create(wf, title="t")
    res = await server.export_workflow_json(wf_id, format="api")
    assert "error" in res and "validate_workflow" in res["hint"]
    assert "nodes" in await server.export_workflow_json(wf_id, format="ui")


def test_nudge_moves_the_newer_node_even_when_it_sits_left():
    wf = Workflow.new()
    old = wf.add_node("Note", raw_widgets=["placed"])
    new = wf.add_node("Note", raw_widgets=["added"])
    old.pos, old.size = [500.0, 0.0], [300.0, 200.0]
    new.pos, new.size = [300.0, 50.0], [300.0, 100.0]  # left of and into the placed node
    assert nudge_overlaps(wf) == [new.id]
    assert old.pos == [500.0, 0.0]


def test_prune_frozen_drops_stage_only_outputs_and_keeps_shared_sources():
    api: dict[str, Any] = {
        "1": {"class_type": "Loader", "inputs": {}},                      # frozen, also feeds the detailer
        "2": {"class_type": "LLM", "inputs": {"m": ["1", 0]}},            # frozen
        "3": {"class_type": "PreviewAny", "inputs": {"source": ["2", 0]}},  # shows only the stage
        "4": {"class_type": "Detailer", "inputs": {"image": ["freeze_load", 0], "model": ["1", 0]}},
        "5": {"class_type": "Mixed", "inputs": {"a": ["2", 0], "b": ["6", 0]}},  # reads frozen + live
        "6": {"class_type": "Live", "inputs": {}},
        "freeze_load": {"class_type": "LoadImage", "inputs": {"image": "f.png [temp]"}},
    }
    server._prune_frozen(api, {"1", "2"})
    assert set(api) == {"1", "2", "4", "5", "6", "freeze_load"}
