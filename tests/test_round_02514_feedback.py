"""0.25.14: MOSS v3 session feedback - an unreached LoRA Pool no longer blocks,
LoRA Manager Randomizer/Pool run headless from their saved values, Civitai text
keeps its start, inspect_workflow shows layout, record_learning shape examples,
frozen sweeps flag %seed%, training base from more metadata keys, stale Show Text."""

from __future__ import annotations

from typing import Any

import pytest

from comfy_draftsman import knowledge, server
from comfy_draftsman.graph.lorabase import training_base, variant_mismatch
from comfy_draftsman.graph.model import Workflow
from comfy_draftsman.graph.validate import validate

OI: dict[str, Any] = {
    "Lora Pool (LoraManager)": {
        "input": {"required": {"pool_config": ["LORA_POOL_CONFIG", {}]}, "hidden": {"unique_id": "UNIQUE_ID"}},
        "output": ["POOL_CONFIG"],
    },
    "Lora Randomizer (LoraManager)": {
        "input": {"required": {"randomizer_config": ["RANDOMIZER_CONFIG", {}], "loras": ["LORAS", {}]},
                  "optional": {"pool_config": ["POOL_CONFIG", {}]}},
        "output": ["LORA_STACK"],
    },
    "StringFormat": {"input": {"required": {"f": ["STRING", {}]}, "optional": {"a": ["*", {}]}}, "output": ["STRING"]},
    "ShowText|pysssss": {"input": {"required": {"text": ["STRING", {"forceInput": True}]}},
                         "output": ["STRING"], "output_node": True},
}
POOL = {"version": 2, "filters": {"folders": {"include": ["moss/malcolmrey"], "exclude": []}}}
RAND = {"count_mode": "fixed", "count_fixed": 1, "roll_mode": "fixed", "last_used": []}
LORAS = [{"name": "moss/malcolmrey/galgadot", "strength": 1, "clipStrength": 1, "active": True}]


def _slot(name: str, kind: str, link: int | None = None, widget: bool = True) -> dict[str, Any]:
    return {"name": name, "type": kind, "link": link, **({"widget": {"name": name}} if widget else {})}


def _ui(rand_mode: int = 0) -> dict[str, Any]:
    """Pool -> Randomizer -> StringFormat -> ShowText, saved as the browser saves it."""
    nodes = [
        {"id": 1, "type": "Lora Pool (LoraManager)", "mode": 0, "pos": [0, 0], "size": [300, 200],
         "inputs": [_slot("pool_config", "LORA_POOL_CONFIG")],
         "outputs": [{"name": "POOL_CONFIG", "type": "POOL_CONFIG", "links": [1]}], "widgets_values": [POOL]},
        {"id": 2, "type": "Lora Randomizer (LoraManager)", "mode": rand_mode, "pos": [400, 0], "size": [300, 300],
         "inputs": [_slot("randomizer_config", "RANDOMIZER_CONFIG"), _slot("loras", "LORAS"),
                    _slot("pool_config", "POOL_CONFIG", 1, widget=False)],
         "outputs": [{"name": "LORA_STACK", "type": "LORA_STACK", "links": [2]}], "widgets_values": [RAND, LORAS]},
        {"id": 3, "type": "StringFormat", "mode": 0, "pos": [800, 0], "size": [200, 80],
         "inputs": [_slot("a", "*", 2, widget=False)],
         "outputs": [{"name": "STRING", "type": "STRING", "links": [3]}], "widgets_values": ["{a}"]},
        {"id": 4, "type": "ShowText|pysssss", "mode": 0, "pos": [1100, 0], "size": [300, 120],
         "flags": {"collapsed": True},
         "inputs": [_slot("text", "STRING", 3, widget=False)], "outputs": [], "widgets_values": ["old run text"]},
    ]
    links = [[1, 1, 0, 2, 2, "POOL_CONFIG"], [2, 2, 0, 3, 0, "LORA_STACK"], [3, 3, 0, 4, 0, "STRING"]]
    groups = [{"id": 1, "title": "G", "bounding": [-10, -40, 1500, 400]}]
    return {"last_node_id": 4, "last_link_id": 3, "nodes": nodes, "links": links, "groups": groups, "version": 0.4}


def test_randomizer_and_pool_run_headless_from_saved_values():
    wf = Workflow.from_ui(_ui())
    assert [f for f in validate(wf, OI) if f["level"] == "error"] == []
    api = wf.to_api(OI)
    assert api["1"]["inputs"]["pool_config"] == POOL
    assert api["2"]["inputs"]["randomizer_config"] == RAND
    assert api["2"]["inputs"]["loras"] == {"__value__": LORAS}  # the frontend's array wrap
    assert api["2"]["inputs"]["pool_config"] == ["1", 0]
    # set_widget reaches the saved list by name: pick a character for a test render
    pick = [{**LORAS[0], "name": "moss/malcolmrey/other"}]
    wf.set_widget(2, "loras", pick, OI)
    assert wf.to_api(OI)["2"]["inputs"]["loras"] == {"__value__": pick}


def test_layout_needs_the_saved_value_types():
    ui = _ui()
    ui["nodes"][1]["widgets_values"] = ["text", LORAS]  # not a config dict: unknown layout
    findings = validate(Workflow.from_ui(ui), OI)
    assert any(f["code"] == "js-widget-input" and f["node_id"] == 2 and f["level"] == "error" for f in findings)


def test_unreached_headless_node_is_info_not_a_block():
    ui = _ui(rand_mode=4)  # randomizer bypassed: nothing passes POOL_CONFIG on
    ui["nodes"][0]["widgets_values"] = ["junk"]  # pool falls back to a JS-widget error
    findings = [f for f in validate(Workflow.from_ui(ui), OI) if f["code"] == "js-widget-input"]
    assert [(f["node_id"], f["level"]) for f in findings] == [(1, "info")]
    assert "no output reaches this node" in findings[0]["message"]
    ui = _ui()
    ui["nodes"][0]["widgets_values"] = ["junk"]  # reached: still blocks
    assert any(f["level"] == "error" and f.get("node_id") == 1 for f in validate(Workflow.from_ui(ui), OI))


@pytest.mark.asyncio
async def test_inspect_shows_layout_and_flags_show_text(monkeypatch):
    wf = Workflow.from_ui(_ui())
    monkeypatch.setattr(server, "_wf", lambda _id: wf)
    monkeypatch.setattr(server, "_session", lambda: type("S", (), {"title": staticmethod(lambda _id: "t")})())
    out = await server.inspect_workflow("x")
    nodes = {n["id"]: n for n in out["nodes"]}
    assert nodes[2]["pos"] == [400, 0] and nodes[2]["size"] == [300, 300]
    assert nodes[4]["collapsed"] is True and "collapsed" not in nodes[2]
    assert out["group_boxes"] == {"#1": [-10, -40, 1500, 400]}
    assert nodes[4]["widgets_from"] == "last browser run, not this graph"
    assert "widgets_from" not in nodes[3]


def test_training_base_prefers_a_value_naming_the_variant():
    meta = {"ss_base_model_version": "moss_image",
            "ss_sd_model_name": "urn:air:moss:diffusion_model:huggingface:Comfy-Org/MOSS-Image@main/"
                                "diffusion_models/moss_image_base_int8_convrot.safetensors"}
    assert training_base(meta).endswith("moss_image_base_int8_convrot.safetensors")
    assert training_base({"ss_base_model_version": "moss_image"}) == "moss_image"
    assert training_base({"base_model": "OpenMOSS-Team/MOSS-Image-SFT"}) == "OpenMOSS-Team/MOSS-Image-SFT"
    assert training_base({}) is None


def test_variant_mismatch_ignores_precision_words():
    assert variant_mismatch("moss_image_base_bf16.safetensors", "moss_image_sft_deband_plus_int8_convrot.safetensors")
    assert not variant_mismatch("moss_image_base_bf16.safetensors", "moss_image_base_int8_convrot.safetensors")
    assert variant_mismatch("MOSS-Image-SFT", "moss_image_base_int8_convrot.safetensors")


class _FakeClient:
    async def list_models(self, folder: str) -> list[str]:
        return []

    async def get_model_metadata(self, folder: str, name: str) -> dict[str, Any]:
        return {"ss_base_model_version": "moss_image",
                "ss_sd_model_name": "urn:air:x/diffusion_models/moss_image_base_bf16.safetensors"}


@pytest.mark.asyncio
async def test_lora_base_findings_read_the_model_name_key(monkeypatch):
    server._LORA_BASE_CACHE.clear()
    monkeypatch.setattr(server, "_client", lambda: _FakeClient())
    monkeypatch.setattr(server, "lora_targets",
                        lambda *_: [(5, "char.safetensors", "moss_image_sft_deband_plus_int8_convrot.safetensors")])
    found = await server._lora_base_findings(Workflow.new(), {})
    assert [f["node_id"] for f in found] == [5]
    assert "'moss_image_base_bf16.safetensors'" in found[0]["message"]  # the file, not the urn
    server._LORA_BASE_CACHE.clear()


def _lm_client(description: str) -> Any:
    class _Resp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {"metadata": {"description": description}}

    class _Client:
        async def _get_json(self, path: str) -> dict[str, Any]:
            return {"items": [{"file_name": "char", "file_path": "/x/char.safetensors"}]}

        async def _send(self, method: str, path: str, **kw: Any) -> _Resp:
            return _Resp()

    return _Client()


@pytest.mark.asyncio
async def test_author_text_keeps_its_start(monkeypatch):
    short = "A photo quality slider for MOSS. " + "x " * 120 + "Negative values: amateur look. Recommended strength: -2 to 2."
    monkeypatch.setattr(server, "_client", lambda: _lm_client(short))
    assert (await server._lora_manager_info("char"))["author_text"] == short  # fits: shown whole
    long = "Intro. " + "filler words here " * 60 + "Use it well. Recommended strength 0.7 for portraits. " + "y " * 400
    monkeypatch.setattr(server, "_client", lambda: _lm_client(long))
    text = (await server._lora_manager_info("char"))["author_text"]
    assert text.startswith("...Recommended strength 0.7")  # the sentence, not mid-word


def test_record_learning_shape_error_shows_an_example():
    errors = dict(knowledge.shape_errors({"notes": ["a", "b"]}))
    assert errors["notes"] == 'notes must be a mapping (e.g. {"notes": {"topic": "text"}})'
    assert "cfg" in dict(knowledge.shape_errors({"sampling": "fast"}))["sampling"]
