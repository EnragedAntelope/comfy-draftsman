"""0.25.18: Ideogram 4.6 / sweep session feedback - ideogram46 floor, clip-only
LoRA advice, linked sweep seeds, labelled sweep files, unclipped sweep text,
always_rerun from what ran, separator-normalized paths, stale linked text,
unknown tool arguments, and quieter LoRA Manager drift."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from comfy_draftsman import knowledge, server
from comfy_draftsman.graph import knobs
from comfy_draftsman.graph.lint import lint
from comfy_draftsman.graph.model import Workflow
from comfy_draftsman.graph.validate import listed_spelling, validate
from test_round27_qwen21 import SWEEP_OI, SweepClient, server_state  # noqa: F401 - fixture

OI: dict[str, Any] = {
    "UNETLoader": {
        "input": {"required": {
            "unet_name": [["ideogram\\ideogram_4.6_dev_bf16.safetensors", "ideogram4_fp8_scaled.safetensors"]],
            "weight_dtype": [["default", "fp8_e4m3fn"]],
        }},
        "output": ["MODEL"], "python_module": "nodes",
    },
    "LoraLoader": {
        "input": {"required": {
            "model": ["MODEL"], "clip": ["CLIP"],
            "lora_name": [["other.safetensors"]],
            "strength_model": ["FLOAT", {"default": 1.0, "min": -100, "max": 100}],
            "strength_clip": ["FLOAT", {"default": 1.0, "min": -100, "max": 100}],
        }},
        "output": ["MODEL", "CLIP"], "python_module": "nodes",
    },
    "LoadImageExtended": {
        "input": {"required": {"image": [["a.png", "b.png"], {"image_upload": True}]}},
        "output": ["IMAGE"], "python_module": "custom_nodes.Chibi-Nodes",
    },
    # Impact's ImageReceiver: an image combo with no upload flag, filled at run time
    "ImageReceiver": {
        "input": {"required": {"image": [["a.png", "b.png"]]}},
        "output": ["IMAGE"], "python_module": "custom_nodes.ComfyUI-Impact-Pack",
    },
    "SaveImage": {
        "input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING", {"default": "x"}]}},
        "output": [], "output_node": True, "python_module": "nodes",
    },
    "PrimitiveString": {"input": {"required": {"value": ["STRING", {}]}}, "output": ["STRING"], "python_module": "nodes"},
    "CreateExtraMetaData": {
        "input": {"required": {"key1": ["STRING", {}], "value1": ["STRING", {}]}},
        "output": ["EXTRA"], "python_module": "custom_nodes.meta",
    },
    "TriggerWord Toggle (LoraManager)": {
        "input": {"required": {"group_mode": ["BOOLEAN", {"default": True}],
                               "default_active": ["BOOLEAN", {"default": True}],
                               "allow_strength_adjustment": ["BOOLEAN", {"default": False}]},
                  "optional": {}},
        "output": ["STRING"], "python_module": "custom_nodes.lora-manager",
    },
}


# --- knowledge ------------------------------------------------------------------


def test_ideogram46_files_detect_as_ideogram46_not_ideogram4():
    for name, family in (
        ("ideogram_4.6_int8_convrot.safetensors", "ideogram46"),
        ("ideogram\\ideogram_4.6_dev_bf16.safetensors", "ideogram46"),
        ("ideogram4_fp8_scaled.safetensors", "ideogram4"),
    ):
        wf = Workflow.new()
        node = wf.add_node("UNETLoader", object_info=OI)
        node.widgets_values = [name, "default"]
        assert knowledge.detect_family(wf, OI) == family, name
    g = knowledge.get_guidance("ideogram46")
    assert g["sampling"]["cfg"]["default"] == 1 and g["sampling"]["steps"]["default"] == 12
    assert "int8_convrot" in str(knowledge.get_guidance("ideogram4")["components"])


def test_record_learning_accepts_a_sampler_list(tmp_path):
    assert knowledge.shape_errors({"sampling": {"sampler": ["euler", "lcm"], "scheduler": "simple"}}) == []
    assert knowledge.shape_errors({"sampling": {"sampler": [1]}})
    knowledge.save_learning(tmp_path, "fam", {"sampling": {"sampler": ["lcm", "euler"]}}, "test")
    assert knowledge.get_guidance("fam", learned_dir=tmp_path)["sampling"]["samplers"] == ["lcm", "euler"]


# --- validate / knobs / lint ------------------------------------------------------


def _lora(strength_model: float) -> Workflow:
    wf = Workflow.new()
    node = wf.add_node("LoraLoader", object_info=OI)
    node.widgets_values = ["magic_prompt_lora.safetensors", strength_model, 1.0]
    return wf


def test_missing_clip_only_lora_is_not_called_optional():
    clip_only = next(f for f in validate(_lora(0), OI) if f["code"] == "invalid-combo-value")
    assert "clip-only" in clip_only["message"] and "optional" not in clip_only["message"]
    normal = next(f for f in validate(_lora(1.0), OI) if f["code"] == "invalid-combo-value")
    assert "optional" in normal["message"]


def test_knob_table_names_a_clip_only_lora():
    wf = _lora(0)
    rows = knobs.knob_rows(list(wf.nodes.values()), OI)
    assert any("clip-only" in r for r in rows) and not any("stylistic pull" in r for r in rows)


def test_missing_image_on_a_pack_loader_is_an_error():
    wf = Workflow.new()
    node = wf.add_node("LoadImageExtended", object_info=OI)
    node.widgets_values = ["gone.png"]
    hit = next(f for f in validate(wf, OI) if f.get("input") == "image")
    assert hit["level"] == "error" and "upload_image" in hit["message"]
    node.widgets_values = ["sub/ok.png"]  # upload_image(subfolder=) refs still pass
    assert not [f for f in validate(wf, OI) if f.get("input") == "image"]
    recv = Workflow.new()
    recv.add_node("ImageReceiver", object_info=OI).widgets_values = ["ImgSender_temp.png [temp]"]
    assert all(f["level"] != "error" for f in validate(recv, OI) if f.get("input") == "image")


def test_trigger_word_toggle_state_is_not_drift():
    wf = Workflow.new()
    node = wf.add_node("TriggerWord Toggle (LoraManager)", object_info=OI)
    node.widgets_values = [True, True, False, [], "", "[]"]
    assert not [f for f in validate(wf, OI) if f["code"] == "widget-count-drift"]


def test_diffusers_shard_is_linted():
    wf = Workflow.new()
    node = wf.add_node("UNETLoader", object_info=OI)
    node.widgets_values = ["ideogram/diffusion_pytorch_model-00001-of-00003.safetensors", "default"]
    assert any(f["code"] == "diffusers-format-model" for f in lint(wf, OI))


# --- edits -----------------------------------------------------------------------


def test_listed_spelling_swaps_the_separator():
    assert listed_spelling("UNETLoader", "unet_name", "ideogram/ideogram_4.6_dev_bf16.safetensors", OI) == (
        "ideogram\\ideogram_4.6_dev_bf16.safetensors"
    )
    assert listed_spelling("UNETLoader", "unet_name", "nope/x.safetensors", OI) == "nope/x.safetensors"


def test_set_widget_and_connect_over_stale_text():
    wf = Workflow.new()
    unet = wf.add_node("UNETLoader", object_info=OI)
    src = wf.add_node("PrimitiveString", object_info=OI)
    meta = wf.add_node("CreateExtraMetaData", object_info=OI)
    meta.widgets_values = ["Scheduler", "simple"]
    applied: list[str] = []
    server._apply_ops(wf, [
        {"op": "set_widget", "node_id": unet.id, "input": "unet_name",
         "value": "ideogram/ideogram_4.6_dev_bf16.safetensors"},
        {"op": "connect", "from_node": src.id, "from_output": 0, "to_node": meta.id, "to_input": "value1"},
    ], OI, applied, set())
    assert unet.widgets_values[0] == "ideogram\\ideogram_4.6_dev_bf16.safetensors"
    assert meta.widgets_values[1] == "" and "stale text 'simple'" in applied[-1]


def test_unknown_tool_argument_is_rejected():
    tool = server.mcp._tool_manager._tools["list_templates"]
    with pytest.raises(ValidationError, match="query"):
        tool.fn_metadata.arg_model.model_validate({"query": "ideogram"})
    tool.fn_metadata.arg_model.model_validate({"search": "ideogram"})


# --- sweeps ----------------------------------------------------------------------


def test_sweep_seed_drives_a_linked_int_source():
    api = {
        "1": {"class_type": "Gen", "inputs": {"seed": ["2", 0], "steps": 10}},
        "2": {"class_type": "PrimitiveInt", "inputs": {"value": 5}},
    }
    hit = server._drive_seeds(api, 99, {"1", "2"})
    assert api["2"]["inputs"]["value"] == 99 and hit == {"#2.value (feeds #1.seed)"}


def test_sweep_labels_plain_and_linked_filename_prefixes():
    api = {
        "1": {"class_type": "SaveImage", "inputs": {"filename_prefix": "run"}},
        "2": {"class_type": "SaveImage", "inputs": {"filename_prefix": ["3", 0]}},
    }
    server._label_filenames(api, "v1 s42", {"StringConcatenate": {}})
    assert api["1"]["inputs"]["filename_prefix"] == "run_v1-s42"
    assert api["2"]["inputs"]["filename_prefix"] == ["sweep_label_2", 0]
    assert api["sweep_label_2"]["inputs"] == {"string_a": ["3", 0], "string_b": "_v1-s42", "delimiter": ""}


class _TextClient(SweepClient):
    async def run_and_wait(self, api, timeout=600.0, extra_data=None, front=False, on_queued=None):
        res = await super().run_and_wait(api, timeout, extra_data, front)
        n = len(self.apis)
        res.update(ran_nodes=["1"], data_outputs={"1": {"text": "x" * 2000 if n == 1 else "same"}},
                   node_s={"#1 Gen": 600.0 if n == 1 else 2.0})
        return res


async def test_sweep_text_rerun_and_first_run(server_state, tmp_path):  # noqa: F811
    server_state._State.client = _TextClient()
    oi = {**SWEEP_OI, "Idle": {"input": {"required": {}}, "output": ["STRING"]}}

    async def _oi(refresh=False):
        return oi

    server_state._State.client.get_object_info = _oi
    try:
        wf = Workflow.new()
        wf.add_node("Gen", object_info=oi)
        wf.add_node("Idle", object_info=oi)  # never runs: must not show as always_rerun
        wf_id = server_state._session().create(wf, title="t")
        body = await server.run_workflow(
            wf_id, front=True, save_dir=str(tmp_path / "out"), allow_invalid=True,
            sweep={"seeds": [1, 2, 3]}, return_preview=False,
        )
        body = body[0] if isinstance(body, list) else body
        runs = body["runs"]
        assert len(runs[0]["data_outputs"]["1"]) > 1000 and "text_hint" in body
        assert runs[2]["data_outputs"]["1"] == "same as base s2"
        assert "always_rerun" not in body
        assert "first_run_note" in body
    finally:
        server_state._State.client = None


# --- review follow-ups ------------------------------------------------------------


def test_seed_from_a_computing_node_is_left_alone():
    api = {
        "1": {"class_type": "Gen", "inputs": {"seed": ["2", 0]}},
        "2": {"class_type": "IntAdd", "inputs": {"a": ["3", 0], "b": 1}},
        "3": {"class_type": "PrimitiveInt", "inputs": {"value": 5}},
    }
    assert server._drive_seeds(api, 99, {"1", "2", "3"}) == set()
    assert api["2"]["inputs"]["b"] == 1


def test_diffusers_lint_skips_notes_and_prose():
    wf = Workflow.new()
    note = wf.add_node("MarkdownNote", object_info=OI)
    note.widgets_values = ["get transformer/diffusion_pytorch_model-00001-of-00002.safetensors"]
    assert not any(f["code"] == "diffusers-format-model" for f in lint(wf, OI))


def test_long_or_path_text_survives_a_connect():
    wf = Workflow.new()
    src = wf.add_node("PrimitiveString", object_info=OI)
    meta = wf.add_node("CreateExtraMetaData", object_info=OI)
    meta.widgets_values = ["k", "my/project/prefix"]
    server._apply_ops(wf, [{"op": "connect", "from_node": src.id, "from_output": 0,
                            "to_node": meta.id, "to_input": "value1"}], OI, [], set())
    assert meta.widgets_values[1] == "my/project/prefix"


def test_lm_shortfall_still_reports_drift():
    wf = Workflow.new()
    node = wf.add_node("TriggerWord Toggle (LoraManager)", object_info=OI)
    node.widgets_values = [True]
    assert [f for f in validate(wf, OI) if f["code"] == "widget-count-drift"]


# --- 0.25.18 follow-ups -------------------------------------------------------------


def test_forced_and_primitive_writes_match_the_listed_separator():
    from comfy_draftsman.graph.model import PRIMITIVE_TYPE

    wf = Workflow.new()
    unet = wf.add_node("UNETLoader", object_info=OI)
    prim = wf.add_node(PRIMITIVE_TYPE)
    other = wf.add_node("UNETLoader", object_info=OI)
    wf.connect(prim.id, 0, unet.id, "unet_name", OI)
    path = "ideogram/ideogram_4.6_dev_bf16.safetensors"
    server._apply_ops(wf, [
        {"op": "set_widget", "node_id": prim.id, "input": "value", "value": path},
        {"op": "set_widget", "node_id": other.id, "input": "unet_name", "value": path, "force": True},
    ], OI, [], set())
    assert prim.widgets_values[0] == other.widgets_values[0] == path.replace("/", "\\")


def test_closest_model_suggestion_shares_the_model_name():
    oi = {**OI, "UNETLoader": {**OI["UNETLoader"], "input": {"required": {
        "unet_name": [["krea2_dev_fp8.safetensors", "ideogram4_fp8_scaled.safetensors"]],
        "weight_dtype": [["default"]],
    }}}}
    wf = Workflow.new()
    node = wf.add_node("UNETLoader", object_info=oi)
    node.widgets_values = ["krea_dev_fp8.safetensors", "default"]
    hit = next(f for f in validate(wf, oi) if f["code"] == "invalid-combo-value")
    assert hit.get("suggestion") is None and "krea2" not in hit["message"]
    node.widgets_values = ["ideogram4_fp8.safetensors", "default"]
    hit = next(f for f in validate(wf, oi) if f["code"] == "invalid-combo-value")
    assert hit["suggestion"] == "ideogram4_fp8_scaled.safetensors"


def test_write_time_lora_hint_allows_for_clip_only():
    from comfy_draftsman.graph.validate import check_widget_value

    problem = check_widget_value("LoraLoader", "lora_name", "magic_prompt_lora.safetensors", OI) or ""
    assert "clip-only" in problem and "optional" not in problem
