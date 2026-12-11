"""0.25.21: an API prompt's control_after_generate is kept, not reported dropped,
and find_workflow indexes text encoder files and whole-word short tokens."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from comfy_draftsman import server
from comfy_draftsman.graph.model import Workflow

OI: dict[str, Any] = {
    "KSampler": {
        "input": {"required": {"seed": ["INT", {"default": 0, "control_after_generate": True}],
                               "steps": ["INT", {"default": 20}]}},
        "output": ["LATENT"],
    },
    "PrimitiveInt": {
        "input": {"required": {"value": ["INT", {"control_after_generate": "fixed"}]}},
        "output": ["INT"],
    },
    "CLIPLoader": {
        "input": {"required": {"clip_name": [["Krea2-Engineer-V1-bf16.safetensors", "t5.safetensors"]],
                               "type": [["krea2", "sd3"]]}},
        "output": ["CLIP"],
    },
    "UNETLoader": {"input": {"required": {"unet_name": [["krea2_turbo.safetensors"]]}}, "output": ["MODEL"]},
}


def test_api_control_after_generate_is_kept_and_not_unknown():
    api = {
        "1": {"class_type": "KSampler", "inputs": {"seed": 5, "control_after_generate": "randomize", "steps": 9}},
        "2": {"class_type": "PrimitiveInt", "inputs": {"value": 7, "value__control_after_generate": "increment"}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 1, "bogus": 2}},
    }
    wf = Workflow.from_api(api, OI)
    assert wf.nodes[1].widgets_values == [5, "randomize", 9]
    assert wf.nodes[2].widgets_values == [7, "increment"]
    assert server._unknown_api_inputs(api, OI) == ["KSampler #3: 'bogus'"]
    assert "control_after_generate" not in str(wf.to_api(OI))  # never reaches /prompt
    two = {"K2": {"input": {"required": {"seed": ["INT", {"control_after_generate": True}],
                                         "noise_seed": ["INT", {"control_after_generate": True}]}}}}
    amb = {"1": {"class_type": "K2", "inputs": {"seed": 1, "noise_seed": 2, "control_after_generate": "randomize"}}}
    assert server._unknown_api_inputs(amb, two) == ["K2 #1: 'control_after_generate'"]


def _profile(nodes):
    data = {"nodes": [{"id": i, "type": t, "widgets_values": v} for i, (t, v) in enumerate(nodes, 1)],
            "links": [], "version": 0.4}
    return server._profile_workflow("wf", data, OI, Path("."))


def test_find_indexes_text_encoders_and_skips_short_substrings():
    krea = _profile([("UNETLoader", ["krea2_turbo.safetensors"]),
                     ("CLIPLoader", ["Krea2-Engineer-V1-bf16.safetensors", "krea2"])])
    assert krea["text_encoders"] == ["Krea2-Engineer-V1-bf16.safetensors"]
    other = _profile([("CLIPLoader", ["t5.safetensors", "sd3"])])
    other["prompts"] = ["a photo of a cat"]
    tokens = server._intent_tokens("Krea2-Engineer to")
    assert server._score_profile(krea, tokens)[0] > 0
    assert "engineer" in server._score_profile(krea, tokens)[1]
    assert server._score_profile(other, tokens)[0] == 0  # 'to' no longer hits 'photo'
    assert "text_encoders" in server._present_match(krea, 2, [])


def test_find_indexes_pack_loras_and_prompt_widgets():
    oi = OI | {"TextEncodeQwenImage21": {"input": {"required": {"prompt": ["STRING", {"multiline": True}]}},
                                         "output": ["CONDITIONING"]}}
    data = {"nodes": [
        {"id": 1, "type": "Lora Loader (LoraManager)", "widgets_values": [
            {"version": 1}, "<lora:fk9_style_v1:1>", [{"name": "fk9_style_v1", "strength": 1}]]},
        {"id": 2, "type": "Power Lora Loader (rgthree)", "widgets_values": [
            {}, {"type": "PowerLoraLoaderHeaderWidget"}, {"on": True, "lora": "chroma\\photo\\nice.safetensors"}, ""]},
        {"id": 3, "type": "TextEncodeQwenImage21", "widgets_values": ["a castle at dusk"]},
    ], "links": [], "version": 0.4}
    p = server._profile_workflow("wf", data, oi, Path("."))
    assert p["loras"] == ["fk9_style_v1", "nice.safetensors"]
    assert p["prompts"] == ["a castle at dusk"]
    # an installed LoRA Manager name resolves to its real file
    oi["LoraLoader"] = {"input": {"required": {"lora_name": [["chars\\FK9_Style_v1.safetensors"]]}}, "output": []}
    p = server._profile_workflow("wf", data, oi, Path("."))
    assert p["loras"] == ["FK9_Style_v1.safetensors", "nice.safetensors"]


def test_find_text_encoder_keys_and_video_markers():
    oi = OI | {
        "LTXAVTextEncoderLoader": {"input": {"required": {"text_encoder": [["gemma3.safetensors"]]}}, "output": []},
        "CLIPVisionLoader": {"input": {"required": {"clip_name": [["siglip.safetensors"]]}}, "output": []},
    }
    nodes = [("LTXAVTextEncoderLoader", ["gemma3.safetensors"]), ("CLIPVisionLoader", ["siglip.safetensors"]),
             ("EmptyLTXVLatentVideo", [])]
    data = {"nodes": [{"id": i, "type": t, "widgets_values": v} for i, (t, v) in enumerate(nodes, 1)],
            "links": [], "version": 0.4}
    p = server._profile_workflow("wf", data, oi, Path("."))
    assert p["text_encoders"] == ["gemma3.safetensors"]
    assert "video" in p["features"]
    for cls in ("WanImageToVideo", "EmptyHunyuanLatentVideo", "SaveVideo"):
        assert "video" in _profile([(cls, [])])["features"], cls
    assert "video" not in _profile([("SeedVR2VideoUpscaler", [])])["features"]
