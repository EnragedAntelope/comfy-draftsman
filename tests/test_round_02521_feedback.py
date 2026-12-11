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


def test_model_hits_outrank_prompt_hits():
    def prof(name, base, prompt):
        return {"name": name, "family": None, "base_models": [base], "text_encoders": [], "loras": [],
                "resolutions": [], "features": [], "prompts": [prompt], "nodes": 5}
    tokens = server._intent_tokens("krea2 portrait photo")
    krea = prof("my_flow", "krea2_turbo.safetensors", "a city street")
    chroma = prof("Chroma Kaleidoscope", "chroma.safetensors", "a portrait photo of a woman")
    assert server._score_profile(krea, tokens)[0] > server._score_profile(chroma, tokens)[0]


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


TXT: dict[str, Any] = {
    "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"multiline": True}], "clip": ["CLIP"]}},
                       "output": ["CONDITIONING"]},
    "KSampler": {"input": {"required": {"positive": ["CONDITIONING"], "negative": ["CONDITIONING"]}},
                 "output": ["LATENT"]},
}


def _graph(nodes, links):
    """nodes: (id, type, widgets, [(input name, type)], [output types]);
    links: (origin id, origin slot, target id, input name)."""
    out = []
    for nid, ntype, wv, ins, outs in nodes:
        out.append({"id": nid, "type": ntype, "widgets_values": wv,
                    "inputs": [{"name": n, "type": t, "link": None} for n, t in ins],
                    "outputs": [{"name": t, "type": t, "links": []} for t in outs]})
    by_id = {n["id"]: n for n in out}
    raw = []
    for lid, (o, oslot, t, name) in enumerate(links, 1):
        slot = next(i for i, s in enumerate(by_id[t]["inputs"]) if s["name"] == name)
        by_id[t]["inputs"][slot]["link"] = lid
        raw.append([lid, o, oslot, t, slot, by_id[t]["inputs"][slot]["type"]])
    return {"nodes": out, "links": raw, "version": 0.4}


def test_linked_prompt_text_is_followed_upstream():
    enc = ("CLIPTextEncode", [""], [("clip", "CLIP"), ("text", "STRING")], ["CONDITIONING"])
    data = _graph([
        (1, "PrimitiveStringMultiline", ["a red fox in snow"], [], ["STRING"]),
        (2, "StringConcatenate", [", "], [("string_a", "STRING"), ("string_b", "STRING")], ["STRING"]),
        (3, "PrimitiveStringMultiline", ["golden hour light"], [], ["STRING"]),
        (4, *enc),
        (5, "CLIPTextEncode", ["blurry, low quality, cartoon"], [("clip", "CLIP")], ["CONDITIONING"]),
        (6, "KSampler", [], [("positive", "CONDITIONING"), ("negative", "CONDITIONING")], ["LATENT"]),
        (7, "WanVideoNAG", [], [("conditioning", "CONDITIONING")], ["MODEL"]),
    ], [(1, 0, 2, "string_a"), (3, 0, 2, "string_b"), (2, 0, 4, "text"),
        (4, 0, 6, "positive"), (5, 0, 6, "negative"), (5, 0, 7, "conditioning")])
    p = server._profile_workflow("wf", data, TXT, Path("."))
    # concat parts, never the delimiter; the negative (also feeding NAG) is left out
    assert p["prompts"] == ["a red fox in snow", "golden hour light"]


def test_negative_through_a_conditioning_pass_through_is_left_out():
    data = _graph([
        (1, "CLIPTextEncode", ["a red fox in snow"], [("clip", "CLIP")], ["CONDITIONING"]),
        (2, "CLIPTextEncode", ["wrong anatomy, cartoon"], [("clip", "CLIP")], ["CONDITIONING"]),
        (3, "ReferenceLatent", [], [("conditioning", "CONDITIONING")], ["CONDITIONING"]),
        (4, "CFGGuider", [], [("positive", "CONDITIONING"), ("negative", "CONDITIONING")], ["GUIDER"]),
    ], [(1, 0, 4, "positive"), (2, 0, 3, "conditioning"), (3, 0, 4, "negative")])
    assert server._profile_workflow("wf", data, TXT, Path("."))["prompts"] == ["a red fox in snow"]


def test_nag_bypassed_and_unwired_encoders_are_left_out():
    data = _graph([
        (1, "CLIPTextEncode", ["a red fox in snow"], [("clip", "CLIP")], ["CONDITIONING"]),
        (2, "CLIPTextEncode", ["blurry, watermark"], [("clip", "CLIP")], ["CONDITIONING"]),
        (3, "CLIPTextEncode", ["bypassed text here"], [("clip", "CLIP")], ["CONDITIONING"]),
        (4, "CLIPTextEncode", ["unwired text here"], [("clip", "CLIP")], ["CONDITIONING"]),
        (5, "LTX2_NAG", [], [("nag_cond_video", "CONDITIONING")], ["MODEL"]),
        (6, "KSampler", [], [("positive", "CONDITIONING"), ("negative", "CONDITIONING")], ["LATENT"]),
    ], [(1, 0, 6, "positive"), (2, 0, 5, "nag_cond_video"), (3, 0, 6, "negative")])
    data["nodes"][2]["mode"] = 4
    data["links"][2][4] = 0  # the bypassed encoder also feeds positive: mode alone must exclude it
    assert server._profile_workflow("wf", data, TXT, Path("."))["prompts"] == ["a red fox in snow"]


def test_show_text_beside_an_llm_beats_its_instruction():
    data = _graph([
        (1, "EA_LMStudio", ["You are a photographer. Write one image prompt."], [], ["STRING"]),
        (2, "ShowText|pysssss", [["a lighthouse at dusk, long exposure"]], [("text", "STRING")], ["STRING"]),
        (3, "CLIPTextEncode", [""], [("clip", "CLIP"), ("text", "STRING")], ["CONDITIONING"]),
    ], [(1, 0, 2, "text"), (1, 0, 3, "text")])
    assert server._profile_workflow("wf", data, TXT, Path("."))["prompts"] == ["a lighthouse at dusk, long exposure"]


def test_getnode_text_resolves_through_its_setnode():
    data = _graph([
        (1, "PrimitiveStringMultiline", ["a quiet harbor at dawn"], [], ["STRING"]),
        (2, "SetNode", ["prompt"], [("STRING", "STRING")], ["STRING"]),
        (3, "GetNode", ["prompt"], [], ["STRING"]),
        (4, "CLIPTextEncode", [""], [("clip", "CLIP"), ("text", "STRING")], ["CONDITIONING"]),
    ], [(1, 0, 2, "STRING"), (3, 0, 4, "text")])
    assert server._profile_workflow("wf", data, TXT, Path("."))["prompts"] == ["a quiet harbor at dawn"]


def test_subgraph_prompts_and_models_are_profiled():
    import json
    root = Path(__file__).parent / "fixtures"
    data = json.loads((root / "subgraph_real_template.json").read_text(encoding="utf-8"))
    oi = json.loads((root / "object_info_trimmed.json").read_text(encoding="utf-8"))
    p = server._profile_workflow("wf", data, oi, Path("."))
    assert p["prompts"] and p["prompts"][0].startswith("Giant blue and purple big billboard")
    assert p["base_models"] == ["z_image_turbo_bf16.safetensors"]


class _CountingClient:
    def __init__(self, files):
        self.files, self.reads = files, []  # {path: (modified, data)}

    async def list_userdata_workflow_info(self):
        return [{"path": p, "modified": m, "size": 1} for p, (m, _) in self.files.items()]

    async def get_userdata_workflow(self, name):
        self.reads.append(name)
        return self.files[f"{name}.json"][1]


async def test_profiles_are_cached_by_modified_time_and_scanned_newest_first(monkeypatch, tmp_path):
    def wf(prompt):
        return _graph([(1, "CLIPTextEncode", [prompt], [("clip", "CLIP")], ["CONDITIONING"]),
                       (2, "KSampler", [], [("positive", "CONDITIONING")], ["LATENT"])], [(1, 0, 2, "positive")])

    client = _CountingClient({"old.json": (100, wf("an old red barn")), "new.json": (200, wf("a new red car"))})
    from comfy_draftsman.config import Config

    cfg = Config(comfyui_url="http://comfy.test", session_dir=tmp_path / "s", learned_dir=tmp_path / "learned")
    monkeypatch.setattr(server._State, "config", cfg)
    monkeypatch.setattr(server, "_client", lambda: client)
    monkeypatch.setattr(server, "_object_info", lambda: _async(TXT))
    monkeypatch.setattr(server, "_FIND_SCAN_CAP", 1)
    first = await server.find_workflow("red")
    assert [m["name"] for m in first["matches"]] == ["new"] and "most recently changed" in first["note"]
    monkeypatch.setattr(server, "_FIND_SCAN_CAP", 10)
    await server.find_workflow("red")
    await server.find_workflow("barn")
    assert client.reads == ["new", "old"]  # each file read once; repeats hit the cache
    client.files["new.json"] = (300, wf("a new blue car"))
    assert (await server.find_workflow("blue"))["matches"][0]["name"] == "new"
    assert client.reads[-1] == "new"  # a changed file is read again
    del client.files["old.json"]
    await server.find_workflow("red")
    assert "old.json" not in server._PROFILE_CACHE["profiles"]


async def _async(value):
    return value


async def test_client_lists_workflow_info():
    import httpx
    import respx

    from comfy_draftsman.comfy.client import ComfyClient
    from comfy_draftsman.config import Config

    client = ComfyClient(Config(comfyui_url="http://comfy.test", session_dir=Path("."), learned_dir=Path(".")))
    with respx.mock:
        route = respx.get("http://comfy.test/api/userdata").mock(return_value=httpx.Response(
            200, json=[{"path": "sub\\a.json", "size": 5, "modified": 9}, "b.json", {"path": "log.md"}]))
        info = await client.list_userdata_workflow_info()
    assert info == [{"path": "sub/a.json", "modified": 9, "size": 5}, {"path": "b.json", "modified": 0, "size": 0}]
    assert "full_info=true" in str(route.calls[0].request.url)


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
