"""0.25.28: port_workflow swaps the model, text encoder and VAE whether they come from one
checkpoint or from separate files, and leaves every loader that does something else alone."""

from __future__ import annotations

import copy
import json

import pytest

from comfy_draftsman import knowledge, server
from comfy_draftsman.graph.model import Workflow
from comfy_draftsman.graph.port import port_workflow
from test_round_02528_port_subgraphs import DEF, OUTER, _node, _runs, _socket, _wf, _widget

# What Comfy-Org's templates load for each family (workflow_templates, read 2026-12-31):
# model, text encoder class, its `type`, text encoder files, VAE.
TEMPLATES = {
    "anima": ("anima-base-v1.0", "CLIPLoader", "stable_diffusion", ["qwen_3_06b_base"], "qwen_image_vae"),
    "bernini_r": ("wan2.2_bernini_r_low_noise_fp8_scaled", "CLIPLoader", "wan", ["umt5_xxl_fp8_e4m3fn_scaled"], "wan_2.1_vae"),
    "boogu_image": ("boogu_image_turbo_fp8_scaled", "CLIPLoader", "boogu", ["qwen3vl_8b_fp8_scaled"], "ae"),
    "chroma": ("Chroma1-HD-fp8mixed", "CLIPLoader", "chroma", ["t5xxl_fp8_e4m3fn_scaled"], "ae"),
    "ernie_image": ("ernie-image", "CLIPLoader", "flux2", ["ministral-3-3b"], "flux2-vae"),
    "fibo2": ("fibo2_dev_int8_convrot", "CLIPLoader", "fibo2", ["qwen3vl_4b_bf16"], "flux2-vae"),
    "flux": ("flux1-dev", "DualCLIPLoader", "flux", ["clip_l", "t5xxl_fp8_e4m3fn_scaled"], "ae"),
    "flux2": ("flux2_dev_fp8mixed", "CLIPLoader", "flux2", ["mistral_3_small_flux2_fp8"], "flux2-vae"),
    "flux3_klein": ("flux3-image-klein-int8-convrot", "CLIPLoader", "flux3", ["qwen3vl_4b_bf16"], "flux2-vae"),
    "hidream": (
        "hidream_i1_dev_fp8", "QuadrupleCLIPLoader", None,
        ["clip_l_hidream", "clip_g_hidream", "t5xxl_fp8_e4m3fn_scaled", "llama_3.1_8b_instruct_fp8_scaled"], "ae",
    ),
    "hunyuan_video": (
        "hunyuan_video_t2v_720p_bf16", "DualCLIPLoader", "hunyuan_video", ["clip_l", "llava_llama3_fp8_scaled"],
        "hunyuan_video_vae_bf16",
    ),
    "ideogram46": ("ideogram_4.6_int8_convrot", "CLIPLoader", "ideogram4", ["qwen3vl_8b_fp8_scaled"], "flux2-vae"),
    "joyai_image": ("joyai_image_edit_int8_convrot", "CLIPLoader", "joyimage", ["qwen3vl_8b_joyimage_edit_int8_convrot"], "wan_2.1_vae"),
    "krea2": ("krea2_turbo_fp8_scaled", "CLIPLoader", "krea2", ["qwen3vl_4b_bf16"], "qwen_image_vae"),
    "lens": ("lens_bf16", "CLIPLoader", "lens", ["gpt_oss_20b_nvfp4"], "flux2-vae"),
    "longcat_image": ("longcat_image_bf16", "CLIPLoader", "longcat_image", ["qwen_2.5_vl_7b_fp8_scaled"], "ae"),
    "mage_flow": ("mage_flow_int8_convrot", "CLIPLoader", "mage", ["qwen3vl_4b_bf16"], "mage_flow_vae_bf16"),
    "ming_image": ("ming_image_0.2_design_int8_convrot", "CLIPLoader", "qwen_image", ["ming_image_0.2_ling_mini_2.0_int8_convrot"], "ming_image_vae_bf16"),
    "minimax_h3_image": ("minimax_h3_image_pruned_int8_convrot", "CLIPLoader", "minimax", ["qwen3vl_32b_minimax_h3_int8_convrot"], "minimax_h3_image_vae_fp16"),
    "moss_image": ("moss_image_sft_int8_convrot", "CLIPLoader", "moss_image", ["qwen3.5_9b_int8_convrot"], "flux2-vae"),
    "newbie_image": ("NewBie-Image-Exp0.1-bf16", "DualCLIPLoader", "newbie", ["gemma_3_4b_it_bf16", "jina_clip_v2_bf16"], "ae"),
    "omnigen2": ("omnigen2_fp16", "CLIPLoader", "omnigen2", ["qwen_2.5_vl_fp16"], "ae"),
    "ovis_image": ("ovis_image_bf16", "CLIPLoader", "ovis", ["ovis_2.5"], "ae"),
    "pixeldit": ("pixeldit_1300m_1024px_bf16", "CLIPLoader", "pixeldit", ["gemma_2_2b_it_elm_bf16"], "pixel_space"),
    "qwen_image": ("qwen_image_fp8_e4m3fn", "CLIPLoader", "qwen_image", ["qwen_2.5_vl_7b_fp8_scaled"], "qwen_image_vae"),
    "qwen_image21": ("qwen_image_2.1_int8_convrot", "CLIPLoader", "qwen_image", ["qwen3vl_8b_fp8_scaled"], "qwen_image_2.1_vae_bf16"),
    "wan": ("wan2.1_t2v_14B_fp8_scaled", "CLIPLoader", "wan", ["umt5_xxl_fp8_e4m3fn_scaled"], "wan_2.1_vae"),
    "z_image": ("z_image_bf16", "CLIPLoader", "lumina2", ["qwen_3_4b"], "ae"),
}
# near misses that must not be picked, and files of variants
MORE_MODELS = [
    "flux1-fill-dev", "flux1-dev-kontext_fp8_scaled", "flux-2-klein-base-4b", "flux-2-klein-9b-fp8", "qwen_image_edit_2511_bf16",
    "qwen_image_layered_bf16", "z_image_turbo_bf16", "wan2.2_bernini_r_high_noise_fp8_scaled", "hunyuanvideo1.5_720p_t2v_fp16",
    "wan2.2_ti2v_5B_fp16", "lotus-depth-d-v1-1", "acestep_v1.5_turbo",
]
MORE_CLIPS = ["qwen_3_8b_fp8mixed", "qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot", "byt5_small_glyphxl_fp16", "ming_image_0.1_ling_mini_2.0_int8_convrot"]
MORE_VAES = ["KolorsVAE", "sdxl_vae", "wan2.2_vae", "hunyuanvideo15_vae_fp16", "qwen_image_layered_vae", "minimax_h3_audio_vae_fp32", "vae-ft-mse-840000"]
CKPT = "sd_xl_base_1.0.safetensors"


def _files(names):
    return sorted({n if n == "pixel_space" else f"{n}.safetensors" for n in names})


@pytest.fixture(scope="module")
def oi():
    with open("tests/fixtures/object_info_trimmed.json", encoding="utf-8") as fh:
        info = json.load(fh)
    clips = _files([f for _, _, _, files, _ in TEMPLATES.values() for f in files] + MORE_CLIPS)
    types = sorted({t for _, _, t, _, _ in TEMPLATES.values() if t} | {"sdxl", "ltxv", "hunyuan_video_15"})

    def node(takes, makes, category="loaders"):
        return {"input": {"required": takes}, "output": makes, "output_name": makes, "category": category, "output_node": False}

    def clip_loader(count):
        names = [f"clip_name{i + 1}" for i in range(count)] if count > 1 else ["clip_name"]
        return node({**{n: [clips, {}] for n in names}, **({"type": [types, {}]} if count < 3 else {})}, ["CLIP"])

    info |= {
        "CheckpointLoaderSimple": node({"ckpt_name": [[CKPT, "sd_xl_refiner_1.0.safetensors", "ltx-2.3-22b-dev.safetensors"], {}]}, ["MODEL", "CLIP", "VAE"]),
        "UNETLoader": node({
            "unet_name": [_files([m for m, *_ in TEMPLATES.values()] + MORE_MODELS), {}], "weight_dtype": [["default", "fp8_e4m3fn"], {}],
        }, ["MODEL"]),
        "CLIPLoader": clip_loader(1), "DualCLIPLoader": clip_loader(2), "QuadrupleCLIPLoader": clip_loader(4),
        "VAELoader": node({"vae_name": [_files([v for *_, v in TEMPLATES.values()] + MORE_VAES), {}]}, ["VAE"]),
        "TextGenerate": node({"clip": ["CLIP", {}], "prompt": ["STRING", {}]}, ["STRING"], "text"),
        "VAEDecodeAudio": node({"samples": ["LATENT", {}], "vae": ["VAE", {}]}, ["AUDIO"], "audio"),
        "LoraLoaderModelOnly": node({"model": ["MODEL", {}], "lora_name": [["old_style.safetensors"], {}], "strength_model": ["FLOAT", {"default": 1.0}]}, ["MODEL"]),
    }
    for kind in ("EmptyFlux2LatentImage", "EmptyChromaRadianceLatentImage"):
        info[kind] = info["EmptySD3LatentImage"]
    size = info["EmptySD3LatentImage"]["input"]["required"]
    info["EmptyHunyuanLatentVideo"] = node({**size, "length": ["INT", {"default": 25}]}, ["LATENT"], "latent/video")
    return info


def _graph(oi, model, dual=True, files=("clip_l.safetensors", "t5xxl_fp8_e4m3fn_scaled.safetensors"), kind="flux", vae="ae.safetensors"):
    """A flat text to image graph with separate loaders. Returns it with its nodes by name."""
    wf = Workflow.new()
    parts = {"model": "UNETLoader", "clip": "DualCLIPLoader" if dual else "CLIPLoader", "vae": "VAELoader", "text": "CLIPTextEncode",
             "latent": "EmptySD3LatentImage", "sampler": "KSampler", "decode": "VAEDecode", "save": "SaveImage"}
    n = {name: wf.add_node(cls, object_info=oi).id for name, cls in parts.items()}
    wf.set_widget(n["model"], "unet_name", model, oi)
    for widget, file in zip(("clip_name1", "clip_name2") if dual else ("clip_name",), files, strict=False):
        wf.set_widget(n["clip"], widget, file, oi)
    wf.set_widget(n["clip"], "type", kind, oi)
    wf.set_widget(n["vae"], "vae_name", vae, oi)
    for a, out, b, slot in (
        ("model", "MODEL", "sampler", "model"), ("clip", "CLIP", "text", "clip"), ("text", "CONDITIONING", "sampler", "positive"),
        ("text", "CONDITIONING", "sampler", "negative"), ("latent", "LATENT", "sampler", "latent_image"),
        ("sampler", "LATENT", "decode", "samples"), ("vae", "VAE", "decode", "vae"), ("decode", "IMAGE", "save", "images"),
    ):
        wf.connect(n[a], out, n[b], slot)
    return wf, n


def _flux(oi):
    return _graph(oi, "flux1-dev.safetensors")


def _z_image(oi, model="z_image_turbo_bf16.safetensors"):
    return _graph(oi, model, dual=False, files=("qwen_3_4b.safetensors",), kind="lumina2")


def _loads(wf, oi):
    """{class: its files and options} of the loaders that run."""
    return {kind: inputs for kind, inputs in _runs(wf, oi).values() if "Loader" in kind}


# --- what each family loads ---------------------------------------------------


@pytest.mark.parametrize("family", TEMPLATES)
def test_a_family_loads_what_its_official_template_loads(oi, family):
    """Every family's files are offered, so a pattern that is too wide picks a wrong one."""
    model, kind, clip_type, files, vae = TEMPLATES[family]
    wf, _ = (_z_image if family == "flux" else _flux)(oi)
    report = port_workflow(wf, family, oi)
    runs = _loads(wf, oi)
    assert runs["UNETLoader"]["unet_name"] == f"{model}.safetensors"
    assert [runs[kind][w] for w in runs[kind] if w.startswith("clip_name")] == [f"{f}.safetensors" for f in files]
    assert runs[kind].get("type") == clip_type
    assert runs["VAELoader"]["vae_name"] == (vae if vae == "pixel_space" else f"{vae}.safetensors")
    assert set(runs) == {"UNETLoader", kind, "VAELoader"}
    assert not any("no installed file" in f or "set the" in f for f in report["flags"])


def test_loader_details_agree_with_the_components_notes():
    without = set()
    for family in knowledge.list_families():
        guidance = knowledge.get_guidance(family)
        if guidance.get("loader") != "unet_clip_vae":
            continue
        if not (details := guidance.get("loader_nodes")):
            without.add(family)
            continue
        kind, clip_type = TEMPLATES[family][1:3]
        assert details["clip"]["class"] == kind and details["clip"].get("widgets", {}).get("type") == clip_type
        if clip_type:
            assert f"type={clip_type}" in str(guidance["components"]["text_encoders"])
    assert without == {"ideogram4", "minimax_h3"}  # two models; a picture and a sound VAE


@pytest.mark.parametrize(("family", "model", "clip", "vae"), [
    ("flux2", "flux-2-klein-base-4b", "qwen_3_4b", "flux2-vae"),
    ("flux2", "flux-2-klein-9b-fp8", "qwen_3_8b_fp8mixed", "flux2-vae"),
    ("wan", "wan2.2_ti2v_5B_fp16", "umt5_xxl_fp8_e4m3fn_scaled", "wan2.2_vae"),
    ("qwen_image", "qwen_image_layered_bf16", "qwen_2.5_vl_7b_fp8_scaled", "qwen_image_layered_vae"),
    ("hunyuan_video", "hunyuanvideo1.5_720p_t2v_fp16", "qwen_2.5_vl_7b_fp8_scaled", "hunyuanvideo15_vae_fp16"),
    ("chroma", "chroma-radiance-x0", "t5xxl_fp8_e4m3fn_scaled", None),
])
def test_the_other_files_follow_the_model_file(oi, family, model, clip, vae):
    oi = copy.deepcopy(oi)
    oi["UNETLoader"]["input"]["required"]["unet_name"][0] = [f"{model}.safetensors", "flux1-dev.safetensors"]
    wf, _ = _flux(oi)
    port_workflow(wf, family, oi)
    runs = _loads(wf, oi)
    loader = runs.get("CLIPLoader") or runs["DualCLIPLoader"]
    assert next(v for k, v in loader.items() if k.startswith("clip_name")) == f"{clip}.safetensors"
    assert runs["VAELoader"]["vae_name"] == (f"{vae}.safetensors" if vae else "pixel_space")


def test_a_model_whose_companion_is_unclear_says_what_it_needs(oi):
    oi = copy.deepcopy(oi)
    oi["UNETLoader"]["input"]["required"]["unet_name"][0] = ["flux2/someKleinMix_v3.safetensors", "flux1-dev.safetensors"]
    wf, _ = _flux(oi)
    (flag,) = [f for f in port_workflow(wf, "flux2", oi)["flags"] if "clip_name" in f]
    assert "Klein 4B: qwen_3_4b" in flag


def test_sound_models_are_not_sd15():
    assert knowledge.detect_family_from_filename("acestep_v1.5_turbo.safetensors")[0] is None
    for name in ("v1-5-pruned-emaonly.safetensors", "SD1.5/dreamlike.safetensors", "stable-diffusion-1.5.ckpt"):
        assert knowledge.detect_family_from_filename(name)[0] == "sd15"


def test_guidance_does_not_repeat_the_files(monkeypatch, tmp_path):
    import asyncio

    monkeypatch.setenv("DRAFTSMAN_SESSION_DIR", str(tmp_path))
    told = asyncio.run(server.get_model_guidance("z_image"))
    assert "loader_nodes" not in told and "qwen_3_4b" in str(told["components"])


# --- picking a file -----------------------------------------------------------


def test_the_file_for_the_same_job_is_picked(oi):
    """An edit model becomes an edit model; the two halves of a pair stay a pair."""
    wf, _ = _graph(oi, "flux1-dev-kontext_fp8_scaled.safetensors")
    port_workflow(wf, "qwen_image", oi)
    assert _loads(wf, oi)["UNETLoader"]["unet_name"] == "qwen_image_edit_2511_bf16.safetensors"

    wf, n = _flux(oi)
    oi = copy.deepcopy(oi)
    pair = ["wan2.2_t2v_high_noise_14B.safetensors", "wan2.2_t2v_low_noise_14B.safetensors"]
    oi["UNETLoader"]["input"]["required"]["unet_name"][0] += pair
    low, second = wf.add_node("UNETLoader", object_info=oi), wf.add_node("KSampler", object_info=oi)
    wf.set_widget(n["model"], "unet_name", pair[0], oi)
    wf.set_widget(low.id, "unet_name", pair[1], oi)
    wf.connect(low.id, "MODEL", second.id, "model")
    both = copy.deepcopy(wf)
    port_workflow(wf, "bernini_r", oi)
    assert [wf.get_widget(i, "unet_name", oi) for i in (n["model"], low.id)] == [
        "wan2.2_bernini_r_high_noise_fp8_scaled.safetensors", "wan2.2_bernini_r_low_noise_fp8_scaled.safetensors"]
    flags = port_workflow(both, "z_image", oi)["flags"]
    assert any(pair[0] in f and pair[1] in f and "redundant" in f for f in flags)


def test_a_missing_file_is_reported_and_the_rest_is_swapped(oi):
    oi = copy.deepcopy(oi)
    oi["VAELoader"]["input"]["required"]["vae_name"][0] = ["ae.safetensors", "sdxl_vae.safetensors"]
    wf, n = _flux(oi)
    (flag,) = [f for f in port_workflow(wf, "flux2", oi)["flags"] if "no installed file" in f]
    assert "flux2-vae" in flag and f"VAELoader.vae_name (#{n['vae']})" in flag
    assert _loads(wf, oi)["CLIPLoader"]["type"] == "flux2"


def test_an_option_this_comfyui_does_not_have_is_reported(oi):
    oi = copy.deepcopy(oi)
    oi["CLIPLoader"]["input"]["required"]["type"][0] = ["stable_diffusion", "flux2"]
    wf, _ = _flux(oi)
    assert any("has no type 'lumina2' here" in f for f in port_workflow(wf, "z_image", oi)["flags"])


def test_the_settings_are_those_of_the_file_that_is_loaded(oi):
    wf, n = _z_image(oi)
    wf.set_widget(n["sampler"], "steps", 30, oi)
    report = port_workflow(wf, "z_image", oi)
    assert report["variant"] == "turbo"
    assert (wf.get_widget(n["sampler"], "steps", oi), wf.get_widget(n["sampler"], "cfg", oi)) == (8, 1)
    assert not any("Loader" in c for c in report["changes"])  # the family's own file is not replaced


# --- the loaders around it ----------------------------------------------------


def test_separate_files_become_one_checkpoint(oi):
    wf, n = _flux(oi)
    wf.nodes[n["model"]].mode = 4  # bypassed: the new loader serves the others as well
    wf.nodes[n["latent"]].type = "EmptyFlux2LatentImage"
    report = port_workflow(wf, "sdxl", oi)
    assert _loads(wf, oi) == {"CheckpointLoaderSimple": {"ckpt_name": CKPT}}
    runs = _runs(wf, oi)
    (ckpt,) = [p for p, (kind, _) in runs.items() if kind == "CheckpointLoaderSimple"]
    assert runs[str(n["text"])][1]["clip"] == [ckpt, 1] and runs[str(n["decode"])][1]["vae"] == [ckpt, 2]
    assert runs[str(n["latent"])][0] == "EmptyLatentImage"
    assert [c for c in report["changes"] if c.startswith("replaced")] == [
        f"replaced UNETLoader #{n['model']}, DualCLIPLoader #{n['clip']}, VAELoader #{n['vae']} with CheckpointLoaderSimple #{ckpt}"]


def test_the_reply_names_every_file_a_new_loader_loads(oi):
    """Also one it happens to hold from the start: the first file in the list."""
    oi = copy.deepcopy(oi)
    oi["CLIPLoader"]["input"]["required"]["clip_name"][0] = ["qwen_3_4b.safetensors"]
    wf, _ = _flux(oi)
    assert any("clip_name = 'qwen_3_4b.safetensors'" in c for c in port_workflow(wf, "z_image", oi)["changes"])


def test_a_vae_loaded_next_to_a_checkpoint_is_swapped_too(oi):
    for family, vae in (("z_image", "ae.safetensors"), ("sdxl", None)):
        wf, n = _flux(oi)
        ckpt = wf.add_node("CheckpointLoaderSimple", object_info=oi)
        wf.connect(ckpt.id, "MODEL", n["sampler"], "model")
        wf.connect(ckpt.id, "CLIP", n["text"], "clip")
        for name in ("model", "clip"):
            wf.remove_node(n[name])
        wf.set_widget(ckpt.id, "ckpt_name", "ltx-2.3-22b-dev.safetensors", oi)
        wf.set_widget(n["vae"], "vae_name", "sdxl_vae.safetensors", oi)
        port_workflow(wf, family, oi)
        assert _loads(wf, oi).get("VAELoader") == (None if vae is None else {"vae_name": vae})


def test_a_prompt_writer_keeps_its_language_model(oi):
    wf, n = _z_image(oi)
    writer = wf.add_node("TextGenerate", object_info=oi)
    wf.connect(n["clip"], "CLIP", writer.id, "clip")
    for family in ("qwen_image", "flux", "sdxl"):
        ported = copy.deepcopy(wf)
        port_workflow(ported, family, oi)
        ui = ported.nodes
        link = ported.links[ui[writer.id].input_by_name("clip").link]
        assert link.origin_id == n["clip"] and ported.get_widget(n["clip"], "clip_name", oi) == "qwen_3_4b.safetensors"
        source = ported.links[ui[n["text"]].input_by_name("clip").link].origin_id
        assert source != n["clip"]


def test_a_sound_vae_and_a_helper_pipeline_are_left_alone(oi):
    wf, n = _flux(oi)
    sound, audio = wf.add_node("VAELoader", object_info=oi), wf.add_node("VAEDecodeAudio", object_info=oi)
    wf.set_widget(sound.id, "vae_name", "minimax_h3_audio_vae_fp32.safetensors", oi)
    wf.connect(sound.id, "VAE", audio.id, "vae")
    wf.connect(n["sampler"], "LATENT", audio.id, "samples")
    depth = {k: wf.add_node(k, object_info=oi).id for k in ("UNETLoader", "KSampler", "VAELoader", "VAEDecode")}
    wf.set_widget(depth["UNETLoader"], "unet_name", "lotus-depth-d-v1-1.safetensors", oi)
    wf.set_widget(depth["VAELoader"], "vae_name", "vae-ft-mse-840000.safetensors", oi)
    for a, out, b, slot in (("UNETLoader", "MODEL", "KSampler", "model"), ("KSampler", "LATENT", "VAEDecode", "samples"), ("VAELoader", "VAE", "VAEDecode", "vae")):
        wf.connect(depth[a], out, depth[b], slot)
    for family in ("z_image", "sdxl"):
        ported = copy.deepcopy(wf)
        flags = port_workflow(ported, family, oi)["flags"]
        assert ported.get_widget(sound.id, "vae_name", oi) == "minimax_h3_audio_vae_fp32.safetensors"
        assert ported.get_widget(depth["UNETLoader"], "unet_name", oi) == "lotus-depth-d-v1-1.safetensors"
        assert ported.get_widget(depth["VAELoader"], "vae_name", oi) == "vae-ft-mse-840000.safetensors"
        assert any("lotus-depth" in f and "alone" in f for f in flags)


def test_a_fine_tune_with_a_name_of_its_own_stays(oi):
    """Its text encoder shows that it is the target family already."""
    oi = copy.deepcopy(oi)
    oi["UNETLoader"]["input"]["required"]["unet_name"][0].append("intorealism_v60.safetensors")
    wf, n = _z_image(oi, "intorealism_v60.safetensors")
    report = port_workflow(wf, "z_image", oi)
    assert wf.get_widget(n["model"], "unet_name", oi) == "intorealism_v60.safetensors"
    assert any("intorealism_v60" in f and "alone" in f for f in report["flags"])
    port_workflow(wf, "flux", oi)
    assert _loads(wf, oi)["UNETLoader"]["unet_name"] == "flux1-dev.safetensors"


def test_a_port_done_halfway_by_hand_is_finished(oi):
    wf, n = _flux(oi)
    wf.set_widget(n["model"], "unet_name", "z_image_bf16.safetensors", oi)
    port_workflow(wf, "z_image", oi)
    runs = _loads(wf, oi)
    assert runs["UNETLoader"]["unet_name"] == "z_image_bf16.safetensors" and runs["CLIPLoader"]["type"] == "lumina2"


def test_a_packs_loader_stays_if_it_can_load_the_new_file(oi):
    oi = copy.deepcopy(oi)
    oi["UnetLoaderGGUF"] = copy.deepcopy(oi["UNETLoader"])
    oi["UnetLoaderGGUF"]["input"]["required"] = {"unet_name": [["flux1-dev-Q8.gguf", "z_image_turbo-Q8.gguf"], {}]}
    for family, kind in (("z_image", "UnetLoaderGGUF"), ("qwen_image", "UNETLoader")):
        wf, n = _flux(oi)
        gguf = wf.add_node("UnetLoaderGGUF", object_info=oi)
        wf.connect(gguf.id, "MODEL", n["sampler"], "model")
        wf.remove_node(n["model"])
        port_workflow(wf, family, oi)
        assert family in _loads(wf, oi)[kind]["unet_name"]


def test_what_was_made_for_the_old_model_is_named(oi):
    wf, n = _flux(oi)
    lora = wf.add_node("LoraLoaderModelOnly", object_info=oi)
    wf.connect(n["model"], "MODEL", lora.id, "model")
    wf.connect(lora.id, "MODEL", n["sampler"], "model")
    bypassed = copy.deepcopy(wf)
    bypassed.nodes[lora.id].mode = 4
    assert any("old_style.safetensors" in f for f in port_workflow(wf, "z_image", oi)["flags"])
    assert not any("old_style.safetensors" in f for f in port_workflow(bypassed, "z_image", oi)["flags"])


def test_ltx_has_no_text_encoder_in_its_checkpoint(oi):
    wf, n = _flux(oi)
    flags = port_workflow(wf, "ltx", oi)["flags"]
    assert wf.nodes[n["clip"]].type == "DualCLIPLoader"
    assert any("not in the checkpoint of ltx: set the text encoder" in f and f"#{n['clip']}" in f for f in flags)


def test_a_family_without_loader_details_gets_its_model_and_asks_for_the_rest(oi, tmp_path):
    knowledge.save_learning(tmp_path, "newthing", {
        "loader": "unet_clip_vae", "detect": {"checkpoint_patterns": ["lotus-depth"]}}, source="t")
    wf, n = _flux(oi)
    (flag,) = [f for f in port_workflow(wf, "newthing", oi, tmp_path)["flags"] if "no loader details" in f]
    assert wf.get_widget(n["model"], "unet_name", oi) == "lotus-depth-d-v1-1.safetensors"
    assert f"DualCLIPLoader #{n['clip']}, VAELoader #{n['vae']}" in flag and "record_learning" in flag
    # the example in the flag is what makes the next port complete
    knowledge.save_learning(tmp_path, "newthing", {"loader_nodes": {
        "clip": {"class": "CLIPLoader", "widgets": {"type": "flux2"}, "file_widgets": {"clip_name": ["ministral"]}},
        "vae": {"file_widgets": {"vae_name": ["flux2-vae"]}}}}, source="t")
    wf, _ = _flux(oi)
    port_workflow(wf, "newthing", oi, tmp_path)
    runs = _loads(wf, oi)
    assert runs["CLIPLoader"] == {"clip_name": "ministral-3-3b.safetensors", "type": "flux2"}
    assert runs["VAELoader"]["vae_name"] == "flux2-vae.safetensors"


def test_a_video_latent_loses_its_length_with_the_wire_into_it(oi):
    wf, n = _flux(oi)
    wf.nodes[n["latent"]].type = "EmptyHunyuanLatentVideo"
    wf.nodes[n["latent"]].widgets_values = [640, 480, 2, 33]
    frames = wf.add_node("PrimitiveNode", object_info=oi)
    wf.connect(frames.id, 0, n["latent"], "length", oi)
    port_workflow(wf, "sdxl", oi)
    assert [s.name for s in wf.nodes[n["latent"]].inputs if s.link] == []
    assert _runs(wf, oi)[str(n["latent"])] == ("EmptyLatentImage", {"width": 640, "height": 480, "batch_size": 2})


# --- settings the subgraph node shows -----------------------------------------


def _flux_definition(exposed=True):
    """FLUX text to image; text, the four files and steps are boundary inputs."""
    names = ("text", "unet_name", "clip_name1", "clip_name2", "vae_name", "steps")
    feed = {name: 20 + i if exposed else None for i, name in enumerate(names)}
    at = {"text": (4, 1), "unet_name": (1, 0), "clip_name1": (2, 0), "clip_name2": (2, 1), "vae_name": (3, 0), "steps": (6, 4)}
    links = [
        (1, 1, 0, 6, 0, "MODEL"), (2, 2, 0, 4, 0, "CLIP"), (3, 4, 0, 6, 1, "CONDITIONING"), (4, 4, 0, 6, 2, "CONDITIONING"),
        (5, 5, 0, 6, 3, "LATENT"), (6, 6, 0, 7, 0, "LATENT"), (7, 3, 0, 7, 1, "VAE"), (8, 7, 0, -20, 0, "IMAGE"),
    ]
    if exposed:
        links += [(feed[name], -10, i, *at[name], "COMBO") for i, name in enumerate(names)]
    keys = ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")
    return {
        "id": DEF, "version": 1, "revision": 0, "config": {}, "groups": [], "extra": {}, "name": "FLUX", "widgets": [],
        "state": {"lastGroupId": 0, "lastNodeId": 7, "lastLinkId": 30, "lastRerouteId": 0},
        "inputNode": {"id": -10, "bounding": [0, 0, 1, 1]}, "outputNode": {"id": -20, "bounding": [0, 0, 1, 1]},
        "inputs": [{"id": f"in-{name}", "name": name, "type": "COMBO", "linkIds": [feed[name]]} for name in names] if exposed else [],
        "outputs": [{"id": "out", "name": "IMAGE", "type": "IMAGE", "linkIds": [8]}],
        "nodes": [
            _node(1, "UNETLoader", ["flux1-dev.safetensors", "default"], [_widget("unet_name", "COMBO", feed["unet_name"])], [("MODEL", "MODEL", [1])]),
            _node(2, "DualCLIPLoader", ["clip_l.safetensors", "t5xxl_fp8_e4m3fn_scaled.safetensors", "flux"],
                  [_widget("clip_name1", "COMBO", feed["clip_name1"]), _widget("clip_name2", "COMBO", feed["clip_name2"])], [("CLIP", "CLIP", [2])]),
            _node(3, "VAELoader", ["ae.safetensors"], [_widget("vae_name", "COMBO", feed["vae_name"])], [("VAE", "VAE", [7])]),
            _node(4, "CLIPTextEncode", ["inner"], [_socket("clip", "CLIP", 2), _widget("text", "STRING", feed["text"])], [("CONDITIONING", "CONDITIONING", [3, 4])]),
            _node(5, "EmptySD3LatentImage", [1024, 1024, 1], [], [("LATENT", "LATENT", [5])]),
            _node(6, "KSampler", [5, "fixed", 20, 1.0, "euler", "simple", 1.0], [
                _socket("model", "MODEL", 1), _socket("positive", "CONDITIONING", 3), _socket("negative", "CONDITIONING", 4),
                _socket("latent_image", "LATENT", 5), _widget("steps", "INT", feed["steps"])], [("LATENT", "LATENT", [6])]),
            _node(7, "VAEDecode", [], [_socket("samples", "LATENT", 6), _socket("vae", "VAE", 7)], [("IMAGE", "IMAGE", [8])]),
        ],
        "links": [dict(zip(keys, ln, strict=True)) for ln in links],
    }


VALUES = ["a cat", "flux1-dev.safetensors", "clip_l.safetensors", "t5xxl_fp8_e4m3fn_scaled.safetensors", "ae.safetensors", 20]
NAMES = ["text", "unet_name", "clip_name1", "clip_name2", "vae_name", "steps"]


def _shown(ui_steps_link=None, definitions=None, kind=DEF, properties=None, values=VALUES):
    inst = _node(1, kind, values, [_widget(n, "COMBO", ui_steps_link if n == "steps" else None) for n in NAMES], [("IMAGE", "IMAGE", [1])])
    inst["properties"] = properties or {}
    return {
        "version": 0.4, "last_node_id": 9, "last_link_id": 9, "config": {}, "extra": {}, "groups": [],
        "nodes": [inst, _node(2, "SaveImage", ["img"], [_socket("images", "IMAGE", 1)])],
        "links": [[1, 1, 0, 2, 0, "IMAGE"]], "definitions": {"subgraphs": definitions or [_flux_definition()]},
    }


def _checked(wf, oi, steps):
    """The saved file runs Z-Image with the text from the subgraph node."""
    runs = _runs(wf, oi)
    by_kind = {kind: inputs for kind, inputs in runs.values()}
    assert by_kind["UNETLoader"]["unet_name"] == "z_image_bf16.safetensors"
    assert by_kind["CLIPLoader"] == {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2"}
    assert by_kind["CLIPTextEncode"]["text"] == "a cat" and by_kind["KSampler"]["steps"] == steps
    return by_kind


def test_the_subgraph_node_shows_the_new_files(oi):
    """One text encoder less: its setting goes, and the ones after it keep their values."""
    wf = _wf(_shown())
    port_workflow(wf, "z_image", oi)
    _checked(wf, oi, 30)
    (sg,) = wf.subgraph_defs().values()
    assert [(s["name"], s.get("label")) for s in sg["inputs"]] == [
        ("text", None), ("unet_name", None), ("clip_name1", "clip_name"), ("vae_name", None), ("steps", None)]
    assert wf.nodes[1].widgets_values == ["a cat", "z_image_bf16.safetensors", "qwen_3_4b.safetensors", "ae.safetensors", 30]
    shown = wf.to_ui()["nodes"][0]["inputs"]  # the editor reads the label here
    assert [s.get("label", s["name"]) for s in shown] == ["text", "unet_name", "clip_name", "vae_name", "steps"]

    ui = _shown()
    ui["definitions"]["subgraphs"][0]["inputs"][2]["label"] = "Text encoder"
    wf = _wf(ui)
    port_workflow(wf, "z_image", oi)
    assert next(iter(wf.subgraph_defs().values()))["inputs"][2]["label"] == "Text encoder"

    wf = _wf(_shown())
    port_workflow(wf, "sdxl", oi)
    assert wf.nodes[1].widgets_values == ["a cat", CKPT, 28]
    assert _loads(wf, oi) == {"CheckpointLoaderSimple": {"ckpt_name": CKPT}}


def test_a_wire_into_a_later_setting_moves_up_with_it(oi):
    ui = _shown(ui_steps_link=2)
    ui["nodes"].append(_node(3, "PrimitiveInt", [12], [], [("INT", "INT", [2])]))
    ui["links"].append([2, 3, 0, 1, 5, "INT"])
    oi = {**oi, "PrimitiveInt": {"input": {"required": {"value": ["INT", {}]}}, "output": ["INT"], "output_name": ["INT"], "category": "utils", "output_node": False}}
    wf = _wf(ui)
    port_workflow(wf, "sdxl", oi)
    link = wf.links[2]
    assert wf.nodes[1].inputs[link.target_slot].name == "steps" and wf.nodes[1].inputs[link.target_slot].link == 2
    assert next(i for k, i in _runs(wf, oi).values() if k == "KSampler")["steps"] == ["3", 0]


def test_an_older_files_settings_follow_too(oi):
    pairs = [["4", "text"], ["1", "unet_name"], ["2", "clip_name1"], ["2", "clip_name2"], ["3", "vae_name"], ["6", "steps"]]
    ui = _shown(definitions=[_flux_definition(False)], properties={"proxyWidgets": pairs})
    ui["nodes"][0]["inputs"] = []
    wf = _wf(ui)
    port_workflow(wf, "z_image", oi)
    _checked(wf, oi, 30)
    shown = [name for _, name in wf.nodes[1].properties["proxyWidgets"]]
    assert shown == ["text", "unet_name", "clip_name", "vae_name", "steps"]
    assert wf.nodes[1].widgets_values == ["a cat", "z_image_bf16.safetensors", "qwen_3_4b.safetensors", "ae.safetensors", 30]


def test_settings_shown_two_levels_up_follow(oi):
    inner = _node(3, DEF, VALUES, [_widget(n, "COMBO", 10 + i) for i, n in enumerate(NAMES)], [("IMAGE", "IMAGE", [1])])
    outer = {
        **{k: v for k, v in _flux_definition().items() if k not in ("nodes", "links", "inputs", "outputs")}, "id": OUTER, "name": "outer",
        "inputs": [{"id": f"o-{n}", "name": n, "type": "COMBO", "linkIds": [10 + i]} for i, n in enumerate(NAMES)],
        "outputs": [{"id": "oo", "name": "IMAGE", "type": "IMAGE", "linkIds": [1]}], "nodes": [inner],
        "links": [
            {"id": 1, "origin_id": 3, "origin_slot": 0, "target_id": -20, "target_slot": 0, "type": "IMAGE"},
            *({"id": 10 + i, "origin_id": -10, "origin_slot": i, "target_id": 3, "target_slot": i, "type": "COMBO"} for i in range(6)),
        ],
    }
    for order in (1, -1):  # the file may list either one first
        wf = _wf(_shown(definitions=[outer, _flux_definition()][::order], kind=OUTER))
        port_workflow(wf, "z_image", oi)
        _checked(wf, oi, 30)
        left = [n for n in NAMES if n != "clip_name2"]
        assert [s["name"] for s in wf.subgraph_defs()[OUTER]["inputs"]] == left == [s.name for s in wf.nodes[1].inputs]
        assert wf.subgraph_defs()[OUTER]["inputs"][2]["label"] == "clip_name" == wf.nodes[1].inputs[2].extra["label"]
        assert len(wf.nodes[1].widgets_values) == 5 == len(wf.subgraph_defs()[OUTER]["nodes"][0]["widgets_values"])


def test_a_file_setting_a_helper_shares_stays_with_the_helper(oi):
    sg = _flux_definition()
    sg["nodes"].append(_node(8, "VAELoader", ["ae.safetensors"], [_widget("vae_name", "COMBO", 40)], [("VAE", "VAE", [41])]))
    sg["nodes"].append(_node(9, "VAEDecodeAudio", [], [_socket("samples", "LATENT"), _socket("vae", "VAE", 41)], [("AUDIO", "AUDIO", [])]))
    sg["links"] += [
        {"id": 40, "origin_id": -10, "origin_slot": 4, "target_id": 8, "target_slot": 0, "type": "COMBO"},
        {"id": 41, "origin_id": 8, "origin_slot": 0, "target_id": 9, "target_slot": 1, "type": "VAE"},
    ]
    sg["inputs"][4]["linkIds"].append(40)
    wf = _wf(_shown(definitions=[sg]))
    port_workflow(wf, "flux2", oi)
    runs = _runs(wf, oi)
    assert runs["1:3"][1]["vae_name"] == "flux2-vae.safetensors" and runs["1:8"][1]["vae_name"] == "ae.safetensors"


def test_a_loader_left_alone_in_a_subgraph_used_twice_is_named_once(oi):
    ui = _shown()
    second = copy.deepcopy(ui["nodes"][0])
    second |= {"id": 3, "outputs": []}
    ui["nodes"].append(second)
    sg = ui["definitions"]["subgraphs"][0]
    sg["nodes"] += [
        _node(8, "UNETLoader", ["lotus-depth-d-v1-1.safetensors", "default"], [], [("MODEL", "MODEL", [40])]),
        _node(9, "KSampler", [5, "fixed", 20, 1.0, "euler", "simple", 1.0], [_socket("model", "MODEL", 40)], [("LATENT", "LATENT", [])]),
    ]
    sg["links"].append({"id": 40, "origin_id": 8, "origin_slot": 0, "target_id": 9, "target_slot": 0, "type": "MODEL"})
    wf = _wf(ui)
    report = port_workflow(wf, "z_image", oi)
    assert [f.split(" alone")[0] for f in report["flags"] if "left" in f] == ["left UNETLoader #1:8 'lotus-depth-d-v1-1.safetensors'"]
    assert wf.nodes[1].widgets_values == wf.nodes[3].widgets_values


def test_a_family_that_needs_more_files_points_to_its_notes(oi):
    oi = copy.deepcopy(oi)
    oi["UNETLoader"]["input"]["required"]["unet_name"][0].append("ideogram4_fp8_scaled.safetensors")
    wf, _ = _flux(oi)
    (flag,) = [f for f in port_workflow(wf, "ideogram4", oi)["flags"] if "no loader details" in f]
    assert "components" in flag and "record_learning" not in flag


def test_a_setting_the_node_does_not_take_is_left_and_named(oi):
    """SDTurboScheduler takes 1 to 10 steps; a port set it to 30, which ComfyUI refuses."""
    oi = copy.deepcopy(oi)
    oi["SDTurboScheduler"] = {
        "input": {"required": {
            "model": ["MODEL"],
            "steps": ["INT", {"default": 1, "min": 1, "max": 10}],
            "denoise": ["FLOAT", {"default": 1.0, "min": 0, "max": 1.0}],
        }},
        "output": ["SIGMAS"], "output_name": ["SIGMAS"], "category": "sampling/custom_sampling/schedulers",
    }
    wf, n = _flux(oi)
    turbo = wf.add_node("SDTurboScheduler", object_info=oi)
    wf.connect(n["model"], "MODEL", turbo.id, "model", oi)
    flags = port_workflow(wf, "sdxl", oi)["flags"]
    assert wf.get_widget(turbo.id, "steps", oi) == 1
    assert [f for f in flags if f.startswith(f"SDTurboScheduler #{turbo.id}") and "[1, 10] - left at 1" in f]


@pytest.mark.parametrize("damage", ["no values", "node gone", "source gone"])
def test_a_damaged_file_is_ported_as_far_as_it_goes(oi, damage):
    wf, n = _flux(oi)
    ui = wf.to_ui()
    by_id = {raw["id"]: raw for raw in ui["nodes"]}
    gone = None
    if damage == "no values":
        by_id[n["model"]]["widgets_values"] = None
    else:
        link = next(ln for ln in ui["links"] if ln[1] == n["vae" if damage == "node gone" else "model"])
        gone = link[3] if damage == "node gone" else link[1]
        ui["nodes"] = [raw for raw in ui["nodes"] if raw["id"] != gone]
    wf = Workflow.from_ui(ui)
    report = port_workflow(wf, "z_image", oi)
    assert report["changes"]
    # a new loader must not take the id of the node that is gone: links to it are still there
    assert gone not in wf.nodes


async def test_a_port_that_fails_half_way_changes_nothing(oi, monkeypatch, tmp_path):
    from comfy_draftsman.session import Session

    wf, _ = _flux(oi)
    store = Session(tmp_path)
    workflow_id, before = store.create(wf), copy.deepcopy(wf.to_ui())

    async def object_info(refresh=False):
        return oi

    def broken(draft, *_):
        draft.nodes.clear()
        raise RuntimeError("half way")

    monkeypatch.setattr(server, "_session", lambda: store)
    monkeypatch.setattr(server, "_object_info", object_info)
    monkeypatch.setattr(server, "port_engine", broken)
    with pytest.raises(RuntimeError):
        await server.port_workflow(workflow_id, "z_image")
    assert store.get(workflow_id).to_ui() == before


def test_a_new_node_does_not_take_the_id_of_a_deleted_one_that_links_still_name():
    """It would be wired to them: a text encoder loader as the negative prompt, say."""
    wf = Workflow.from_ui({"nodes": [_node(1, "KSampler", [], [_socket("model", "MODEL", 5)])], "links": [[5, 9, 0, 1, 0, "MODEL"]]})
    assert wf.add_node("UNETLoader").id == 10


def test_an_upscaler_does_not_replace_the_main_model(oi):
    """pid_flux1_... has FLUX in its name; alone in the folder it was taken for the model."""
    oi = copy.deepcopy(oi)
    oi["UNETLoader"]["input"]["required"]["unet_name"][0] = ["pid_flux1_1024_to_4096_4step_bf16.safetensors"]
    wf, _ = _z_image(oi)
    flags = port_workflow(wf, "flux", oi)["flags"]
    assert _loads(wf, oi)["UNETLoader"]["unet_name"] == "z_image_turbo_bf16.safetensors"
    assert any("no installed file matches" in f and "flux model file" in f for f in flags)
