"""0.25.22: runs embed the workflow, stale caches are re-checked before refusing a
class, real node heights, video frame strips, dropdown search, download hints."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

import httpx
import pytest
import respx

from comfy_draftsman import server
from comfy_draftsman.comfy.catalog import search_nodes
from comfy_draftsman.comfy.registry import RegistryClient
from comfy_draftsman.graph.annotate import classify
from comfy_draftsman.graph.layout import fit_size, min_height, nudge_overlaps
from comfy_draftsman.graph.lint import lint
from comfy_draftsman.graph.model import Workflow
from comfy_draftsman.imaging import STRIP_FRAMES, is_video, video_strip
from comfy_draftsman.outputs import unfinished_download
from test_round27_qwen21 import SWEEP_OI, SweepClient, server_state  # noqa: F401

TEXT = ["STRING", {"multiline": True}]
OI: dict[str, Any] = {
    "Regex": {
        "input": {"required": {"string": TEXT, "pattern": TEXT, "replace": TEXT},
                  "optional": {"a": ["BOOLEAN", {}], "b": ["BOOLEAN", {}], "c": ["BOOLEAN", {}],
                               "count": ["INT", {"default": 0}]}},
        "output": ["STRING"],
    },
    "TriggerWord Toggle (LoraManager)": {
        "input": {"required": {"group_mode": ["BOOLEAN", {"default": True}]}},
        "output": ["STRING"], "python_module": "custom_nodes.lm",
    },
    "UNet loader with Name (Image Saver)": {
        "input": {"required": {"unet_name": [["a.safetensors"]]}},
        "output": ["MODEL", "STRING"], "category": "ImageSaver/utils",
    },
    "ImageBlur": {"input": {"required": {"image": ["IMAGE", {}]}}, "output": ["IMAGE"], "category": "image/filter"},
    "Resize": {
        "input": {"required": {"method": [["lanczos", "nvidia_rtx_vsr"]]}}, "output": ["IMAGE"],
        "display_name": "Resize Image",
    },
    "Loader": {"input": {"required": {"file": [["rtx model.safetensors"]]}}, "output": ["MODEL"]},
}


# --- layout -------------------------------------------------------------------------


def test_min_height_matches_the_editor():
    wf = Workflow.new()
    regex = wf.add_node("Regex", object_info=OI)
    toggle = wf.add_node("TriggerWord Toggle (LoraManager)", object_info=OI)
    assert 280 <= min_height(regex, OI) <= 310  # the editor draws RegexReplace at 292
    assert fit_size(toggle, OI)[1] >= 284


def test_overlap_counts_the_drawn_height():
    wf = Workflow.new()
    a, b = wf.add_node("Regex", object_info=OI), wf.add_node("Regex", object_info=OI)
    a.pos, b.pos = [0.0, 0.0], [0.0, 150.0]  # clear at the saved 100px, not at the drawn one
    a.size = b.size = [270.0, 100.0]
    assert any(f["code"] == "overlap" for f in lint(wf, OI))
    assert nudge_overlaps(wf, object_info=OI) == [b.id]
    assert not any(f["code"] == "overlap" for f in lint(wf, OI))


def test_edit_adds_a_node_at_its_real_size():
    wf = Workflow.new()
    server._apply_ops(wf, [{"op": "add_node", "class_type": "Regex"}], OI, [], set())
    assert next(iter(wf.nodes.values())).size[1] >= 280


def test_a_loader_in_a_packs_own_menu_is_a_model_node():
    wf = Workflow.new()
    assert classify(wf.add_node("UNet loader with Name (Image Saver)", object_info=OI), OI) == "models"
    assert classify(wf.add_node("ImageBlur", object_info=OI), OI) == "post"


# --- search -------------------------------------------------------------------------


def test_search_reaches_dropdown_values_but_not_file_names():
    hits = search_nodes(OI, "RTX")
    assert [h["class_type"] for h in hits] == ["Resize"]
    assert hits[0]["matched_choice"] == "method=nvidia_rtx_vsr"
    assert search_nodes(OI, "rt") == []  # whole words only


@respx.mock
async def test_pack_search_adds_packs_by_node_class(config):
    def answer(request):
        if "comfy_node_search" in request.url.params:
            return httpx.Response(200, json={"total": 2, "nodes": [{"id": "a"}, {"id": "nvidia"}]})
        return httpx.Response(200, json={"nodes": [{"id": "a"}]})

    respx.get("http://registry.test/nodes/search").mock(side_effect=answer)
    packs = await RegistryClient(config).search_packs("RTX")
    assert [p["pack_id"] for p in packs] == ["a", "nvidia"]
    assert packs[1]["matched_by"] == "node class name"


# --- a pack installed after the cache was read ----------------------------------------


class _Restarted:
    """Cached object_info without `New`; the live instance has it."""

    def __init__(self):
        self.cache: dict[str, Any] = {}
        self.full_reads = 0

    async def get_object_info(self, refresh=False):
        if refresh:
            self.full_reads += 1
            self.cache["New"] = OI["Regex"]
        return self.cache

    async def get_node_schemas(self, names):
        self.cache.update({n: OI["Regex"] for n in names if n == "New"})
        return self.cache


async def test_edit_looks_a_new_class_up_before_refusing(server_state):  # noqa: F811
    server_state._State.client = client = _Restarted()
    try:
        wf_id = server_state._session().create(Workflow.new(), title="t")
        res = await server.edit_workflow(wf_id, [{"op": "add_node", "class_type": "New"}])
        assert "error" not in res and client.full_reads == 0
        res = await server.edit_workflow(wf_id, [{"op": "add_node", "class_type": "Nope"}])
        assert "not installed" in res["error"]
    finally:
        server_state._State.client = None


async def test_search_re_reads_a_stale_cache_on_a_miss(server_state):  # noqa: F811
    server_state._State.client = client = _Restarted()
    try:
        assert [h["class_type"] for h in await server.search_nodes("new")] == ["New"]
        assert client.full_reads == 1
    finally:
        server_state._State.client = None


# --- model files mid-download ---------------------------------------------------------


def test_unfinished_download(tmp_path):
    folder = tmp_path / "h3"
    folder.mkdir()
    roots = [str(tmp_path), str(tmp_path / "gone")]
    assert "exists but the file is not in it" in (unfinished_download("h3\\big.safetensors", roots) or "")
    (folder / "big.safetensors.part").write_bytes(b"x")
    assert "big.safetensors.part" in (unfinished_download("h3/big.safetensors", roots) or "")
    assert unfinished_download("other.safetensors", roots) is None
    assert unfinished_download("../h3/big.safetensors", roots) is None


# --- sweep text -----------------------------------------------------------------------


def test_sweep_text_collapses_repeats():
    seen: dict[str, tuple[str, str]] = {}
    keys: set[tuple[str, str]] = set()
    prompt = "a long generated prompt " * 10
    first, _ = server._sweep_text(
        {"5": {"text": prompt}, "6": {"text": prompt}, "7": {"log": f"tokens 5\n{prompt}done"}}, "a", seen, keys)
    assert first["6"] == "same as #5" and prompt.strip() in first["5"]
    again, clipped = server._sweep_text(
        {"5": {"text": prompt}, "7": {"log": "y" * 900}, "note": "clipped"}, "b", seen, keys)
    assert again["5"] == "same as a" and clipped and len(again["7"]) < 400
    assert "note" not in again


# --- embedded workflow and video strips -------------------------------------------------


def _clip(path) -> bytes:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x180:rate=24",
         "-pix_fmt", "yuv420p", str(path)], check=True, timeout=60)
    return path.read_bytes()


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


@needs_ffmpeg
def test_video_strip_spans_the_clip(tmp_path):
    strip = video_strip(_clip(tmp_path / "c.mp4"), "c.mp4")
    assert strip is not None and strip.size == (256 * STRIP_FRAMES, 144)
    last = strip.crop((256 * (STRIP_FRAMES - 1), 0, 256 * STRIP_FRAMES, 144)).convert("L")
    assert last.getextrema()[1] > 100  # a frame, not tile's black padding
    assert video_strip(b"not a video", "c.mp4") is None
    assert is_video("a.MP4") and not is_video("a.png")


class _VideoClient(SweepClient):
    def __init__(self, data: bytes):
        super().__init__()
        self.data = data
        self.extras: list[Any] = []

    async def run_and_wait(self, api, timeout=600.0, extra_data=None, front=False, on_queued=None):
        self.extras.append(extra_data)
        res = await super().run_and_wait(api, timeout, extra_data, front)
        res["outputs"].insert(0, {"filename": "c.mp4", "subfolder": "", "type": "output", "kind": "images"})
        return res

    async def fetch_output(self, item):
        return self.data if item["filename"].endswith("mp4") else await super().fetch_output(item)


@needs_ffmpeg
async def test_sweep_strips_videos_and_embeds_each_cells_seed(server_state, tmp_path):  # noqa: F811
    client = server_state._State.client = _VideoClient(_clip(tmp_path / "c.mp4"))
    try:
        wf = Workflow.new()
        node = wf.add_node("Gen", object_info=SWEEP_OI)
        wf_id = server_state._session().create(wf, title="t")
        body = await server.run_workflow(
            wf_id, front=True, save_dir=str(tmp_path / "out"), sweep={"seeds": [7, 8]}, return_preview=False)
        body = body[0] if isinstance(body, list) else body
        assert "frame_strips" in body and "contact_sheet" in body  # the still after the mp4 is used too
        seeds = []
        for extra in client.extras:
            cell = Workflow.from_ui(extra["extra_pnginfo"]["workflow"])
            seeds.append(next(v for v in cell.nodes[node.id].widgets_values if v in (7, 8)))
        assert seeds == [7, 8]
    finally:
        server_state._State.client = None
