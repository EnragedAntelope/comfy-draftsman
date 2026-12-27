"""0.25.27: date tokens expand only in filename_prefix, set_pos sizes are at least what
the editor draws, sweep sheets number their cells, Krea2 VAE grain is not banding,
get_instance_info names the output folder, a full-size view says it is re-encoded,
values saved by name settle on import, and inner-node findings use the file's ids."""

from __future__ import annotations

import io
import json

import pytest
from PIL import Image

from comfy_draftsman import knowledge, server
from comfy_draftsman.graph.model import Workflow
from comfy_draftsman.graph.validate import validate
from comfy_draftsman.imaging import BANDING_VISIBLE, contact_sheet, downscale_image
from comfy_draftsman.session import Session


def _node(required, output=("IMAGE",)):
    return {
        "input": {"required": required}, "input_order": {"required": list(required)},
        "output": list(output), "output_name": list(output), "python_module": "nodes",
    }


SEED = ["INT", {"default": 0, "min": 0, "max": 2**50, "control_after_generate": True}]
OI = {
    "SaveImage": _node({"filename_prefix": ["STRING", {"default": "ComfyUI"}]}, ()),
    "RegexReplace": _node({"string": ["STRING", {}], "replace": ["STRING", {}]}, ("STRING",)),
    # "enabled" is the parameter the node gained after the files below were saved
    "Writer": _node(
        {"enabled": ["BOOLEAN", {"default": True}], "prompt": ["STRING", {}], "seed": SEED,
         "steps": ["INT", {"default": 4, "min": 1, "max": 99}]},
        ("STRING",),
    ),
}
PNG = Image.new("RGB", (64, 64))


@pytest.fixture
def live(config, monkeypatch):
    monkeypatch.setattr(server._State, "config", config)
    monkeypatch.setattr(server._State, "session", Session(config.session_dir))

    async def cached(refresh=False):
        return OI

    monkeypatch.setattr(server, "_object_info", cached)


def _writer(values, named, **extra):
    return {"id": 7, "type": "Writer", "pos": [0, 0], "size": [300, 200], "inputs": [], "outputs": [],
            "widgets_values": values, "widgets_values_named": named, **extra}


# --- date tokens ---


def test_date_tokens_expand_only_in_a_filename_prefix():
    wf = Workflow.new()
    save = wf.add_node("SaveImage", object_info=OI)
    regex = wf.add_node("RegexReplace", object_info=OI)
    save.widgets_values = ["%date:yyyy%/a"]
    regex.widgets_values = ["x", "%date:yyyy%/a"]
    api = wf.to_api(OI)
    assert api[str(save.id)]["inputs"]["filename_prefix"][:2] == "20"
    assert api[str(regex.id)]["inputs"]["replace"] == "%date:yyyy%/a"  # the browser sends it as typed

    prim = wf.add_node("PrimitiveNode")
    wf.connect(prim.id, 0, save.id, "filename_prefix", OI)
    prim.widgets_values = ["%date:yyyy%/b"]
    assert "%" not in wf.to_api(OI)[str(save.id)]["inputs"]["filename_prefix"]


# --- set_pos ---


async def test_set_pos_raises_a_size_the_editor_would_not_draw(live):
    wf = Workflow.new()
    node = wf.add_node("Writer", object_info=OI, title="A writer node")
    wf_id = server._session().create(wf, title="t")
    op = {"op": "set_pos", "node_id": node.id, "pos": [0, 0], "size": [20, 20]}
    out = await server.edit_workflow(wf_id, [op])
    assert node.size[0] > 20 and node.size[1] >= 4 * 24
    assert "raised" in json.dumps(out)
    drawn = list(node.size)
    out = await server.edit_workflow(wf_id, [{**op, "size": [drawn[0] + 50, drawn[1] + 50]}])
    assert node.size == [drawn[0] + 50, drawn[1] + 50] and "raised" not in json.dumps(out)


# --- sheets, banding, view, instance info ---


def test_contact_sheet_label_is_two_lines_cut_to_its_cell():
    sheet = contact_sheet([[(Image.new("RGB", (200, 50)), "#1 " + "W" * 90 + "\nseed 5"), (None, "")]], None)
    strip = sheet.crop((0, 50, 400, sheet.height))
    left, right = strip.crop((0, 0, 200, strip.height)), strip.crop((200, 0, 400, strip.height))
    assert len(left.getcolors(9999)) > 1 and len(right.getcolors(9999)) == 1  # nothing spills over
    half = strip.height // 2
    assert all(len(left.crop((0, y, 200, y + half)).getcolors(9999)) > 1 for y in (0, half))


def test_krea2_vae_grain_is_not_reported_as_stripes():
    grain = {"family": "krea2", **knowledge.get_guidance("krea2")["banding"]}
    assert BANDING_VISIBLE < 15 < grain["grain_max"]
    assert server._is_family_grain(15.0, "horizontal luma 16px", grain)
    assert not server._is_family_grain(12.0, "vertical color 27px", grain)


def test_full_resolution_keeps_more_detail_than_a_preview():
    noise = Image.effect_noise((700, 700), 90).convert("RGB")
    buf = io.BytesIO()
    noise.save(buf, format="PNG")
    full, preview = downscale_image(buf.getvalue(), None)[0], downscale_image(buf.getvalue(), 1024)[0]
    assert len(preview) < len(full) < len(buf.getvalue())


async def test_view_output_says_when_the_image_is_not_the_file(live, monkeypatch):
    big, small = io.BytesIO(), io.BytesIO()
    Image.effect_noise((700, 700), 90).convert("RGB").save(big, format="PNG")
    PNG.save(small, format="PNG")

    class Client:
        async def fetch_output(self, ref):
            return (big if ref["filename"] == "big.png" else small).getvalue()

    monkeypatch.setattr(server, "_client", Client)
    assert "re-encoded" in (await server.view_output("big.png", max_dim=None))[0]["meta"]["note"]
    assert "note" not in (await server.view_output("small.png"))[0]["meta"]


@pytest.mark.parametrize(
    ("os", "argv", "expected"),
    [
        ("win32", ["main.py", "--output-directory", "D:\\out"], "D:\\out"),
        ("nt", ["main.py", "--output-directory=D:\\out", "--port", "1"], "D:\\out"),
        ("posix", ["main.py", "--base-directory", "/data"], "/data/output"),
        ("linux", ["/opt/comfy/main.py"], "/opt/comfy/output"),
        ("linux", ["main.py", "--listen"], None),
        ("linux", ["/opt/comfy/main.py", "--output-directory", "rel"], None),
        ("linux", None, None),
    ],
)
def test_output_dir_only_when_the_launch_arguments_say(os, argv, expected):
    assert server._output_dir({"os": os, "argv": argv}) == expected


# --- widgets_values_named ---

SAVED = {"prompt": "a cat", "seed": 5, "control_after_generate": "randomize", "steps": 8}


async def test_import_realigns_values_saved_before_a_parameter_was_added(live):
    data = {"nodes": [_writer(list(SAVED.values()), {**SAVED, "preview": "not in widgets_values"})], "links": []}
    out = await server.import_workflow(data)
    assert out["widgets_realigned"] == ["#7 Writer"] and "widget_drift" not in out
    node = server._session().get(out["workflow_id"]).nodes[7]
    assert node.widgets_values == [True, "a cat", 5, "randomize", 8]


async def test_control_widget_named_after_its_mode_still_realigns(live):
    named = {"randomize" if k == "control_after_generate" else k: v for k, v in SAVED.items()}
    out = await server.import_workflow({"nodes": [_writer(list(SAVED.values()), named)], "links": []})
    assert out["widgets_realigned"]


async def test_import_reports_a_value_only_one_record_holds(live):
    named = {"enabled": True, **SAVED}
    data = {"nodes": [_writer([True, "a dog", 5, "randomize", 8], named)], "links": []}
    out = await server.import_workflow(data)
    assert out["value_conflicts"] == ["#7 Writer: prompt 'a dog' here, 'a cat' in the browser"]
    assert "widgets_realigned" not in out
    node = server._session().get(out["workflow_id"]).nodes[7]
    assert node.widgets_values[1] == "a dog"

    same = {"nodes": [_writer(list(named.values()), named)], "links": []}
    assert not {"value_conflicts", "widgets_realigned"} & set(await server.import_workflow(same))


async def test_a_js_widget_in_the_array_is_never_dropped(live):
    named = {"button": "x", **SAVED}  # a widget the schema does not know, saved by position too
    out = await server.import_workflow({"nodes": [_writer(list(named.values()), named)], "links": []})
    assert "widgets_realigned" not in out
    assert server._session().get(out["workflow_id"]).nodes[7].widgets_values == list(named.values())


# --- subgraphs ---

SG = "11111111-2222-3333-4444-555555555555"


def _wrapped(inner):
    return {
        "nodes": [{"id": 104, "type": SG, "pos": [0, 0], "size": [200, 100], "inputs": [], "outputs": []}],
        "links": [],
        "definitions": {"subgraphs": [{"id": SG, "name": "Pack", "nodes": [inner], "links": [],
                                       "inputs": [], "outputs": []}]},
    }


async def test_inner_nodes_settle_too_and_drop_the_stale_copy(live):
    out = await server.import_workflow(_wrapped(_writer(list(SAVED.values()), dict(SAVED))))
    assert out["widgets_realigned"] == ["Pack #7 Writer"]
    named = {"enabled": True, **SAVED}
    out = await server.import_workflow(_wrapped(_writer([True, "a dog", 5, "randomize", 8], named)))
    assert out["value_conflicts"][0].startswith("Pack #7 Writer: prompt")
    inner = server._session().get(out["workflow_id"]).subgraph_defs()[SG]["nodes"][0]
    assert "widgets_values_named" not in inner


def test_inner_node_findings_name_an_id_the_file_has():
    wf = Workflow.from_ui(_wrapped(_writer([True, "x", 5, "fixed", 999], {})))
    found = [f for f in validate(wf, OI) if f.get("input") == "steps"]
    assert found and all("#104:7" in f["message"] and "#105" not in f["message"] for f in found)
