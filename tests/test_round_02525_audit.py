"""0.25.25 audit: files the browser can open after a subgraph edit, honest run
status, queue actions that only touch the named prompt, and sweeps that keep
their finished cells when ComfyUI goes away."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
import websockets

from comfy_draftsman import knowledge, server
from comfy_draftsman.comfy.client import ComfyClient, ComfyConnectionError
from comfy_draftsman.comfy.progress import ProgressTracker
from comfy_draftsman.comfy.registry import RegistryClient, RegistryUnavailableError
from comfy_draftsman.config import Config
from comfy_draftsman.graph.model import MODE_MUTE, Workflow
from comfy_draftsman.graph.subgraph import flatten
from comfy_draftsman.graph.validate import validate
from comfy_draftsman.imaging import downscale_image
from test_round8_execution import BASE, _png_bytes, wired  # noqa: F401 - fixture
from test_round10_subgraphs import SG_ID, _doc
from test_round27_qwen21 import _variants, server_state, sweep_env  # noqa: F401 - fixtures

OI = {
    "Src": {"input": {"required": {}}, "output": ["IMAGE"], "output_name": ["IMAGE"]},
    "Use": {
        "input": {
            "required": {"image": ["IMAGE", {}], "steps": ["INT", {"default": 4}]},
            "optional": {"extra": ["IMAGE", {}]},
        },
        "output": [], "output_node": True,
    },
    "Boxes": {"input": {"required": {"boxes": ["STRING", {"default": ""}]}}, "output": [], "output_node": True},
}


# --- workflow files ---


def test_subgraph_edit_keeps_object_links_the_browser_can_read():
    doc = _doc()
    links = doc["definitions"]["subgraphs"][0]["links"]
    links[0]["parentId"] = 5  # runs through a reroute
    before = json.loads(json.dumps(links))
    wf = Workflow.from_ui(doc)
    wf.update_subgraph(SG_ID, wf.subgraph_as_workflow(SG_ID))
    assert wf.to_ui()["definitions"]["subgraphs"][0]["links"] == before


def test_array_links_from_an_older_draftsman_are_healed_on_load():
    doc = _doc()
    sg = doc["definitions"]["subgraphs"][0]
    good = json.loads(json.dumps(sg["links"]))
    sg["links"] = [list(ln.values()) for ln in good]
    assert Workflow.from_ui(doc).to_ui()["definitions"]["subgraphs"][0]["links"] == good


def test_round_trip_keeps_renamed_slots_but_not_stale_named_values():
    raw = {
        "nodes": [{
            "id": 1, "type": "Src", "showAdvanced": True, "widgets_values": [1],
            "widgets_values_named": {"steps": 1},
            "inputs": [{"name": "a", "type": "IMAGE", "link": None, "label": "Face", "localized_name": "x"}],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [], "label": "Out", "shape": 6}],
        }],
        "links": [None],
    }
    node = Workflow.from_ui(raw).to_ui()["nodes"][0]
    assert node["inputs"][0]["label"] == "Face" and "localized_name" not in node["inputs"][0]
    assert node["outputs"][0]["label"] == "Out" and node["outputs"][0]["shape"] == 6
    assert node["showAdvanced"] is True
    assert "widgets_values_named" not in node  # the browser may prefer it over an edited value


def test_boundary_input_wired_straight_to_a_boundary_output_survives_flatten():
    doc = _doc(
        instance_overrides={"inputs": [{"name": "latent", "type": "IMAGE", "link": 40}]},
        def_overrides={"links": [
            {"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": -20, "target_slot": 0, "type": "IMAGE"},
        ]},
        extra_nodes=[{
            "id": 5, "type": "LoadImage", "inputs": [], "widgets_values": ["a.png", "image"],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [40]}],
        }],
        extra_links=[[40, 5, 0, 1, 0, "IMAGE"]],
    )
    flat, _, diagnostics = flatten(Workflow.from_ui(doc), {})
    save = next(n for n in flat.nodes.values() if n.type == "SaveImage")
    assert flat.links[save.inputs[0].link or 0].origin_id == 5
    assert diagnostics == []


# --- the prompt document ---


def test_a_muted_source_is_left_out_like_the_browser_does():
    wf = Workflow.new()
    a, b, use = (wf.add_node(t, object_info=OI) for t in ("Src", "Src", "Use"))
    wf.connect(a.id, "IMAGE", use.id, "image")
    wf.connect(b.id, "IMAGE", use.id, "extra")
    b.mode = MODE_MUTE
    assert wf.to_api(OI)[str(use.id)]["inputs"] == {"image": [str(a.id), 0], "steps": 4}
    found = [f for f in validate(wf, OI) if f["code"] == "muted-input-source"]
    assert [(f["level"], f["input"]) for f in found] == [("warning", "extra")]
    a.mode = MODE_MUTE
    assert ("error", "image") in [(f["level"], f.get("input")) for f in validate(wf, OI)]


def test_primitive_value_gets_the_same_treatment_as_a_typed_one():
    wf = Workflow.new()
    prim = wf.add_node("PrimitiveNode")
    boxes = wf.add_node("Boxes", object_info=OI)
    wf.connect(prim.id, 0, boxes.id, "boxes", OI)
    prim.widgets_values = ["%date:yyyy%/x", "fixed"]
    sent = wf.to_api(OI)[str(boxes.id)]["inputs"]["boxes"]
    assert "%" not in sent and sent.endswith("/x")
    prim.widgets_values = [[1, 2], "fixed"]
    assert wf.to_api(OI)[str(boxes.id)]["inputs"]["boxes"] == {"__value__": [1, 2]}


def test_api_import_unwraps_list_values():
    wf = Workflow.from_api({"1": {"class_type": "Boxes", "inputs": {"boxes": {"__value__": [1, 2]}}}}, OI)
    assert wf.nodes[1].widgets_values == [[1, 2]]


def test_connect_refuses_an_output_index_the_node_lacks():
    wf = Workflow.new()
    a, use = wf.add_node("Src", object_info=OI), wf.add_node("Use", object_info=OI)
    for bad in (-1, 1):
        with pytest.raises(ValueError, match="has no output"):
            wf.connect(a.id, bad, use.id, "image")


# --- run status ---


def _failed(kind, **data):
    return {"outputs": {}, "status": {"status_str": "error", "completed": False, "messages": [
        ["execution_start", {"prompt_id": "p"}], [kind, {"prompt_id": "p", "node_id": "3", **data}],
    ]}}


async def test_an_interrupted_run_is_not_a_success(wired):  # noqa: F811
    client, _ = wired
    client.history = _failed("execution_interrupted", node_type="KSampler")
    result = await server.get_run_status("p")
    assert result["status"] == "error"
    assert result["error"]["message"] == "interrupted" and result["error"]["node_id"] == "3"


async def test_queue_position_follows_run_order_not_heap_order(wired):  # noqa: F811
    client, _ = wired
    client.queue = {"queue_running": [], "queue_pending": [[1, "a"], [9, "z"], [2, "b"]]}
    assert (await server.get_run_status("z"))["queue_position"] == 3
    assert (await server.manage_queue("status"))["pending"] == ["a", "b", "z"]


async def test_a_run_that_finishes_between_the_two_reads_is_not_unknown(wired):  # noqa: F811
    client, _ = wired
    answers = [{}, {"outputs": {}, "status": {"status_str": "success", "messages": []}}]

    async def get_history(prompt_id):
        return answers.pop(0)

    client.get_history = get_history
    assert (await server.get_run_status("p"))["status"] == "success"


def test_the_trailing_executing_event_does_not_hide_an_error():
    t = ProgressTracker(lambda cid: "")
    t.handle_event({"type": "execution_error", "data": {"prompt_id": "p", "exception_message": "boom"}})
    t.handle_event({"type": "executing", "data": {"prompt_id": "p", "node": None}})
    assert t.snapshot("p")["status"] == "error"


def test_3d_files_are_outputs():
    history = {"outputs": {"7": {"3d": [{"filename": "m.glb", "subfolder": "", "type": "output"}]}, "8": None}}
    assert [o["filename"] for o in ComfyClient._collect_outputs(history)] == ["m.glb"]


# --- queue actions ---


async def test_interrupt_names_the_prompt_it_stops(wired):  # noqa: F811
    client, _ = wired
    stopped = []

    async def interrupt(prompt_id):
        stopped.append(prompt_id)

    client.interrupt = interrupt
    client.queue = {"queue_running": [[0, "theirs"]], "queue_pending": []}
    result = await server.manage_queue("interrupt", prompt_ids=["mine"], confirm=True)
    assert "nothing to interrupt" in result["error"] and stopped == []
    await server.manage_queue("interrupt", confirm=True)
    assert stopped == ["theirs"]


@respx.mock
async def test_interrupt_sends_the_prompt_id():
    route = respx.post(f"{BASE}/interrupt").mock(return_value=httpx.Response(200))
    await ComfyClient(Config(comfyui_url=BASE)).interrupt("p1")
    assert json.loads(route.calls[0].request.content) == {"prompt_id": "p1"}


# --- losing ComfyUI mid-run ---


class _DropWS:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def recv(self):
        raise websockets.ConnectionClosedError(None, None)


async def test_a_dropped_event_stream_keeps_the_prompt_id(monkeypatch):
    client = ComfyClient(Config(comfyui_url=BASE))

    async def queue_prompt(*a, **k):
        return {"prompt_id": "p-1"}

    monkeypatch.setattr(client, "queue_prompt", queue_prompt)
    monkeypatch.setattr(websockets, "connect", lambda *a, **k: _DropWS())
    result = await client.run_and_wait({})
    assert result["status"] == "disconnected" and result["prompt_id"] == "p-1"


async def test_an_unreachable_event_stream_reads_as_comfyui_down():
    client = ComfyClient(Config(comfyui_url="http://127.0.0.1:1"))
    with pytest.raises(ComfyConnectionError, match="can't reach ComfyUI"):
        await client.run_and_wait({})


async def test_a_sweep_keeps_finished_cells_when_comfyui_goes_away(sweep_env):  # noqa: F811
    srv, client, _wf, _node, wf_id, out = sweep_env
    real = client.run_and_wait

    async def flaky(api, *a, **k):
        if client.apis:
            raise ComfyConnectionError("can't reach ComfyUI")
        return await real(api, *a, **k)

    client.run_and_wait = flaky
    result = await srv.run_workflow(
        wf_id, front=True, save_dir=str(out), sweep={"variants": _variants(), "seeds": [7, 8]}
    )
    body = result[0] if isinstance(result, list) else result
    assert [r["status"] for r in body["runs"]] == ["success", "error", "skipped", "skipped"]
    assert body["contact_sheet"]


async def test_a_failed_preview_fetch_does_not_lose_the_run(wired):  # noqa: F811
    client, wf_id = wired

    async def fetch_output(item):
        raise ComfyConnectionError("gone")

    client.fetch_output = fetch_output
    result = await server.run_workflow(wf_id)
    assert result["status"] == "success" and result["outputs"]


async def test_background_run_with_save_dir_leaves_the_seed_alone(wired, tmp_path, monkeypatch):  # noqa: F811
    _client, wf_id = wired
    monkeypatch.setattr(Workflow, "apply_seed_control", lambda *a: pytest.fail("seed rolled for a refused run"))
    result = await server.run_workflow(wf_id, wait=False, save_dir=str(tmp_path))
    assert result["status"] == "invalid" and "save_dir" in result["error"]


# --- small robustness ---


def test_url_credentials_stay_out_of_messages(monkeypatch):
    monkeypatch.setenv("COMFYUI_URL", "user:p@ss@host:8188/")
    config = Config()
    assert config.comfyui_url == "http://user:p@ss@host:8188"
    assert config.display_url == "http://host:8188"
    client = ComfyClient(Config(comfyui_url="https://user:secret@host:8188"))
    assert "secret" not in str(client._unreachable(OSError())) + str(client._http.base_url)
    assert client._http.auth is not None
    assert client._ws_url("c") == "wss://user:secret@host:8188/ws?clientId=c"


@respx.mock
async def test_a_registry_outage_counts_as_unavailable():
    respx.get(url__regex=".*").mock(return_value=httpx.Response(200, text="<html>login</html>"))
    with pytest.raises(RegistryUnavailableError):
        await RegistryClient(Config()).resolve_node_classes(["A"])
    respx.get(url__regex=".*").mock(return_value=httpx.Response(503))
    with pytest.raises(RegistryUnavailableError):
        await RegistryClient(Config()).search_packs("x")


def test_a_truncated_image_is_a_value_error():
    with pytest.raises(ValueError, match="not a decodable image"):
        downscale_image(_png_bytes(900, 900)[:-200], 100)


def test_learning_into_a_file_with_an_empty_data_key(tmp_path):
    path = knowledge.save_learning(tmp_path, "fam", {"a": 1}, "s")
    path.write_text("family: fam\ndata:\n", encoding="utf-8")
    knowledge.save_learning(tmp_path, "fam", {"a": 2}, "s")
    assert "a: 2" in path.read_text(encoding="utf-8")


async def test_searches_match_all_words_and_the_workflow_list_is_capped(wired):  # noqa: F811
    client, _ = wired
    names = [f"flux/{i} portrait.json" for i in range(100)] + ["wan/clip.JSON"]

    async def listed():
        return names

    client.list_userdata_workflows = listed
    result = await server.list_workflows()
    assert result["count"] == 101 and len(result["workflows"]) == server._MODEL_FILES_CAP and "hint" in result
    assert (await server.list_workflows("Portrait flux"))["count"] == 100
    assert (await server.list_workflows("clip"))["workflows"] == ["wan/clip"]
