"""0.25.28: how draftsman talks to ComfyUI - /api routes, runs known from the moment
they are sent, per-job cancel with the old route as fallback, restarts noticed, and a
deliberately blocked branch told apart from a failure."""

from __future__ import annotations

import asyncio
import json
import uuid

import httpx
import pytest
import respx

from comfy_draftsman import server
from comfy_draftsman.comfy import client as client_module
from comfy_draftsman.comfy.client import ComfyClient
from comfy_draftsman.comfy.progress import ProgressTracker
from comfy_draftsman.config import Config

BASE = "http://comfy.test"
API = {"3": {"class_type": "SaveImage", "inputs": {}}}


@pytest.fixture
def client():
    return ComfyClient(Config(comfyui_url=BASE))


@respx.mock
async def test_every_route_but_templates_goes_out_under_api(client):
    respx.route().mock(return_value=httpx.Response(200, json={}))
    await client.get_system_stats()
    await client.get_queue()
    await client.list_userdata_workflows()
    await client.get_template_workflow("x")
    assert [c.request.url.path for c in respx.calls] == [
        "/api/system_stats", "/api/queue", "/api/userdata", "/templates/x.json",
    ]


# --- a run is known from the moment it is sent -------------------------------


@respx.mock
async def test_the_prompt_id_is_known_before_the_request_goes_out(client):
    seen: list[str] = []

    def answer(request):
        sent = json.loads(request.content)["prompt_id"]
        assert seen == [sent] and str(uuid.UUID(sent)) == sent
        return httpx.Response(200, json={"prompt_id": sent})

    respx.post(f"{BASE}/api/prompt").mock(side_effect=answer)
    assert (await client.queue_prompt(API, on_queued=seen.append))["prompt_id"] == seen[0]
    assert len(seen) == 1


@respx.mock
async def test_an_id_the_server_chose_is_reported_too(client):
    respx.post(f"{BASE}/api/prompt").mock(return_value=httpx.Response(200, json={"prompt_id": "theirs"}))
    seen: list[str] = []
    await client.queue_prompt(API, on_queued=seen.append)
    assert seen[1:] == ["theirs"]


async def test_a_run_the_caller_gave_up_on_is_still_ours(monkeypatch):
    """run_workflow(wait=True) recorded its prompt when the run ended, so a cancelled
    call left the job in the queue looking like the user's own."""
    sent = asyncio.Event()

    class _Client:
        async def run_and_wait(self, api, on_queued=None, **_):
            on_queued("p1")
            sent.set()
            await asyncio.sleep(60)

        async def get_queue(self):
            return {"queue_running": [[0, "p1", {}]], "queue_pending": []}

    monkeypatch.setattr(server._State, "client", _Client())
    task = asyncio.create_task(server._client().run_and_wait(API, on_queued=server._on_queued("wf-1")))
    await sent.wait()
    assert (await server.manage_queue("status"))["draftsman_submitted"] == {"p1": "wf-1"}
    task.cancel()
    assert (await server.manage_queue("status"))["draftsman_submitted"] == {"p1": "wf-1"}


# --- cancel ------------------------------------------------------------------


@respx.mock
async def test_interrupt_cancels_the_job_and_says_when_it_was_done(client):
    respx.post(f"{BASE}/api/jobs/p1/cancel").mock(return_value=httpx.Response(200, json={"cancelled": True}))
    respx.post(f"{BASE}/api/jobs/p2/cancel").mock(return_value=httpx.Response(200, json={"cancelled": False}))
    assert await client.interrupt("p1") is True
    assert await client.interrupt("p2") is False


async def test_interrupting_one_of_two_running_jobs_touches_only_that_one(monkeypatch):
    """--max-concurrent-workflows: naming our own job must not ask about the other."""
    stopped: list[str] = []

    class _Client:
        async def get_queue(self):
            return {"queue_running": [[0, "ours", {}], [1, "theirs", {}]], "queue_pending": []}

        async def interrupt(self, prompt_id):
            stopped.append(prompt_id)
            return True

    monkeypatch.setattr(server._State, "client", _Client())
    server._record_submission("ours", "wf-1")
    assert (await server.manage_queue("interrupt", prompt_ids=["ours"]))["prompt_ids"] == ["ours"]
    assert stopped == ["ours"]


async def test_a_job_that_finished_first_is_not_reported_as_interrupted(monkeypatch):
    class _Client:
        async def get_queue(self):
            return {"queue_running": [[0, "ours", {}]], "queue_pending": []}

        async def interrupt(self, prompt_id):
            return False

    monkeypatch.setattr(server._State, "client", _Client())
    server._record_submission("ours", "wf-1")
    assert "finished" in (await server.manage_queue("interrupt"))["error"]


# --- restarts ----------------------------------------------------------------


@respx.mock
async def test_object_info_is_read_again_after_a_restart(client, monkeypatch):
    monkeypatch.setattr(client_module, "_BOOT_CHECK_S", 0.0)
    boot = {"server_boot_id": "one"}
    respx.get(f"{BASE}/api/features").mock(side_effect=lambda _r: httpx.Response(200, json=boot))
    route = respx.get(f"{BASE}/api/object_info").mock(return_value=httpx.Response(200, json={}))
    await client.get_object_info()
    await client.get_object_info()
    assert route.call_count == 1
    boot["server_boot_id"] = "two"
    await client.get_object_info()
    await client.get_object_info()
    assert route.call_count == 2


@respx.mock
async def test_a_restart_while_the_schemas_are_read_is_noticed(client, monkeypatch):
    monkeypatch.setattr(client_module, "_BOOT_CHECK_S", 0.0)
    boot = {"server_boot_id": "one"}
    respx.get(f"{BASE}/api/features").mock(side_effect=lambda _r: httpx.Response(200, json=boot))

    def schemas(_request):
        boot["server_boot_id"] = "two"  # gone again before anything else is asked
        return httpx.Response(200, json={"Old": {}} if route.call_count == 0 else {"New": {}})

    route = respx.get(f"{BASE}/api/object_info").mock(side_effect=schemas)
    assert await client.get_object_info() == {"Old": {}}
    assert await client.get_object_info() == {"New": {}}


@respx.mock
async def test_a_comfyui_without_a_boot_id_is_asked_once(client, monkeypatch):
    monkeypatch.setattr(client_module, "_BOOT_CHECK_S", 0.0)
    features = respx.get(f"{BASE}/api/features").mock(return_value=httpx.Response(200, json={"max_upload_size": 1}))
    info = respx.get(f"{BASE}/api/object_info").mock(return_value=httpx.Response(200, json={}))
    for _ in range(3):
        await client.get_object_info()
    assert (features.call_count, info.call_count) == (1, 1)


@respx.mock
async def test_comfyui_going_away_keeps_the_cached_object_info(client, monkeypatch):
    monkeypatch.setattr(client_module, "_BOOT_CHECK_S", 0.0)
    features = respx.get(f"{BASE}/api/features").mock(return_value=httpx.Response(200, json={"server_boot_id": "one"}))
    respx.get(f"{BASE}/api/object_info").mock(return_value=httpx.Response(200, json={"A": {}}))
    await client.get_object_info()
    features.mock(side_effect=httpx.ConnectError("gone"))
    assert await client.get_object_info() == {"A": {}}


# --- blocked branches and progress -------------------------------------------

_P = {"prompt_id": "p1"}
_BLOCK = {"type": "execution_error", "data": {
    **_P, "node_id": "2", "node_type": "SaveImage", "exception_type": "ExecutionBlocked",
    "exception_message": "Execution Blocked: nothing detected"}}
_ERROR = {"type": "execution_error", "data": {
    **_P, "node_id": "2", "node_type": "X", "exception_type": "RuntimeError", "exception_message": "boom"}}


class _WS:
    def __init__(self, events):
        self.events = iter(events)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def recv(self):
        return json.dumps(next(self.events))


async def _run(client, monkeypatch, events, status):
    async def queue(*_a, **_k):
        return dict(_P)

    async def history(_pid):
        return {"status": {"status_str": status, "messages": []}, "outputs": {}}

    monkeypatch.setattr(client_module.websockets, "connect", lambda *a, **k: _WS(events))
    monkeypatch.setattr(client, "queue_prompt", queue)
    monkeypatch.setattr(client, "get_history", history)
    return await client.run_and_wait(API, timeout=5)


async def test_a_blocked_branch_is_not_a_failed_run(client, monkeypatch):
    done = {"type": "executing", "data": {**_P, "node": None}}
    result = await _run(client, monkeypatch, [_BLOCK, done], "success")
    assert result["status"] == "success" and "error" not in result
    assert result["blocked_nodes"] == [{"node_id": "2", "node_type": "SaveImage", "message": "nothing detected"}]
    failed = await _run(client, monkeypatch, [_BLOCK, _ERROR], "error")
    assert failed["status"] == "error" and failed["error"]["message"] == "boom"


def test_the_tracker_keeps_going_past_a_blocked_branch():
    tracker = ProgressTracker(lambda _c: "ws://x")
    tracker.handle_event(_BLOCK)
    assert tracker.snapshot("p1")["status"] != "error"
    tracker.handle_event({"type": "execution_success", "data": _P})
    snap = tracker.snapshot("p1")
    assert snap["status"] == "finished" and snap["blocked_nodes"][0]["message"] == "nothing detected"


def test_a_v3_node_reports_steps():
    """V3 set_progress sends only progress_state."""
    tracker = ProgressTracker(lambda _c: "ws://x")

    def state(value, name="running", top=5):
        tracker.handle_event({"type": "progress_state", "data": {**_P, "nodes": {
            "1": {"value": 1, "max": 1, "state": "finished"},
            "4:2": {"value": value, "max": top, "state": name, "display_node_id": "4"}}}})
        return tracker.snapshot("p1")

    snap = state(2)
    assert (snap["node"], snap["step"], snap["total"], snap["percent"]) == ("4", 2, 5, 40.0)
    tracker.handle_event({"type": "executing", "data": {**_P, "node": "9"}})
    assert "step" not in tracker.snapshot("p1")  # the last node's steps
    assert "step" not in state(0, top=1)  # every node starts at 0 of 1


def test_blocked_nodes_come_with_an_explanation():
    result = {"blocked_nodes": [{"node_id": str(n)} for n in range(30)]}
    server._note_blocked(result)
    assert len(result["blocked_nodes"]) == 10 and "on purpose" in result["blocked_note"]


async def test_a_background_run_waits_for_the_progress_socket(monkeypatch):
    """Events sent before it connects are gone: a quick first job lost its blocked branch."""
    tracker = ProgressTracker(lambda _c: "ws://x")

    async def listen():
        await asyncio.sleep(0.05)
        tracker.connected = True

    monkeypatch.setattr(tracker, "_listen", listen)
    await tracker.ready()
    assert tracker.connected
    tracker.connected = False
    await tracker.ready(timeout=0.01)  # an unreachable socket never blocks the run
