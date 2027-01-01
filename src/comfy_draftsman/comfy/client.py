"""Async HTTP client for a local ComfyUI instance.

Endpoint shapes verified against ComfyUI 0.50.0 (December 2026), and the calls below
against 0.3.50, 0.6.0 and 0.27.0. Every route goes out under /api, which each ComfyUI
since 2024 serves; 0.50.0 deprecates the bare form. Two things are not under it: /ws
and the static /templates files.

- GET  /system_stats            -> {"system": {...}, "devices": [...]}
- GET  /object_info             -> {class_type: schema, ...}  (~2.5 MB; cached here)
- GET  /models                  -> [folder, ...]
- GET  /models/{folder}         -> [filename, ...]
- GET  /templates/index.json    -> [{"moduleName", "templates": [...]}, ...]
- GET  /templates/{name}.json   -> UI-format workflow JSON (schema 0.4)
- POST /prompt                  -> {"prompt_id", "number"} | 400 {"error", "node_errors"}
- GET  /history/{prompt_id}     -> {prompt_id: {...}}
- GET  /features                -> {"server_boot_id", ...}  (the id from 0.47.0)
- POST /jobs/{id}/cancel        -> {"cancelled": bool}  (0.26.0; before it, /interrupt)

Newer calls are tried and fall back on the answer. Nothing here compares versions.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any
from urllib.parse import quote

import httpx
import websockets

from ..config import Config
from .progress import blocked_node, execution_error

#: how often a cached object_info is checked against a ComfyUI restart
_BOOT_CHECK_S = 15.0


class ComfyValidationError(Exception):
    """ComfyUI rejected a prompt at validation time."""

    def __init__(self, error: dict[str, Any], node_errors: dict[str, Any]):
        self.error = error
        self.node_errors = node_errors
        message = error.get("message", "prompt validation failed")
        super().__init__(f"{message}; node_errors={list(node_errors)}")


class ComfyConnectionError(Exception):
    """Couldn't reach the ComfyUI instance at all - down, wrong URL, or blocked.

    Distinct from ComfyValidationError (reached it, prompt rejected): a raw httpx
    ConnectError/timeout is opaque to an agent, so we turn it into an actionable
    message naming the URL and the likely fixes."""


class ComfyClient:
    def __init__(self, config: Config):
        self._config = config
        # credentials in COMFYUI_URL go into the auth header, not into base_url: that
        # one ends up in error messages, and those go to the model
        self.base_url = config.display_url
        url = httpx.URL(config.comfyui_url)
        self.client_id = uuid.uuid4().hex
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            auth=(url.username, url.password) if url.username else None,
            timeout=config.request_timeout,
        )
        self._object_info: dict[str, Any] | None = None
        self.object_info_at = float("-inf")  # time.monotonic() of the last full read
        self._boot_id: str | None = None  # the ComfyUI start that object_info came from
        self._boot_checked = float("-inf")

    async def close(self) -> None:
        await self._http.aclose()

    async def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Issue a request, converting a failure-to-connect into a clear error.

        Only transport-level failures (can't connect, DNS, connect timeout) become
        ComfyConnectionError; an HTTP response - even a 4xx/5xx - is returned for
        the caller's own raise_for_status/status handling."""
        if not path.startswith(("/api/", "/templates/")):
            path = f"/api{path}"
        try:
            return await self._http.request(method, path, **kwargs)
        except httpx.RequestError as e:
            raise self._unreachable(e) from e

    def _unreachable(self, e: Exception) -> ComfyConnectionError:
        return ComfyConnectionError(
            f"can't reach ComfyUI at {self.base_url}: {type(e).__name__}. "
            "Is ComfyUI running and is COMFYUI_URL correct? A remote instance "
            "must be started with --listen and reachable from this host."
        )

    async def _get_json(self, path: str) -> Any:
        response = await self._send("GET", path)
        response.raise_for_status()
        return response.json()

    async def get_system_stats(self) -> dict[str, Any]:
        return await self._get_json("/system_stats")

    async def _server_boot(self) -> str | None:
        """The id ComfyUI gives each start; None when it has none or can't say."""
        self._boot_checked = time.monotonic()
        try:
            response = await self._send("GET", "/features", timeout=5.0)
            body = response.json() if response.status_code == 200 else None
        except (ComfyConnectionError, ValueError):
            return None
        return body.get("server_boot_id") if isinstance(body, dict) else None

    async def get_object_info(self, refresh: bool = False) -> dict[str, Any]:
        boot = None
        if (
            self._object_info is not None and not refresh
            and self._boot_id and time.monotonic() - self._boot_checked >= _BOOT_CHECK_S
        ):
            # a restart is when packs are added and updated: the cache is then wrong
            boot = await self._server_boot()
            refresh = boot is not None and boot != self._boot_id
        if self._object_info is None or refresh:
            # the id before the schemas: a restart between the two then shows at the next check
            boot = boot or await self._server_boot()
            self._object_info = await self._get_json("/object_info")
            self.object_info_at = time.monotonic()
            self._boot_id = boot
        return self._object_info

    async def get_node_schemas(self, class_types: list[str]) -> dict[str, Any]:
        """Fresh schemas for just these classes (/object_info/<class>), patched
        into the cache: combo choices list model files, which change between
        calls, and a full refresh is multi-MB. Unknown classes are absent."""
        info = await self.get_object_info()
        for name in dict.fromkeys(class_types):
            fresh = await self._get_json(f"/object_info/{quote(name, safe='')}")
            if name in fresh:
                info[name] = fresh[name]
        return info

    async def list_model_folders(self) -> list[str]:
        return await self._get_json("/models")

    async def list_model_paths(self) -> list[str]:
        """Every folder ComfyUI reads models from, as paths on ITS machine."""
        kinds = await self._get_json("/experiment/models")
        return list(dict.fromkeys(str(p) for kind in kinds for p in kind.get("folders") or []))

    async def list_models(self, folder: str) -> list[str]:
        return await self._get_json(f"/models/{quote(folder, safe='')}")

    async def get_model_metadata(self, folder: str, filename: str) -> dict[str, Any]:
        """Embedded safetensors __metadata__ via /view_metadata. ComfyUI 404s
        for missing files, non-.safetensors, and headers without metadata."""
        clean = filename.replace("\\", "/")
        if clean.startswith("/") or ".." in clean.split("/"):
            raise ValueError(f"invalid filename: {filename!r}")
        response = await self._send(
            "GET", f"/view_metadata/{quote(folder, safe='')}", params={"filename": filename}
        )
        if response.status_code == 404:
            raise FileNotFoundError(filename)
        response.raise_for_status()
        return response.json()

    async def get_template_index(self) -> list[dict[str, Any]]:
        return await self._get_json("/templates/index.json")

    async def get_template_workflow(self, name: str) -> dict[str, Any]:
        clean = name.replace("\\", "/")
        if clean.startswith("/") or ".." in clean.split("/"):
            raise ValueError(f"invalid template name: {name!r}")
        return await self._get_json(f"/templates/{quote(name)}.json")

    async def queue_prompt(
        self,
        api_prompt: dict[str, Any],
        extra_data: dict[str, Any] | None = None,
        client_id: str | None = None,
        front: bool = False,
        on_queued: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """``on_queued`` gets the prompt id before the request goes out, so a caller that
        is cancelled at any later moment still knows which job it left running. It is
        called again if ComfyUI answers with an id of its own."""
        prompt_id = str(uuid.uuid4())  # ComfyUI takes only the hyphenated form
        # client_id override: non-blocking runs queue under the ProgressTracker's
        # id so ITS socket receives the per-prompt events (ComfyUI routes them
        # to the queuing client's socket only).
        payload: dict[str, Any] = {
            "prompt": api_prompt, "client_id": client_id or self.client_id, "prompt_id": prompt_id,
        }
        if front:
            # run next after the current job finishes; pending jobs stay queued
            payload["front"] = True
        if extra_data:
            payload["extra_data"] = extra_data
        if on_queued:
            on_queued(prompt_id)
        response = await self._send("POST", "/prompt", json=payload)
        if response.status_code == 400:
            try:
                body = response.json()
            except ValueError:  # a proxy or old build answering 400 in plain text
                body = {"error": {"message": response.text[:500]}}
            raise ComfyValidationError(body.get("error", {}), body.get("node_errors", {}))
        response.raise_for_status()
        queued = response.json()
        if on_queued and queued.get("prompt_id") not in (None, prompt_id):
            on_queued(queued["prompt_id"])
        return queued

    async def get_history(self, prompt_id: str) -> dict[str, Any]:
        history = await self._get_json(f"/history/{quote(prompt_id, safe='')}")
        return history.get(prompt_id, {})

    async def get_queue(self) -> dict[str, Any]:
        return await self._get_json("/queue")

    async def interrupt(self, prompt_id: str) -> bool:
        """Stop this prompt and no other. False when it had already finished."""
        response = await self._send("POST", f"/jobs/{quote(prompt_id, safe='')}/cancel")
        if response.status_code in (404, 405):
            # before 0.26.0. It ignores the call when another job has started since
            # (a very old ComfyUI ignores the id instead)
            response = await self._send("POST", "/interrupt", json={"prompt_id": prompt_id})
            response.raise_for_status()
            return True
        response.raise_for_status()
        return bool(response.json().get("cancelled", True))

    async def clear_queue(self) -> None:
        response = await self._send("POST", "/queue", json={"clear": True})
        response.raise_for_status()

    async def delete_queue_items(self, prompt_ids: list[str]) -> None:
        response = await self._send("POST", "/queue", json={"delete": prompt_ids})
        response.raise_for_status()

    async def free(self, unload_models: bool = False, free_memory: bool = True) -> None:
        response = await self._send(
            "POST", "/free", json={"unload_models": unload_models, "free_memory": free_memory}
        )
        response.raise_for_status()

    async def upload_image(
        self,
        data: bytes,
        name: str,
        subfolder: str = "",
        overwrite: bool = False,
        image_type: str = "input",
    ) -> dict[str, Any]:
        """POST /upload/image -> {"name", "subfolder", "type"}."""
        form: dict[str, str] = {"type": image_type, "overwrite": "true" if overwrite else "false"}
        if subfolder:
            form["subfolder"] = subfolder
        response = await self._send(
            "POST", "/upload/image", files={"image": (name, data)}, data=form
        )
        response.raise_for_status()
        return response.json()

    async def upload_mask(
        self,
        data: bytes,
        name: str,
        original_ref: dict[str, Any],
        subfolder: str = "",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """POST /upload/mask; original_ref names the image the mask belongs to."""
        form: dict[str, str] = {
            "type": "input",
            "overwrite": "true" if overwrite else "false",
            "original_ref": json.dumps(original_ref),
        }
        if subfolder:
            form["subfolder"] = subfolder
        response = await self._send(
            "POST", "/upload/mask", files={"image": (name, data)}, data=form
        )
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _workflow_userdata_path(name: str) -> str:
        """Relative userdata path for a workflow browser file, refusing traversal."""
        clean = name.replace("\\", "/").strip("/")
        if not clean or ".." in clean.split("/"):
            raise ValueError(f"invalid workflow name: {name!r}")
        filename = clean if clean.lower().endswith(".json") else f"{clean}.json"
        return f"workflows/{filename}"

    async def list_userdata_workflows(self) -> list[str]:
        """Workflow files in ComfyUI's workflow browser (userdata), incl. subdirs."""
        response = await self._send(
            "GET", "/api/userdata", params={"dir": "workflows", "recurse": "true", "split": "false"}
        )
        if response.status_code == 404:  # no workflows dir yet on a fresh instance
            return []
        response.raise_for_status()
        # the frontend's browser lists .json only; a stray notes file is no workflow
        return [p.replace("\\", "/") for p in response.json() if p.lower().endswith(".json")]

    async def list_userdata_workflow_info(self) -> list[dict[str, Any]]:
        """Like list_userdata_workflows, as {path, modified, size} (modified in ms
        since the epoch; 0 when an older ComfyUI answers names only)."""
        response = await self._send(
            "GET",
            "/api/userdata",
            params={"dir": "workflows", "recurse": "true", "split": "false", "full_info": "true"},
        )
        if response.status_code == 404:
            return []
        response.raise_for_status()
        entries: list[dict[str, Any]] = [
            {"path": e.replace("\\", "/"), "modified": 0, "size": 0} if isinstance(e, str)
            else {"path": str(e.get("path", "")).replace("\\", "/"),
                  "modified": e.get("modified") or 0, "size": e.get("size") or 0}
            for e in response.json()
        ]
        return [e for e in entries if e["path"].lower().endswith(".json")]

    async def get_userdata_workflow(self, name: str) -> dict[str, Any]:
        """Load one workflow browser file by name (with or without .json).

        Raises FileNotFoundError if it doesn't exist, ValueError on a name that
        would escape the workflows directory.
        """
        path = self._workflow_userdata_path(name)
        response = await self._send("GET", f"/api/userdata/{quote(path, safe='')}")
        if response.status_code == 404:
            raise FileNotFoundError(name)
        response.raise_for_status()
        return response.json()

    async def save_userdata_workflow(
        self, name: str, document: dict[str, Any], overwrite: bool = False
    ) -> str:
        """Save a UI-format workflow into ComfyUI's workflow browser (userdata API).

        With overwrite=False (default) ComfyUI answers 409 if the file exists,
        surfaced here as FileExistsError so callers can pick another name.
        """
        path = self._workflow_userdata_path(name)
        filename = path.removeprefix("workflows/")
        response = await self._send(
            "POST",
            f"/api/userdata/{quote(path, safe='')}",
            params={"overwrite": "true" if overwrite else "false"},
            json=document,
        )
        if response.status_code == 409:
            raise FileExistsError(filename)
        response.raise_for_status()
        return filename

    #: output keys holding {filename, subfolder, type} FILE refs - the only ones
    #: /view can fetch and _relocate_outputs can move.
    FILE_OUTPUT_KEYS = ("images", "gifs", "videos", "audio", "3d")

    #: non-file keys that carry no information for the caller: `animated` is a
    #: per-image bool list the frontend uses to pick a player.
    _DATA_KEYS_IGNORED = frozenset({"animated"})

    # A node can return anything JSON-serializable, and some return a lot (an
    # entire generated prompt, a batch's worth of paths). These are explicitly
    # requested run results rather than a recurring summary, so the budget is
    # generous - but it is still a budget.
    _DATA_VALUE_CHARS = 1200
    _DATA_TOTAL_CHARS = 5000

    @staticmethod
    def _elapsed_s(history: dict[str, Any]) -> float | None:
        """Seconds from execution_start to the terminal message in a /history
        entry's status.messages (timestamps are ms). None if either is missing -
        e.g. a fully cached run has no execution_start."""
        start = end = None
        for message in (history.get("status") or {}).get("messages") or []:
            if not (isinstance(message, list | tuple) and len(message) == 2 and isinstance(message[1], dict)):
                continue
            kind, data = message
            stamp = data.get("timestamp")
            if not isinstance(stamp, int | float):
                continue
            if kind == "execution_start":
                start = stamp
            elif kind in ("execution_success", "execution_error", "execution_interrupted"):
                end = stamp
        if start is None or end is None or end < start:
            return None
        return round((end - start) / 1000, 1)

    @staticmethod
    def _sampling_s(ticks: dict[str, list[tuple[float, int, int]]], api_prompt: dict[str, Any]) -> float | None:
        """Sampler time per run: seconds per step between the first and last
        progress tick, times the step count. Models load before step 1, so this
        leaves out loads and swaps that elapsed_s includes (a front-queued run
        between someone else's jobs reloads its models every time)."""
        total = None
        for node, seq in ticks.items():
            kind = str(api_prompt.get(node, {}).get("class_type", "")).lower()
            if "sampler" not in kind and "detailer" not in kind:
                continue
            # a detailer samples once per face: the step counter restarts per pass
            passes: list[list[tuple[float, int, int]]] = []
            for tick in seq:
                if not passes or tick[1] <= passes[-1][-1][1]:
                    passes.append([])
                passes[-1].append(tick)
            for run in passes:
                (t0, v0, _), (t1, v1, steps) = run[0], run[-1]
                if v1 > v0 and steps:
                    total = (total or 0.0) + (t1 - t0) / (v1 - v0) * steps
        return None if total is None else round(total, 1)

    @staticmethod
    def _node_seconds(
        starts: list[tuple[float, str]], end: float, api_prompt: dict[str, Any], top: int = 5
    ) -> dict[str, float]:
        """Slowest nodes of this run, from the ws 'executing' start times: each
        node runs until the next one starts. Unaffected by other queued jobs."""
        spans: dict[str, float] = {}
        for (t0, nid), (t1, _) in itertools.pairwise([*starts, (end, "")]):
            label = f"#{nid} {api_prompt.get(nid, {}).get('class_type', '?')}"
            spans[label] = spans.get(label, 0.0) + t1 - t0
        slow = sorted(spans.items(), key=lambda kv: -kv[1])[:top]
        return {k: round(v, 1) for k, v in slow if v >= 0.1}

    @staticmethod
    def _collect_outputs(history: dict[str, Any]) -> list[dict[str, Any]]:
        """FILE outputs only, flattened to relocatable {filename, subfolder, type}
        refs. Non-file return values go through _collect_data_outputs."""
        outputs: list[dict[str, Any]] = []
        for node_id, node_output in (history.get("outputs") or {}).items():
            if not isinstance(node_output, dict):
                continue
            for key in ComfyClient.FILE_OUTPUT_KEYS:
                for item in node_output.get(key) or []:
                    if isinstance(item, dict):
                        outputs.append({**item, "node_id": node_id, "kind": key})
        return outputs

    @staticmethod
    def _is_file_refs(value: Any) -> bool:
        """Image refs under a pack's own key (rgthree Image Comparer's
        a_images/b_images temp previews): files, not generated data."""
        return (isinstance(value, list) and bool(value)
                and all(isinstance(v, dict) and "filename" in v and "type" in v for v in value))

    @classmethod
    def _collect_data_outputs(
        cls, history: dict[str, Any], node_id: str | None = None, budget: int | None = None
    ) -> dict[str, Any]:
        """Every NON-file value an output node returned, keyed by node id.

        Output nodes are free to return anything in their `ui` dict, and plenty
        do: ShowText-style nodes return `text`, and save nodes commonly return the
        paths they wrote (`filenames`, `path`, `saved_count`). Harvesting only the
        four file keys meant those results were silently dropped - a workflow whose
        product was a generated string, or whose save node reported where it wrote,
        looked like it produced nothing at all.

        Values are truncated per item and the whole payload is budgeted; a `note`
        records anything cut so a short value is never mistaken for the full one.

        ``node_id`` + ``budget`` is the escape hatch for one node's full text:
        only that node, each value and the total capped at ``budget`` chars.
        """
        collected: dict[str, Any] = {}
        used = 0
        truncated: list[str] = []
        value_chars = budget or cls._DATA_VALUE_CHARS
        total_chars = budget + 1 if budget else cls._DATA_TOTAL_CHARS  # +1: the "…" marker
        for out_id, node_output in (history.get("outputs") or {}).items():
            if not isinstance(node_output, dict) or (node_id is not None and str(out_id) != str(node_id)):
                continue
            for key, value in node_output.items():
                if key in cls.FILE_OUTPUT_KEYS or key in cls._DATA_KEYS_IGNORED or cls._is_file_refs(value):
                    continue
                # ShowText/PreviewAny {"text": [s]}: the list only wraps it. Other keys
                # keep their lists - a one-item `filenames` is still a list of files
                if key == "text" and isinstance(value, list) and len(value) == 1 and isinstance(value[0], str):
                    value = value[0]
                    if len(value) <= value_chars and value.lstrip()[:1] in ("{", "["):
                        # an LLM's JSON answer reads as JSON, not as an escaped string
                        with contextlib.suppress(ValueError):
                            value = json.loads(value)
                rendered = value if isinstance(value, str) else json.dumps(value, default=str)
                # over-long values degrade to a clipped STRING; anything within
                # budget keeps its original shape (list/dict/number)
                kept: Any = value
                if len(rendered) > value_chars:
                    kept = rendered[: value_chars] + "…"
                    truncated.append(f"{out_id}.{key}")
                cost = len(kept) if isinstance(kept, str) else len(rendered)
                if used + cost > total_chars:
                    truncated.append(f"{out_id}.{key} (omitted)")
                    continue
                used += cost
                collected.setdefault(str(out_id), {})[key] = kept
        if truncated:
            collected["note"] = (
                "clipped to keep the response bounded: " + ", ".join(truncated[:10])
            )
        return collected

    def _ws_url(self, client_id: str | None = None) -> str:
        scheme, host = self._config.comfyui_url.split("://", 1)
        ws = "wss" if scheme == "https" else "ws"
        return f"{ws}://{host}/ws?clientId={client_id or self.client_id}"

    @contextlib.asynccontextmanager
    async def _event_stream(self, client_id: str) -> AsyncIterator[Any]:
        """The /ws socket, with a failure to connect reported like any other request."""
        connection = websockets.connect(self._ws_url(client_id), max_size=32 * 1024 * 1024)
        try:
            ws = await connection.__aenter__()
        except (OSError, websockets.WebSocketException) as e:
            raise self._unreachable(e) from e
        try:
            yield ws
        finally:
            await connection.__aexit__(None, None, None)

    async def run_and_wait(
        self,
        api_prompt: dict[str, Any],
        timeout: float = 600.0,
        extra_data: dict[str, Any] | None = None,
        front: bool = False,
        on_queued: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Queue a prompt and wait for completion via the /ws event stream.

        Returns {"status", "prompt_id", "outputs" (image/video/audio files from
        history), "error"?, "blocked_nodes"?}. ``on_queued``: see queue_prompt.
        """
        # a fresh clientId per run: ComfyUI's handler for a closing socket pops its
        # sid, so a back-to-back reconnect under the same id loses every event
        sid = uuid.uuid4().hex
        async with self._event_stream(sid) as ws:
            queued = await self.queue_prompt(
                api_prompt, extra_data=extra_data, front=front, client_id=sid, on_queued=on_queued
            )
            prompt_id = queued["prompt_id"]
            # ComfyUI accepts a prompt (HTTP 200 + prompt_id) yet still returns
            # node_errors for nodes it rejected at validation, executing only the
            # rest of the graph. Capture them so a partial run isn't reported as a
            # clean success with mysteriously-empty outputs.
            partial_node_errors = queued.get("node_errors") or {}
            error: dict[str, Any] | None = None
            blocked: list[dict[str, Any]] = []
            timed_out = False
            ticks: dict[str, list[tuple[float, int, int]]] = {}  # node -> (time, step, steps)
            starts: list[tuple[float, str]] = []  # (time, node id) per 'executing' event
            try:
                async with asyncio.timeout(timeout):
                    while True:
                        frame = await ws.recv()
                        if isinstance(frame, bytes):
                            continue
                        event = json.loads(frame)
                        data = event.get("data", {})
                        if data.get("prompt_id") not in (None, prompt_id):
                            continue
                        kind = event.get("type")
                        if kind == "executing" and data.get("node") is not None:
                            starts.append((time.monotonic(), str(data["node"])))
                        if kind == "progress" and isinstance(data.get("value"), int):
                            ticks.setdefault(str(data.get("node")), []).append(
                                (time.monotonic(), data["value"], data.get("max") or 0)
                            )
                        if kind == "execution_error":
                            if (stop := blocked_node(data)) is not None:
                                blocked.append(stop)  # the rest of the graph still runs
                                continue
                            error = data
                            break
                        if kind == "execution_interrupted":
                            error = {"exception_message": "interrupted"}
                            break
                        finished = kind == "execution_success" or (
                            kind == "executing" and data.get("node") is None
                        )
                        if finished and data.get("prompt_id") == prompt_id:
                            break
            except TimeoutError:
                timed_out = True
            except websockets.ConnectionClosed:
                return {
                    "status": "disconnected",
                    "prompt_id": prompt_id,
                    "hint": "ComfyUI closed the event stream while the job was queued or "
                            "running. If ComfyUI is still up the job goes on: poll "
                            "get_run_status(prompt_id=...). If it restarted or crashed, the "
                            "job is gone - check its console before running again.",
                }
            finished_at = time.monotonic()
            if timed_out:
                return {
                    "status": "timeout",
                    "prompt_id": prompt_id,
                    "hint": "wait=True timed out before the ComfyUI job finished, but the "
                            "job is still running. Poll get_run_status(prompt_id=...) and "
                            "call save_output once it reports success.",
                }
        # /history can lag the execution_success event by a beat; on a clean run
        # with no outputs yet, re-poll briefly before trusting an empty list.
        outputs: list[dict[str, Any]] = []
        data_outputs: dict[str, Any] = {}
        for attempt in range(5):
            history = await self.get_history(prompt_id)
            outputs = self._collect_outputs(history)
            data_outputs = self._collect_data_outputs(history)
            if (
                outputs
                or data_outputs
                or error
                or (history.get("status") or {}).get("completed") is False
            ):
                break
            if attempt < 4:
                await asyncio.sleep(0.2 * (attempt + 1))
        result: dict[str, Any] = {
            "status": "error" if error else "success",
            "prompt_id": prompt_id,
            "outputs": outputs,
        }
        if (elapsed := self._elapsed_s(history)) is not None:
            result["elapsed_s"] = elapsed
        if (sampling := self._sampling_s(ticks, api_prompt)) is not None:
            result["sampling_s"] = sampling
        if node_s := self._node_seconds(starts, finished_at, api_prompt):
            result["node_s"] = node_s
        cached = [
            str(node)
            for message in (history.get("status") or {}).get("messages") or []
            if isinstance(message, list | tuple) and len(message) == 2
            and message[0] == "execution_cached" and isinstance(message[1], dict)
            for node in message[1].get("nodes") or []
        ]
        if cached:
            result["cached_nodes"] = cached  # popped by the server; see _sampling_cached
        if starts:
            result["ran_nodes"] = sorted({nid for _, nid in starts})  # popped by the server sweep
        if data_outputs:
            # non-file return values (generated text, written paths, counts) -
            # omitted entirely when empty so the common case costs nothing
            result["data_outputs"] = data_outputs
        if blocked:
            result["blocked_nodes"] = blocked
        if error:
            result["error"] = execution_error(error)
        if partial_node_errors:
            result["node_errors"] = partial_node_errors
        return result

    async def fetch_output(self, item: dict[str, Any]) -> bytes:
        response = await self._send("GET", "/view", params={
            "filename": item.get("filename", ""),
            "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output"),
        })
        response.raise_for_status()
        return response.content
