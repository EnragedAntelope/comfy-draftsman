"""Internal workflow graph model with dual serialization.

Parses ComfyUI UI-format workflows (schema 0.4, which the frontend and every
bundled template still emit), edits them as a typed graph, and serializes to:

- UI format 0.4 (``to_ui``): positions, sizes, titles, colors, groups, notes -
  what gets saved and opened in the editor
- API format (``to_api``): the {id: {class_type, inputs}} prompt document that
  POST /prompt executes

Frontend-only virtual nodes (Note, MarkdownNote, PrimitiveNode, Reroute) exist
in the UI graph but are resolved away during API serialization.
"""

from __future__ import annotations

import json
import random
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from . import widgets as w

VIRTUAL_TYPES = {"Note", "MarkdownNote", "PrimitiveNode", "Reroute"}

# Display-only nodes a frontend pack draws; the backend never registers them.
FRONTEND_ONLY_TYPES = {
    "Label (rgthree)", "Bookmark (rgthree)",
    "Fast Groups Bypasser (rgthree)", "Fast Groups Muter (rgthree)",
}


def is_frontend_only(node: Any, object_info: dict[str, Any]) -> bool:
    """A known display-only pack node (rgthree Label): the frontend never sends
    it to /prompt, so it can't break a run. Any other unknown type still is a
    missing node, slotless or not."""
    return (node.type in FRONTEND_ONLY_TYPES and node.type not in object_info
            and not node.inputs and not node.outputs)


PRIMITIVE_TYPE = "PrimitiveNode"
REROUTE_TYPE = "Reroute"

# Slot types that accept anything: litegraph's own wildcard plus the spellings
# custom packs use for the same idea.
_WILDCARD_SLOT_TYPES = {"*", "", "ANY", "ANYTYPE", "?"}

# ComfyUI's V3 io system declares a handful of META types that are markers for
# the frontend, never a concrete socket type a value can be. `COMFY_MATCHTYPE_V3`
# is the one that reaches `types_compatible`: the backend's own
# `comfy_execution.validation.validate_node_input` short-circuits True whenever
# either side is a MatchType ("validation for this is handled by the frontend"),
# because a match-type node adopts whatever it is wired to. Core nodes use it -
# `ComfySwitchNode` (If/Else Switch) is MatchType in and MatchType out.
MATCH_TYPE = "COMFY_MATCHTYPE_V3"



def types_compatible(out_type: str | None, in_type: str | None) -> bool:
    """Whether an output slot may feed an input slot.

    Mirrors ComfyUI's executor (a mismatch answers ``return_type_mismatch``) and
    litegraph's case-insensitive comparison, with the wildcards above and the
    comma-joined union types a few packs declare ("IMAGE,LATENT" - which is also
    how a V3 ``MultiType`` input serializes).

    **COMBO is not a wildcard.** Wiring a STRING into a converted combo widget
    used to pass every local check and then be rejected by the live server, which
    queues the prompt anyway and executes only the rest of the graph - a silent
    partial render. A combo input does accept a COMBO-typed producer (the
    frontend's PrimitiveNode adopts exactly that type when it mirrors a combo).

    **MatchType IS a wildcard**, exactly as the backend treats it - see
    ``MATCH_TYPE``. Treating it as a concrete type refused every wire into or out
    of a core ``ComfySwitchNode``, which made any workflow containing one
    unrunnable *and* unsavable through draftsman (validate's link-type-mismatch
    is a blocking error), with no way to force past it from a template.
    """
    out = str(out_type or "").strip().upper()
    inp = str(in_type or "").strip().upper()
    if out in _WILDCARD_SLOT_TYPES or inp in _WILDCARD_SLOT_TYPES:
        return True
    if MATCH_TYPE in (out, inp):
        return True
    if out == inp:
        return True
    if "," in out or "," in inp:
        return bool(
            {p.strip() for p in out.split(",") if p.strip()}
            & {p.strip() for p in inp.split(",") if p.strip()}
        )
    return False


def _lg_valid(a: str | None, b: str | None) -> bool:
    """litegraph's ``isValidConnection`` exactly: '' / '*' are wildcards, the
    rest compares lowercase, and comma unions match on any pair. Deliberately
    NOT ``types_compatible`` - that one carries COMBO/MatchType rules the
    frontend's bypass resolution does not have."""
    a = "" if a in (None, "*") else str(a)
    b = "" if b in (None, "*") else str(b)
    if not a or not b or a == b:
        return True
    a, b = a.lower(), b.lower()
    if "," not in a and "," not in b:
        return a == b
    return any(_lg_valid(x, y) for x in a.split(",") for y in b.split(","))


def _bypass_input_index(node: Any, slot: int, want: str | None) -> int:
    """Which input a bypassed node forwards for output ``slot`` when the
    consumer wants type ``want`` - the frontend's ``_getBypassSlotIndex``.
    Same-index input first (if type-compatible), then the first input whose
    type EQUALS ``want``, then the first compatible one; -1 when none fits.
    Linked-ness is never consulted, so the chosen input may be unlinked."""
    inputs = node.inputs
    if want in (None, "*", ""):
        return slot if len(inputs) > slot else 0
    out_type = node.outputs[slot].type if slot < len(node.outputs) else "*"
    if slot < len(inputs) and _lg_valid(inputs[slot].type, out_type) and _lg_valid(
        inputs[slot].type, want
    ):
        return slot
    for i, inp in enumerate(inputs):
        if inp.type == want:
            return i
    for i, inp in enumerate(inputs):
        if _lg_valid(inp.type, out_type) and _lg_valid(inp.type, want):
            return i
    return -1


# %date% / %date:FORMAT% tokens are substituted by the frontend
# (Comfy.SaveImageExtraOutput) before it submits; the backend /prompt endpoint never
# processes them, so a headless run would pass the literal token (illegal ':' on
# Windows) to the filesystem. Mirror it at API-serialization time, for this one widget
# only: anywhere else the browser sends the token as typed, for the node to handle.
# .NET-style tokens, longest-first so 'yyyy' beats 'yy'.
_FILENAME_WIDGET = "filename_prefix"
_DATE_TOKEN_RE = re.compile(r"%date(?::([^%]*))?%")
_DATE_TOKEN_MAP = (
    ("yyyy", "%Y"), ("yy", "%y"), ("MM", "%m"), ("dd", "%d"),
    ("hh", "%H"), ("mm", "%M"), ("ss", "%S"),
)


def _substitute_filename_tokens(value: str, now: datetime) -> str:
    """Replace %date%/%date:FORMAT% tokens in a string with the current time.
    Non-token strings are returned unchanged."""
    if "%date" not in value:
        return value

    def _replace(match: re.Match[str]) -> str:
        fmt = match.group(1) or "yyyy-MM-dd"
        for token, directive in _DATE_TOKEN_MAP:
            fmt = fmt.replace(token, now.strftime(directive))
        return fmt

    return _DATE_TOKEN_RE.sub(_replace, value)

# UI-only annotation nodes: never in object_info, single 'text' widget
NOTE_TYPES = {"Note", "MarkdownNote"}

# taught in set_widget errors rather than the edit_workflow docstring, which
# is re-sent on every request
_INDEX_HINT = (
    'Set it by position: {{"op": "set_widget", "node_id": {node_id}, "index": i, '
    '"value": ...}} - inspect_workflow lists widgets_values in order.'
)

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)

MODE_NORMAL = 0
MODE_MUTE = 2
MODE_BYPASS = 4


#: What the user set in the editor and draftsman has no use for, carried through a
#: round trip: a renamed slot, a node shown boxed or with its advanced widgets open.
#: An allowlist on purpose: `widgets_values_named` must NOT survive an edit, since
#: the browser can prefer it over the widgets_values draftsman just changed.
_SLOT_KEYS = ("label", "shape", "dir", "color_on", "color_off")
_NODE_KEYS = ("shape", "boxcolor", "showAdvanced")


def _kept(raw: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: raw[k] for k in keys if raw.get(k) is not None}


def _definition_links(links: list[Any], previous: list[Any]) -> list[Any]:
    """Links as a subgraph DEFINITION stores them: objects. The browser reads the
    array form only in a version 0.4 root graph; inside a definition it leaves every
    link without an id, so the subgraph opens unwired. ``previous`` supplies what an
    array can't hold (the reroute a link runs through)."""
    old = {ln["id"]: ln for ln in previous if isinstance(ln, dict) and "id" in ln}
    names = ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")
    return [
        {**old.get(ln[0], {}), **dict(zip(names, ln, strict=False))}
        if isinstance(ln, list | tuple) and ln else ln
        for ln in links
    ]


@dataclass
class InputSlot:
    name: str
    type: str
    link: int | None = None
    widget_name: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # see _SLOT_KEYS


@dataclass
class OutputSlot:
    name: str
    type: str
    links: list[int] = field(default_factory=list)
    slot_index: int | None = None
    # A PrimitiveNode's output records which widget it mirrors
    # ({"widget": {"name": "steps"}}). Dropping it on import silently degraded
    # every round-trip of a workflow using primitives - including the bundled
    # SDXL template, whose primitives drive steps/end_at_step/text.
    widget_name: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # see _SLOT_KEYS


@dataclass
class Link:
    id: int
    origin_id: int
    origin_slot: int
    target_id: int
    target_slot: int
    type: str


@dataclass
class Group:
    id: int
    title: str
    bounding: list[float]
    color: str = "#3f789e"
    font_size: int = 24
    flags: dict[str, Any] = field(default_factory=dict)


@dataclass
class Node:
    id: int
    type: str
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0])
    size: list[float] = field(default_factory=lambda: [270.0, 100.0])
    title: str | None = None
    color: str | None = None
    bgcolor: str | None = None
    mode: int = MODE_NORMAL
    order: int = 0
    flags: dict[str, Any] = field(default_factory=dict)
    properties: dict[str, Any] = field(default_factory=dict)
    widgets_values: Any = field(default_factory=list)
    inputs: list[InputSlot] = field(default_factory=list)
    outputs: list[OutputSlot] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)  # see _NODE_KEYS

    def input_by_name(self, name: str) -> InputSlot | None:
        for slot in self.inputs:
            if slot.name == name:
                return slot
        return None

    def output_by_name(self, name: str) -> OutputSlot | None:
        for slot in self.outputs:
            if slot.name == name:
                return slot
        return None


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _as_pair(value: Any) -> list[float]:
    """pos/size may be [x, y] or {'0': x, '1': y}."""
    if isinstance(value, dict):
        return [float(value.get("0", 0)), float(value.get("1", 0))]
    return [float(value[0]), float(value[1])]

def _as_dict(value: Any) -> dict[str, Any]:
    """Coerce a UI field that should be a dict.

    Some exporters serialize these as JSON strings (e.g. properties: "{}").
    A bare `or {}` keeps a non-empty string (truthy) and the stray str then
    breaks later `.get()` calls (organize_workflow: 'str' object has no
    attribute 'get'). Parse a JSON string back to a dict; fall back to {}.
    """
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        if not value:
            return {}
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return {}
        if isinstance(parsed, dict):
            return parsed
        return {}
    return {}


class Workflow:
    def __init__(self) -> None:
        self.nodes: dict[int, Node] = {}
        self.links: dict[int, Link] = {}
        self.groups: list[Group] = []
        self.extra: dict[str, Any] = {}
        self.config: dict[str, Any] = {}
        # schema-1.0 "definitions" (subgraph packaging): kept verbatim so a
        # subgraph workflow round-trips intact; wrapper nodes' type is the
        # definition's uuid. See subgraph_defs().
        self.definitions: dict[str, Any] = {}
        # ComfyUI's UI schema wants a uuid at top-level "id"; an empty string
        # trips its zod validator ("Invalid uuid at id"). Mint one per workflow
        # and keep it stable across re-exports.
        self.uuid: str = str(uuid.uuid4())
        self._next_node_id = 1
        self._next_link_id = 1
        # populated by subgraph_as_workflow; restored by update_subgraph
        self._subgraph_meta: dict[str, Any] = {}
        # link repairs from_ui made; import_workflow reports them once
        self.import_notes: list[str] = []

    # --- construction ---

    @classmethod
    def new(cls) -> Workflow:
        return cls()

    def _take_quarantined(self, named: set[Any]) -> None:
        """Put values the editor set aside on subgraph instances where they are read."""
        from .subgraph import take_quarantined

        defs = self.subgraph_defs()
        for node in self.nodes.values() if defs else ():
            if node.type in defs:
                node.properties, node.widgets_values = take_quarantined(
                    defs[node.type], defs, node.properties, node.widgets_values, node.id in named
                )
        for raw in (raw for sg in defs.values() for raw in sg.get("nodes") or []):
            if isinstance(raw, dict) and raw.get("type") in defs and isinstance(raw.get("properties"), dict):
                raw["properties"], values = take_quarantined(
                    defs[raw["type"]], defs, raw["properties"], raw.get("widgets_values"),
                    isinstance(raw.get("widgets_values_named"), dict),
                )
                if values is not None:
                    raw["widgets_values"] = values

    @classmethod
    def from_ui(cls, data: dict[str, Any]) -> Workflow:
        wf = cls()
        wf.extra = _as_dict(data.get("extra"))
        wf.config = _as_dict(data.get("config"))
        wf.definitions = _as_dict(data.get("definitions"))
        for definition in wf.subgraph_defs().values():
            # heals files draftsman wrote with array links in here (before 0.25.25)
            if isinstance(definition.get("links"), list):
                definition["links"] = _definition_links(definition["links"], [])
        # preserve an existing valid workflow uuid if the source has one;
        # otherwise keep the freshly minted one from __init__
        existing_id = data.get("id") or wf.extra.get("workflow_id")
        if isinstance(existing_id, str) and _UUID_RE.match(existing_id):
            wf.uuid = existing_id
        for raw in data.get("nodes", []):
            if not isinstance(raw, dict) or "id" not in raw or "type" not in raw:
                raise ValueError(
                    f"malformed node entry {str(raw)[:80]!r}: every UI-format node "
                    "needs an 'id' and a 'type'"
                )
            try:
                node_id = int(raw["id"])
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"node id {raw['id']!r} is not a number - UI-format workflows "
                    "use integer node ids"
                ) from e
            node = Node(
                id=node_id,
                type=raw["type"],
                pos=_as_pair(raw.get("pos", [0, 0])),
                size=_as_pair(raw.get("size", [270, 100])),
                title=raw.get("title"),
                color=raw.get("color"),
                bgcolor=raw.get("bgcolor"),
                mode=raw.get("mode", MODE_NORMAL),
                order=raw.get("order", 0),
                flags=_as_dict(raw.get("flags")),
                properties=_as_dict(raw.get("properties")),
                widgets_values=[] if raw.get("widgets_values") is None else raw["widgets_values"],
                extra=_kept(raw, _NODE_KEYS),
            )
            for i in raw.get("inputs", []) or []:
                node.inputs.append(
                    InputSlot(
                        name=i.get("name", ""),
                        type=str(i.get("type", "*")),
                        link=i.get("link"),
                        widget_name=(i.get("widget") or {}).get("name"),
                        extra=_kept(i, _SLOT_KEYS),
                    )
                )
            for idx, o in enumerate(raw.get("outputs", []) or []):
                links = o.get("links") or []
                node.outputs.append(
                    OutputSlot(
                        name=o.get("name", ""),
                        type=str(o.get("type", "*")),
                        links=list(links),
                        slot_index=o.get("slot_index", idx),
                        widget_name=(o.get("widget") or {}).get("name"),
                        extra=_kept(o, _SLOT_KEYS),
                    )
                )
            wf.nodes[node.id] = node
        wf._take_quarantined({
            int(raw["id"]) for raw in data.get("nodes", []) if isinstance(raw.get("widgets_values_named"), dict)
        })
        for raw_link in data.get("links", []) or []:
            if not raw_link:
                continue  # old litegraph files hold null for a deleted link
            if isinstance(raw_link, dict):  # schema 1.0 style
                link = Link(
                    id=raw_link["id"],
                    origin_id=raw_link["origin_id"],
                    origin_slot=raw_link["origin_slot"],
                    target_id=raw_link["target_id"],
                    target_slot=raw_link["target_slot"],
                    type=str(raw_link.get("type", "*")),
                )
            else:
                link = Link(
                    id=raw_link[0],
                    origin_id=raw_link[1],
                    origin_slot=raw_link[2],
                    target_id=raw_link[3],
                    target_slot=raw_link[4],
                    type=str(raw_link[5]) if len(raw_link) > 5 else "*",
                )
            wf.links[link.id] = link
        for raw_group in data.get("groups", []) or []:
            wf.groups.append(
                Group(
                    id=raw_group.get("id", max((g.id for g in wf.groups), default=0) + 1),
                    title=raw_group.get("title", "Group"),
                    bounding=list(raw_group.get("bounding", [0, 0, 100, 100])),
                    color=raw_group.get("color", "#3f789e"),
                    font_size=raw_group.get("font_size", 24),
                    flags=raw_group.get("flags", {}) or {},
                )
            )
        # past the ends of leftover links too: a new node with a deleted one's id would be wired to them
        ends = (end for link in wf.links.values() for end in (link.origin_id, link.target_id) if isinstance(end, int))
        wf._next_node_id = max([0, *wf.nodes, *ends]) + 1
        wf._next_link_id = max(wf.links, default=0) + 1
        wf.import_notes = wf._repair_link_slots()
        return wf

    def _repair_link_slots(self) -> list[str]:
        """Re-point a link at the input that claims it (``inputs[i].link``) when
        its ``target_slot`` disagrees - a hand-edited file that drops an input
        shifts the later slots but leaves the link table stale. Every reader
        skips an out-of-range slot, so the link vanished silently. A link no
        input claims is reported, never guessed at."""
        notes: list[str] = []
        claimed: set[int] = set()
        for node in self.nodes.values():
            for idx, slot in enumerate(node.inputs):
                link = self.links.get(slot.link) if slot.link is not None else None
                if link is None or link.target_id != node.id:
                    continue
                claimed.add(link.id)
                if link.target_slot != idx:
                    notes.append(
                        f"link {link.id} -> #{node.id}.{slot.name}: target_slot "
                        f"{link.target_slot} fixed to {idx}"
                    )
                    link.target_slot = idx
        for link in self.links.values():
            target = self.nodes.get(link.target_id)
            if link.id not in claimed and (
                target is None or link.target_slot >= len(target.inputs)
            ):
                notes.append(
                    f"link {link.id} #{link.origin_id}[{link.origin_slot}] -> "
                    f"#{link.target_id} slot {link.target_slot}: no such input, ignored"
                )
        return notes

    @staticmethod
    def _is_api_connection(value: Any, node_ids: set[str]) -> bool:
        """True if an API-format input value is a LINK rather than a literal
        widget value.

        In API format a connection is exactly ``[source_node_id, output_slot]``:
        a 2-element list whose first element names a node present in this prompt
        and whose second is an integer slot index. A widget value that merely
        *happens* to be a 2-element list (e.g. a coordinate pair like [512, 512],
        or ["a", "b"]) is not a connection and must be preserved verbatim - the
        old length-2 heuristic silently turned such values into bogus wires (and
        int(value[0]) on a non-numeric first element could even crash the import).
        Booleans are excluded because bool is a subclass of int.
        """
        return (
            isinstance(value, list)
            and len(value) == 2
            and not isinstance(value[0], bool)
            and isinstance(value[0], (str, int))
            and str(value[0]) in node_ids
            and isinstance(value[1], int)
            and not isinstance(value[1], bool)
        )

    @classmethod
    def from_api(cls, api: dict[str, Any], object_info: dict[str, Any]) -> Workflow:
        """Reconstruct an editable graph from an API-format prompt document.

        Node ids are usually numeric strings, but a prompt exported by a newer
        frontend (or hand-written) can key nodes by an arbitrary string. The UI
        graph model needs int ids, so non-numeric keys are mapped to fresh ints
        and the original is kept in ``properties['api_node_id']`` rather than
        crashing the whole import on ``int()``.
        """
        wf = cls()
        node_ids = set(api.keys())
        id_map = cls._api_id_map(node_ids)
        # first pass: create nodes with widget values
        for nid_str, entry in api.items():
            if not isinstance(entry, dict) or "class_type" not in entry:
                raise ValueError(
                    f"node {nid_str!r} is not a valid API-format entry: expected "
                    '{"class_type": ..., "inputs": {...}} - is this actually a '
                    "UI-format workflow (it would have a top-level 'nodes' list)?"
                )
            class_type = entry["class_type"]
            node = wf.add_node(
                class_type,
                object_info=object_info if class_type in object_info else None,
                node_id=id_map[nid_str],
                raw_widgets=[] if class_type not in object_info else None,
            )
            if str(id_map[nid_str]) != nid_str:
                node.properties["api_node_id"] = nid_str
            if class_type in object_info:
                # only real connections are excluded from widgets; a literal
                # list-valued widget (rare, but legal) is kept, not dropped
                named = {
                    k: w.unwrap_value(v)
                    for k, v in entry.get("inputs", {}).items()
                    if not cls._is_api_connection(v, node_ids)
                }
                named = w.alias_control(named, w.all_slot_names(class_type, object_info))
                if lm := w.lm_from_named(class_type, named, object_info):
                    node.properties[w.SAVED_WIDGET_NAMES_PROPERTY], node.widgets_values = lm
                else:
                    node.widgets_values = w.named_to_widgets(class_type, named, object_info)
            title = (entry.get("_meta") or {}).get("title")
            display = (object_info.get(class_type) or {}).get("display_name")
            if isinstance(title, str) and title and title not in (class_type, display):
                node.title = title
        # second pass: connections
        for nid_str, entry in api.items():
            for input_name, value in entry.get("inputs", {}).items():
                if cls._is_api_connection(value, node_ids):
                    origin_id, origin_slot = id_map[str(value[0])], int(value[1])
                    origin = wf.nodes.get(origin_id)
                    if origin is None:
                        continue
                    while len(origin.outputs) <= origin_slot:
                        origin.outputs.append(
                            OutputSlot(name=f"out_{len(origin.outputs)}", type="*")
                        )
                    target = wf.nodes[id_map[nid_str]]
                    if target.input_by_name(input_name) is None:
                        target.inputs.append(InputSlot(name=input_name, type="*"))
                    wf._add_link(origin_id, origin_slot, id_map[nid_str], input_name)
        return wf

    @staticmethod
    def _api_id_map(node_ids: set[str]) -> dict[str, int]:
        """API node key -> int node id. Numeric keys keep their value; anything
        else gets a fresh id above the numeric ones, so a prompt mixing both
        never collides."""
        mapping: dict[str, int] = {}
        numeric = {}
        for key in node_ids:
            try:
                numeric[key] = int(key)
            except (TypeError, ValueError):
                continue
        mapping.update(numeric)
        next_id = max(numeric.values(), default=0) + 1
        for key in sorted(node_ids - numeric.keys()):
            mapping[key] = next_id
            next_id += 1
        return mapping

    # --- editing ---

    def add_node(
        self,
        class_type: str,
        object_info: dict[str, Any] | None = None,
        title: str | None = None,
        node_id: int | None = None,
        raw_widgets: list[Any] | None = None,
    ) -> Node:
        nid = node_id if node_id is not None else self._next_node_id
        self._next_node_id = max(self._next_node_id, nid + 1)
        node = Node(id=nid, type=class_type, title=title)
        if object_info is not None and class_type in object_info:
            schema = object_info[class_type]
            for name, spec in w._iter_schema_inputs(schema):
                if w.is_widget_input(spec):
                    continue
                autogrow = w.autogrow_template(spec)
                if autogrow is not None:
                    # the marker is a container, not a socket - materialize the
                    # `min` mandatory synthesized sockets in its place, the way
                    # the frontend draws them on a freshly dropped node. Wiring
                    # further ones is `connect`'s job.
                    item_type = autogrow["item_spec"]
                    item_type = item_type[0] if isinstance(item_type, list | tuple) and item_type else "*"
                    for slot_name in autogrow["names"][: autogrow["min"]]:
                        node.inputs.append(
                            InputSlot(name=f"{name}.{slot_name}", type=str(item_type))
                        )
                    continue
                slot_type = spec[0] if isinstance(spec[0], str) else "COMBO"
                # a pack JS widget gets the widget-backed slot the frontend
                # saves; its value stays out of widgets_values (pack JS state)
                js_widget = name if w.is_unfed_custom_input(spec, object_info) else None
                node.inputs.append(InputSlot(name=name, type=slot_type, widget_name=js_widget))
            node.inputs += [InputSlot(name=n, type=t) for n, t in w.LM_JS_INPUTS.get(class_type, [])]
            out_names = schema.get("output_name") or schema.get("output") or []
            out_types = schema.get("output") or []
            for idx, out_type in enumerate(out_types):
                name = out_names[idx] if idx < len(out_names) else str(out_type)
                node.outputs.append(
                    OutputSlot(name=str(name), type=str(out_type), slot_index=idx)
                )
            node.widgets_values = w.widget_defaults(class_type, object_info)
            node.properties = {"Node name for S&R": class_type}
            if lm := w.lm_layout(class_type, object_info):
                # LoRA Manager's saved shape: names make it settable and runnable
                node.properties[w.SAVED_WIDGET_NAMES_PROPERTY], node.widgets_values = lm
        elif class_type in NOTE_TYPES:
            node.widgets_values = [""]
            node.size = [380.0, 180.0]
        elif class_type == REROUTE_TYPE:
            # a wire-tidying passthrough: one untyped input, one untyped output
            node.inputs.append(InputSlot(name="", type="*"))
            node.outputs.append(OutputSlot(name="", type="*", slot_index=0))
            node.size = [75.0, 26.0]
            node.properties = {"showOutputText": False, "horizontal": False}
        elif class_type == PRIMITIVE_TYPE:
            # Typeless until connected: the frontend gives a primitive its type,
            # widget and value list from the first widget input it feeds. connect()
            # mirrors that here (see _mirror_primitive) because there is no browser
            # to do it for a headless author.
            node.outputs.append(OutputSlot(name="*", type="*", slot_index=0))
            node.properties = {"Run widget replace on values": False}
            node.size = [210.0, 82.0]
        if raw_widgets is not None:
            node.widgets_values = raw_widgets
        self.nodes[nid] = node
        return node

    def remove_node(self, node_id: int) -> None:
        self.nodes.pop(node_id, None)
        dead = [
            lid
            for lid, link in self.links.items()
            if link.origin_id == node_id or link.target_id == node_id
        ]
        for lid in dead:
            link = self.links.pop(lid)
            origin = self.nodes.get(link.origin_id)
            if origin and link.origin_slot < len(origin.outputs):
                out = origin.outputs[link.origin_slot]
                out.links = [x for x in out.links if x != lid]
            target = self.nodes.get(link.target_id)
            if target and link.target_slot < len(target.inputs):
                slot = target.inputs[link.target_slot]
                if slot.link == lid:
                    slot.link = None

    def disconnect(self, node_id: int, input_name: str) -> Link:
        """Remove the link feeding one input; the socket itself stays."""
        node = self.nodes[node_id]
        slot = node.input_by_name(input_name)
        if slot is None or slot.link is None or slot.link not in self.links:
            raise ValueError(
                f"node {node_id} ({node.type}) has no linked input '{input_name}'; "
                f"linked: {[i.name for i in node.inputs if i.link is not None]}"
            )
        link = self.links.pop(slot.link)
        slot.link = None
        origin = self.nodes.get(link.origin_id)
        if origin and link.origin_slot < len(origin.outputs):
            out = origin.outputs[link.origin_slot]
            out.links = [x for x in out.links if x != link.id]
        return link

    def group_bounding_for(self, node_ids: list[int]) -> list[float]:
        """Bounding box enclosing exactly these nodes' real extents, with the
        same padding/title-band geometry organize_workflow's own bands use
        (graph/annotate.py) - hand-authored and generated groups end up
        geometrically identical."""
        members = [self.nodes[nid] for nid in node_ids]  # KeyError names the bad id
        if not members:
            raise ValueError("add_group/set_group needs at least one node_id")
        min_x = min(n.pos[0] for n in members)
        min_y = min(n.pos[1] for n in members)
        max_x = max(n.pos[0] + n.size[0] for n in members)
        max_y = max(n.pos[1] + n.size[1] for n in members)
        pad = 30.0
        return [
            min_x - pad,
            min_y - 70.0,
            (max_x - min_x) + 2 * pad,
            (max_y - min_y) + 90.0,
        ]

    def group_from_nodes(
        self, title: str, node_ids: list[int], color: str = "#3f789e"
    ) -> Group:
        """Build a group from its members' extents, append it, and return it."""
        group = Group(
            id=max((g.id for g in self.groups), default=0) + 1,
            title=title,
            bounding=self.group_bounding_for(node_ids),
            color=color,
        )
        self.groups.append(group)
        return group

    def connect(
        self,
        origin_id: int,
        origin_out: str | int,
        target_id: int,
        target_input: str,
        object_info: dict[str, Any] | None = None,
        force: bool = False,
    ) -> Link:
        origin = self.nodes[origin_id]
        target = self.nodes[target_id]
        if isinstance(origin_out, int):
            if not 0 <= origin_out < len(origin.outputs):
                raise ValueError(
                    f"node {origin_id} ({origin.type}) has no output {origin_out}; "
                    f"available: {[f'{i}: {o.name}' for i, o in enumerate(origin.outputs)]}"
                )
            out_index = origin_out
        else:
            found = next(
                (i for i, o in enumerate(origin.outputs) if o.name == origin_out),
                None,
            )
            if found is None:
                raise ValueError(
                    f"node {origin_id} ({origin.type}) has no output '{origin_out}'; "
                    f"available: {[o.name for o in origin.outputs]}"
                )
            out_index = found
        out_slot = origin.outputs[out_index]
        # An autogrow slot has two legal spellings (bare canvas name, dotted API
        # name). Resolve to the one this node actually carries BEFORE anything
        # else: looking up the caller's spelling directly would miss an existing
        # socket, materialize a duplicate, and then fail to find it again by name.
        target_input = self._resolve_autogrow_alias(target, target_input, object_info)
        in_slot = target.input_by_name(target_input)
        materialized = False
        if in_slot is None:
            # a widget input (STRING/INT/FLOAT/...) not yet exposed as a socket:
            # convert it to an input, exactly like the ComfyUI "convert widget to
            # input" action. Keeps the widgets_values slot; the link overrides it.
            in_slot = self._materialize_widget_input(target, target_input, object_info)
            materialized = in_slot is not None
        if in_slot is None and (js_type := dict(w.LM_JS_INPUTS.get(target.type, [])).get(target_input)):
            # a known pack-JS socket missing from an older save: restore it typed
            in_slot = InputSlot(name=target_input, type=js_type)
            target.inputs.append(in_slot)
            materialized = True
        if in_slot is None and force:
            # some packs (rgthree switches, dynamic collectors) build their
            # inputs in frontend JS, so /object_info declares none - there is
            # no schema to check the name against, so this is force-only.
            # Typed as the origin's own output, since that's the only type
            # information available for an undeclared socket.
            in_slot = InputSlot(name=target_input, type=out_slot.type)
            target.inputs.append(in_slot)
        if in_slot is None:
            widget_hint = ""
            if object_info is None:
                widget_hint = " (pass object_info to connect into widget inputs)"
            raise ValueError(
                f"node {target_id} ({target.type}) has no input '{target_input}'; "
                f"available: {[i.name for i in target.inputs]}{widget_hint} - some "
                "packs (rgthree switches, dynamic collectors) build inputs in "
                'frontend JS, so /object_info declares none; "force": true creates it'
            )
        if not force and not types_compatible(out_slot.type, in_slot.type):
            if materialized:
                # a REFUSED connect must leave nothing behind: converting the
                # widget to an input is a visible change (the node grows an empty
                # socket and stops accepting a typed value), so undo it
                target.inputs.remove(in_slot)
            bridge = ""
            if out_slot.type == "STRING" and in_slot.type == "COMBO" and object_info:
                # a generated string driving a combo needs a converter node -
                # name the ones this instance has instead of leaving a search
                bridges = [
                    c for c in object_info
                    if re.search(r"(string|text).{0,3}to.{0,3}combo", c, re.IGNORECASE)
                ][:3]
                if bridges:
                    bridge = f" Bridge a STRING through {bridges} to feed a combo."
            raise ValueError(
                f"type mismatch: {origin.type}.{out_slot.name} ({out_slot.type}) -> "
                f"{target.type}.{target_input} ({in_slot.type}). ComfyUI rejects this "
                "at queue time (return_type_mismatch) and then runs only the REST of "
                f"the graph, so the failure is silent. To drive a {in_slot.type} "
                "widget: set_widget it directly, or feed it a PrimitiveNode (it "
                "mirrors the socket's own type and can carry control_after_generate)."
                f'{bridge} Add "force": true to wire it anyway.'
            )
        # a primitive takes its type from the socket it first feeds - do that
        # before the link is made, so the link records the resolved type
        if origin.type == PRIMITIVE_TYPE:
            self._mirror_primitive(origin, out_slot, target, in_slot, object_info)
        return self._add_link(origin_id, out_index, target_id, target_input)

    def _mirror_primitive(
        self,
        primitive: Node,
        out_slot: OutputSlot,
        target: Node,
        in_slot: InputSlot,
        object_info: dict[str, Any] | None,
    ) -> None:
        """Adopt the target widget's type onto a PrimitiveNode, as the frontend
        does on a primitive's first connection (widgetInputs.ts
        ``#onFirstConnection``/``setType``).

        That behaviour is browser JS, so a headless author must resolve it at
        authoring time or the node stays typeless and unusable. Only an
        *unresolved* primitive adopts: one already bound keeps its type, so wiring
        a second consumer of the same value never silently retypes it.

        Shape mirrors a real export (see tests/fixtures/sdxl_simple_example.json):
        output name+type are the widget type ("COMBO" for any combo), the output
        carries the widget marker, the title is the widget's name, and
        widgets_values is ``[value]`` plus ``["fixed"]`` for number/combo widgets
        only - a STRING primitive gets no control widget.
        """
        if out_slot.type not in ("*", ""):
            return
        widget_name = in_slot.widget_name or in_slot.name
        spec = None
        if object_info is not None and target.type in object_info:
            spec = w.widget_specs(
                target.type,
                object_info,
                target.widgets_values,
                {s.name for s in target.inputs},
            ).get(widget_name)
        if spec is not None:
            kind = spec[0]
            slot_type = (
                "COMBO"
                if isinstance(kind, list) or kind in ("COMBO", w.DYNAMIC_COMBO_TYPE)
                else str(kind)
            )
        else:
            slot_type = in_slot.type if in_slot.type not in ("*", "") else "COMBO"
        out_slot.type = slot_type
        out_slot.name = slot_type
        out_slot.widget_name = widget_name
        if primitive.title is None:
            primitive.title = widget_name
        values: list[Any] = [w._default_for(spec) if spec is not None else ""]
        if spec is not None and w.primitive_takes_control(spec):
            values.append("fixed")
        primitive.widgets_values = values
        if spec is not None and w._opts(spec).get("multiline"):
            primitive.size = [300.0, 160.0]
        else:
            primitive.size = [210.0, 82.0]

    def _forward_widget_targets(
        self, node_id: int, depth: int = 0
    ) -> Iterator[tuple[Node, InputSlot]]:
        """(target node, input slot) for everything this node feeds, seeing
        forward through Reroutes the way _trace_origin sees backward."""
        if depth > 10:
            return
        node = self.nodes.get(node_id)
        if node is None:
            return
        for out in node.outputs:
            for lid in out.links:
                link = self.links.get(lid)
                if link is None:
                    continue
                target = self.nodes.get(link.target_id)
                if target is None or link.target_slot >= len(target.inputs):
                    continue
                if target.type == REROUTE_TYPE:
                    yield from self._forward_widget_targets(target.id, depth + 1)
                else:
                    yield target, target.inputs[link.target_slot]

    def primitive_targets(
        self, node_id: int, object_info: dict[str, Any]
    ) -> list[tuple[Any, Node, str]]:
        """(widget spec, target node, widget name) for every widget a
        PrimitiveNode drives. Empty when it is unconnected or feeds no known
        widget - i.e. it has no type and nothing to validate against."""
        results: list[tuple[Any, Node, str]] = []
        seen: set[tuple[int, str]] = set()
        for target, slot in self._forward_widget_targets(node_id):
            if target.type not in object_info:
                continue
            name = slot.widget_name or slot.name
            if (target.id, name) in seen:
                continue
            spec = w.widget_specs(
                target.type,
                object_info,
                target.widgets_values,
                {s.name for s in target.inputs},
            ).get(name)
            if spec is not None:
                seen.add((target.id, name))
                results.append((spec, target, name))
        return results

    def primitive_target(
        self, node_id: int, object_info: dict[str, Any]
    ) -> tuple[Any, Node, str] | None:
        """The first widget a PrimitiveNode drives, or None."""
        targets = self.primitive_targets(node_id, object_info)
        return targets[0] if targets else None

    def _resolve_autogrow_alias(
        self, node: Node, name: str, object_info: dict[str, Any] | None
    ) -> str:
        """Map an autogrow slot name onto the spelling this node actually uses.

        Prefers an existing socket under either spelling (so a caller writing the
        canvas name `image0` lands on an imported `images.image0` instead of
        creating a second one), and otherwise returns the dotted API name for a
        fresh socket. Non-autogrow names pass straight through."""
        if object_info is None or node.input_by_name(name) is not None:
            return name
        schema = object_info.get(node.type)
        if schema is None:
            return name
        resolved = w.autogrow_resolve(schema, name)
        if resolved is None:
            return name
        api_name = resolved[0]
        bare = api_name.split(".", 1)[1]
        for candidate in (api_name, bare):
            if node.input_by_name(candidate) is not None:
                return candidate
        return api_name

    def _materialize_widget_input(
        self, node: Node, name: str, object_info: dict[str, Any] | None
    ) -> InputSlot | None:
        """Expose a widget (or an undrawn autogrow slot) as a real input slot so a
        link can feed it. Returns the new slot, or None if the name is neither."""
        if object_info is None:
            return None
        schema = object_info.get(node.type)
        if schema is None:
            return None
        for input_name, spec in w._iter_schema_inputs(schema):
            if input_name != name or not w.is_widget_input(spec):
                continue
            kind = spec[0]
            slot_type = "COMBO" if isinstance(kind, list) or kind == "COMBO" else str(kind)
            slot = InputSlot(name=name, type=slot_type, widget_name=name)
            node.inputs.append(slot)
            return slot
        # an autogrow socket beyond the `min` the node was created with: the
        # frontend draws these on demand as wires arrive, and the backend accepts
        # whichever names the prompt carries. NO widget_name - it is a real
        # socket, not a converted widget, so it must not claim a widgets_values
        # slot when the node is rebuilt. Stored under the dotted API name, which
        # is what a fresh frontend-authored node carries.
        resolved = w.autogrow_resolve(schema, name)
        if resolved is not None:
            api_name, item_spec = resolved
            kind = item_spec[0] if isinstance(item_spec, list | tuple) and item_spec else "*"
            slot = InputSlot(name=api_name, type=str(kind))
            node.inputs.append(slot)
            return slot
        return None

    def _add_link(
        self, origin_id: int, origin_slot: int, target_id: int, target_input: str
    ) -> Link:
        target = self.nodes[target_id]
        in_index = next(i for i, s in enumerate(target.inputs) if s.name == target_input)
        in_slot = target.inputs[in_index]
        if in_slot.link is not None:  # replace existing connection
            old = self.links.pop(in_slot.link, None)
            if old:
                old_origin = self.nodes.get(old.origin_id)
                if old_origin and old.origin_slot < len(old_origin.outputs):
                    out = old_origin.outputs[old.origin_slot]
                    out.links = [x for x in out.links if x != old.id]
        origin = self.nodes[origin_id]
        out_slot = origin.outputs[origin_slot]
        link = Link(
            id=self._next_link_id,
            origin_id=origin_id,
            origin_slot=origin_slot,
            target_id=target_id,
            target_slot=in_index,
            type=out_slot.type,
        )
        self._next_link_id += 1
        self.links[link.id] = link
        out_slot.links.append(link.id)
        in_slot.link = link.id
        return link

    def set_widget(
        self, node_id: int, input_name: str, value: Any, object_info: dict[str, Any]
    ) -> None:
        node = self.nodes[node_id]
        if node.type in NOTE_TYPES:
            # UI-only note nodes aren't in object_info; they hold one text widget
            if input_name != "text":
                raise ValueError(f"{node.type} has a single widget: 'text'")
            node.widgets_values = [value]
            return
        if node.type == PRIMITIVE_TYPE:
            self._set_primitive_widget(node, input_name, value, object_info)
            return
        names = w.saved_widget_names(node.properties, node.widgets_values, node.type)
        if names is not None and input_name in names:
            values = node.widgets_values
            values[names.index(input_name)] = value
            kinds = {n: s[0] for n, s in w._iter_schema_inputs(object_info.get(node.type, {}))
                     if isinstance(s, list | tuple) and s}
            text_names = [n for n in names if kinds.get(n) == "AUTOCOMPLETE_TEXT_LORAS"]
            if "loras" in names and len(text_names) == 1:
                text_i, loras_i = names.index(text_names[0]), names.index("loras")
                if input_name == text_names[0] and isinstance(value, str):
                    values[loras_i] = w.lm_loras_from_text(value, values[loras_i])
                elif input_name == "loras" and isinstance(values[text_i], str):
                    values[text_i] = w.lm_text_with_loras(values[text_i], value)
            for i, n in enumerate(names):
                # session-only cursor state that quotes the OLD text; LoRA Manager
                # strips it on export too
                if n.startswith(w.LM_META_PREFIX) and isinstance(values[i], dict):
                    values[i] = {k: v for k, v in values[i].items() if k != "lastAccepted"}
            return
        # instance context: a custom JS-widget input is only recognizable from
        # the sockets this node actually serialized (widgets._is_custom_widget).
        # Without it the slot walk misses that widget, so the round-trip below
        # would drop its value and shift every later one up a slot.
        socket_names = {slot.name for slot in node.inputs}
        slots = w.widget_slot_names(node.type, object_info, node.widgets_values, socket_names)
        controls = [s for s in slots if s.endswith(w.CONTROL_SUFFIX)]
        if input_name == "control_after_generate" and len(controls) == 1:
            input_name = controls[0]  # the bare name PrimitiveNode uses
        if input_name not in slots:
            real_widgets = [s for s in slots if not s.endswith(w.SYNTHETIC_SUFFIXES)]
            if "." in input_name and input_name in w.all_slot_names(node.type, object_info):
                # a sub-widget of a dynamic combo whose option isn't selected
                raise ValueError(
                    f"{node.type}: '{input_name}' is a sub-widget of a dynamic "
                    "combo whose option isn't selected. Set its parent combo to "
                    f"the option that owns it first. Active widgets: {real_widgets}"
                )
            raise ValueError(
                f"{node.type} has no widget '{input_name}'.\n"
                f"Widgets: {real_widgets}.\n"
                f"Synthetic control slots: {controls} (randomize/fixed/increment/decrement). "
                f"A pack JS widget has no name here: {_INDEX_HINT.format(node_id=node_id)}"
            )
        if not isinstance(node.widgets_values, list):
            node.widgets_values[input_name] = value
            return
        if not w.positional_mapping_plausible(
            node.type, node.widgets_values, object_info, socket_names
        ):
            raise ValueError(
                f"{node.type} #{node_id}: saved widgets don't line up with the schema "
                f"(the pack's JS adds or reorders widgets). {_INDEX_HINT.format(node_id=node_id)}"
            )
        # values past the schema's slots are pack frontend state (or display
        # text): the rebuild below only knows schema slots, so carry them over
        tail = node.widgets_values[len(slots):]
        # Round-trip through the named form so that setting a dynamic combo's
        # main key rebuilds its sub-widget slots (seeded with the new option's
        # defaults) exactly as the ComfyUI frontend does, and a short array gets
        # padded with schema defaults - never None: the frontend crashes on null
        # string widgets when queueing ("Cannot read properties of null").
        named = w.widgets_to_named(
            node.type, node.widgets_values, object_info, socket_names
        )
        named[input_name] = value
        node.widgets_values = w.named_to_widgets(
            node.type, named, object_info, socket_names
        ) + tail

    def lm_inactive(self, node_id: int) -> list[str]:
        """LoRA Manager names the node's text tags but its loras list keeps
        switched off - they won't load. Empty for any other node."""
        node = self.nodes[node_id]
        names = w.saved_widget_names(node.properties, node.widgets_values, node.type)
        if not names or "loras" not in names:
            return []
        text = next(
            (node.widgets_values[i + 1] for i, n in enumerate(names)
             if n.startswith(w.LM_META_PREFIX) and i + 1 < len(names)),
            None,
        )
        if not isinstance(text, str):
            return []
        return w.lm_inactive_tagged(text, node.widgets_values[names.index("loras")])

    def _primitive_widget_names(self, node: Node) -> tuple[str | None, set[str]]:
        """(mirrored widget name, accepted control-slot names) for a primitive."""
        bound = node.outputs[0].widget_name if node.outputs else None
        control = {"control_after_generate"}
        if bound:
            control.add(bound + w.CONTROL_SUFFIX)
        return bound, control

    def _set_primitive_widget(
        self, node: Node, input_name: str, value: Any, object_info: dict[str, Any]
    ) -> None:
        """Set a PrimitiveNode's value or control mode.

        A primitive's widgets are created by the frontend from whatever socket it
        mirrors, so its slot names come from the GRAPH, not object_info: slot 0 is
        the mirrored widget - addressable by its real name or the alias ``value`` -
        and slot 1, when the mirrored widget is a number or combo, is
        ``control_after_generate``.
        """
        bound, control_names = self._primitive_widget_names(node)
        values = list(node.widgets_values) if isinstance(node.widgets_values, list) else []
        if not values:
            values = [""]
        if input_name in control_names:
            if value not in w.CONTROL_MODES:
                raise ValueError(
                    f"control_after_generate must be one of {list(w.CONTROL_MODES)}, "
                    f"got {value!r}"
                )
            resolved = self.primitive_target(node.id, object_info)
            if resolved is not None and not w.primitive_takes_control(resolved[0]):
                kind = resolved[0][0]
                raise ValueError(
                    f"PrimitiveNode #{node.id} mirrors a {kind if isinstance(kind, str) else 'COMBO'} "
                    "widget, and the ComfyUI frontend only gives number and combo "
                    "primitives a control_after_generate widget - there is nothing to set"
                )
            if len(values) < 2:
                values.append(value)
            else:
                values[1] = value
            node.widgets_values = values
            return
        if input_name not in ("value", bound):
            usable = "'value'" + (f" (mirrors '{bound}')" if bound else "")
            hint = (
                ""
                if bound
                else " - connect it to a widget input first so it adopts that "
                "socket's type"
            )
            raise ValueError(
                f"PrimitiveNode #{node.id} has widgets {usable} and "
                f"'control_after_generate'; got {input_name!r}{hint}"
            )
        values[0] = value
        node.widgets_values = values

    def get_widget(self, node_id: int, input_name: str, object_info: dict[str, Any]) -> Any:
        node = self.nodes[node_id]
        named = w.widgets_to_named(
            node.type,
            node.widgets_values,
            object_info,
            {slot.name for slot in node.inputs},
        )
        return named.get(input_name)

    # --- subgraphs ---

    def subgraph_defs(self) -> dict[str, dict[str, Any]]:
        """{definition uuid: subgraph definition} from the schema-1.0
        "definitions" block. A node whose type equals one of these uuids is a
        subgraph instance (opaque wrapper around the definition's inner graph)."""
        return {
            sg["id"]: sg
            for sg in self.definitions.get("subgraphs", []) or []
            if isinstance(sg, dict) and sg.get("id")
        }

    def subgraph_as_workflow(self, def_id: str) -> Workflow:
        """Extract one subgraph definition as a standalone Workflow.

        The returned Workflow contains the definition's inner nodes and links,
        suitable for editing with the normal graph operations. Definition
        metadata (name, inputs, outputs) is preserved on the Workflow object
        as ``_subgraph_meta`` and restored by :meth:`update_subgraph`.

        Raises:
            KeyError: if def_id is not in the definitions.
            NotImplementedError: if the definition contains nested subgraph
                instance nodes (editing those is not supported yet).
        """
        defs = self.subgraph_defs()
        if def_id not in defs:
            raise KeyError(f"no subgraph definition with id {def_id!r}")
        definition = defs[def_id]

        # check for nested subgraph instances inside this definition
        known_def_ids = set(defs.keys())
        for node in definition.get("nodes", []):
            ntype = node.get("type", "")
            if ntype.startswith("subgraph.") or ntype in known_def_ids:
                raise NotImplementedError(
                    "editing nested subgraph definitions is not supported yet"
                )

        # build a minimal UI-format document and parse it via from_ui
        nodes = definition.get("nodes", [])
        links = definition.get("links", [])
        max_nid = max((n.get("id", 0) for n in nodes), default=0)
        max_lid = 0
        for ln in links:
            if isinstance(ln, dict):
                max_lid = max(max_lid, ln.get("id", 0))
            elif isinstance(ln, (list, tuple)) and ln:
                max_lid = max(max_lid, ln[0])
        ui_doc = {
            "last_node_id": max_nid,
            "last_link_id": max_lid,
            "nodes": nodes,
            "links": links,
            "groups": [],
            "config": {},
            "extra": {},
            "version": 0.4,
        }
        wf = Workflow.from_ui(ui_doc)
        # attach definition metadata so update_subgraph can restore it
        wf._subgraph_meta = {
            "name": definition.get("name", ""),
            "inputs": definition.get("inputs", []),
            "outputs": definition.get("outputs", []),
        }
        return wf

    def update_subgraph(self, def_id: str, wf: Workflow) -> None:
        """Write an edited Workflow back into a subgraph definition.

        Updates the definition's nodes and links from the serialized form of
        ``wf``. Definition metadata (name, inputs, outputs) is preserved.

        Raises:
            KeyError: if def_id is not in the definitions.
        """
        defs = self.subgraph_defs()
        if def_id not in defs:
            raise KeyError(f"no subgraph definition with id {def_id!r}")

        from .subgraph import host_widgets

        def settings() -> dict[str, list[str]]:
            return {d: [h.name for h in host_widgets(sg, defs) if h] for d, sg in defs.items()}

        ui = wf.to_ui()
        definition = defs[def_id]
        before = settings()
        definition["nodes"] = ui["nodes"]
        definition["links"] = _definition_links(ui["links"], definition.get("links") or [])
        # preserve existing name, inputs, outputs — but not their references to removed links
        present = {ln["id"] for ln in definition["links"] if isinstance(ln, dict)}
        for slot in [*(definition.get("inputs") or []), *(definition.get("outputs") or [])]:
            if isinstance(slot.get("linkIds"), list):
                slot["linkIds"] = [lid for lid in slot["linkIds"] if lid in present]
        # an exposed setting lost its inner widget: an instance's values are one per
        # setting that still has one, so drop that value or the later ones shift. A
        # definition that shows the same setting further out loses it as well
        after = settings()
        changed = {d for d in defs if before[d] != after[d]}
        nested = [raw for sg in defs.values() for raw in sg.get("nodes") or [] if raw.get("type") in changed]
        for inst in [*(n for n in self.nodes.values() if n.type in changed), *nested]:
            is_raw = isinstance(inst, dict)
            kind = inst["type"] if is_raw else inst.type
            properties = inst.get("properties") if is_raw else inst.properties
            values = inst.get("widgets_values") if is_raw else inst.widgets_values
            if (properties or {}).get("proxyWidgets") or not isinstance(values, list) or len(values) != len(before[kind]):
                continue
            held = dict(zip(before[kind], values, strict=True))
            kept = [held.get(name) for name in after[kind]]
            if is_raw:
                inst["widgets_values"] = kept
                inst.pop("widgets_values_named", None)
            else:
                inst.widgets_values = kept

    # --- serialization ---

    def to_ui(self) -> dict[str, Any]:
        nodes_out = []
        for node in sorted(self.nodes.values(), key=lambda n: n.id):
            raw: dict[str, Any] = {
                "id": node.id,
                "type": node.type,
                "pos": list(node.pos),
                "size": list(node.size),
                "flags": node.flags,
                "order": node.order,
                "mode": node.mode,
                "inputs": [
                    {
                        "name": s.name,
                        "type": s.type,
                        "link": s.link,
                        **({"widget": {"name": s.widget_name}} if s.widget_name else {}),
                        **s.extra,
                    }
                    for s in node.inputs
                ],
                "outputs": [
                    {
                        "name": s.name,
                        "type": s.type,
                        "links": list(s.links),
                        **({"slot_index": s.slot_index} if s.slot_index is not None else {}),
                        **({"widget": {"name": s.widget_name}} if s.widget_name else {}),
                        **s.extra,
                    }
                    for s in node.outputs
                ],
                "properties": node.properties,
                "widgets_values": node.widgets_values,
                **node.extra,
            }
            if node.title is not None:
                raw["title"] = node.title
            if node.color is not None:
                raw["color"] = node.color
            if node.bgcolor is not None:
                raw["bgcolor"] = node.bgcolor
            nodes_out.append(raw)
        return {
            **({"definitions": self.definitions} if self.definitions else {}),
            "id": self.uuid,
            "revision": 0,
            "last_node_id": max(self.nodes, default=0),
            "last_link_id": max(self.links, default=0),
            "nodes": nodes_out,
            "links": [
                [ln.id, ln.origin_id, ln.origin_slot, ln.target_id, ln.target_slot, ln.type]
                for ln in sorted(self.links.values(), key=lambda x: x.id)
            ],
            "groups": [
                {
                    "id": g.id,
                    "title": g.title,
                    "bounding": list(g.bounding),
                    "color": g.color,
                    "font_size": g.font_size,
                    "flags": g.flags,
                }
                for g in self.groups
            ],
            "config": self.config,
            "extra": self.extra,
            "version": 0.4,
        }

    def to_api(self, object_info: dict[str, Any]) -> dict[str, Any]:
        """Serialize executable nodes to the /prompt API document. Subgraph
        instances are flattened first (mirroring the frontend's queue-time
        expansion; see graph/subgraph.py)."""
        from .subgraph import flatten, has_subgraph_instances

        if has_subgraph_instances(self):
            flat, _, _ = flatten(self, object_info)
            return flat.to_api(object_info)
        resolved = self._resolve_link_origins()
        now = datetime.now()
        primitive_values = {
            n.id: (n.widgets_values[0] if isinstance(n.widgets_values, list) and n.widgets_values else None)
            for n in self.nodes.values()
            if n.type == "PrimitiveNode"
        }

        def widget_value(name: str, value: Any) -> Any:
            if isinstance(value, str) and name == _FILENAME_WIDGET:
                return _substitute_filename_tokens(value, now)
            # the frontend wraps array widget values so /prompt can't read them
            # as a [node_id, slot] link
            return {"__value__": value} if isinstance(value, list) else value

        api: dict[str, Any] = {}
        for node in self.nodes.values():
            if node.type in VIRTUAL_TYPES or node.mode in (MODE_MUTE, MODE_BYPASS):
                continue
            if node.type not in object_info:
                if is_frontend_only(node, object_info) and node.type not in self.subgraph_defs():
                    continue
                subgraph = self.subgraph_defs().get(node.type)
                if subgraph is not None:
                    # active instances were flattened above; only reachable if
                    # the definition is too malformed to expand
                    raise ValueError(
                        f"node {node.id} is an instance of subgraph "
                        f"'{subgraph.get('name', node.type)}' that could not be "
                        "flattened (malformed definition?). Rebuild the graph from "
                        "the subgraph's internals (inspect_workflow lists its nodes "
                        "and wiring), or run it from the ComfyUI frontend."
                    )
                raise ValueError(
                    f"node {node.id}: class '{node.type}' is not available on this "
                    "ComfyUI instance (missing custom node?)"
                )
            socket_names = {slot.name for slot in node.inputs}
            named_widgets = w.named_for_api(
                node.type, node.widgets_values, object_info, socket_names
            )
            schema = object_info[node.type]
            if names := w.saved_widget_names(node.properties, node.widgets_values, node.type):
                declared = {name for name, _ in w._iter_schema_inputs(schema)}
                named_widgets = {
                    **named_widgets,
                    **{n: v for n, v in zip(names, node.widgets_values, strict=True) if n in declared},
                }
            inputs: dict[str, Any] = {
                k: widget_value(k, v)
                for k, v in named_widgets.items()
                if not k.endswith(w.SYNTHETIC_SUFFIXES)
            }
            for in_index, slot in enumerate(node.inputs):
                if slot.link is None:
                    continue
                origin = resolved.get((node.id, in_index))
                if origin is None:
                    continue
                origin_id, origin_slot = origin
                # an autogrow socket's API key is dotted ("images.image0") even
                # though the canvas shows the bare name; the backend matches on
                # the dotted form and silently ignores anything else, so a bare
                # key would drop the input without erroring
                key = w.autogrow_api_key(schema, slot.name) or slot.name
                if origin_id in primitive_values:
                    inputs[key] = widget_value(key, primitive_values[origin_id])
                elif self.nodes[origin_id].mode != MODE_MUTE:
                    # a muted source is left out, as the browser does: an optional input
                    # runs empty, a widget input keeps its own value
                    inputs[key] = [str(origin_id), origin_slot]
            api[str(node.id)] = {"class_type": node.type, "inputs": inputs}
        return api

    def apply_seed_control(
        self, object_info: dict[str, Any], changes: list[str] | None = None
    ) -> bool:
        """Re-roll seed widgets per their control_after_generate mode (the
        frontend does this between queues; the raw API never does). Mutates
        widgets_values in place. Returns True if any seed changed; ``changes``
        collects one "#id name: old -> new" line per rolled value."""
        changed = self._roll_subgraph_seeds(object_info, changes)
        for node in self.nodes.values():
            old = list(node.widgets_values) if isinstance(node.widgets_values, list) else None
            if node.type == PRIMITIVE_TYPE:
                if not self.roll_primitive_control(node, object_info):
                    continue
                names = ["value"]
            elif node.type in object_info:
                socket_names = {slot.name for slot in node.inputs}
                new_values, node_changed = w.roll_seed_controls(
                    node.type, node.widgets_values, object_info, socket_names=socket_names
                )
                if not node_changed:
                    continue
                node.widgets_values = new_values
                names = w.widget_slot_names(node.type, object_info, old, socket_names)
            else:
                continue
            changed = True
            if changes is not None and old is not None:
                for i, (a, b) in enumerate(zip(old, node.widgets_values, strict=False)):
                    if a != b:
                        label = names[i] if i < len(names) else f"widgets_values[{i}]"
                        changes.append(f"#{node.id} {label}: {_short(a)} -> {_short(b)}")
        return changed

    def _roll_subgraph_seeds(self, object_info: dict[str, Any], changes: list[str] | None) -> bool:
        """Roll each seed of the active subgraphs where its value is held: on the
        instance, on a nested instance, or inside the definition. As in the browser, a
        definition rolls once however many instances share it, and a linked seed stays."""
        from .subgraph import BOUNDARY_INPUT, MAX_DEPTH, inner_values

        defs = self.subgraph_defs()
        inners: dict[str, Workflow] = {}
        # {(definition, inner node): widgets that every instance feeds from outside}
        fed: dict[tuple[str, int], set[str]] = {}
        paths: dict[tuple[str, int], str] = {}

        def walk(inst: Node, given: set[str], path: str, depth: int) -> None:
            sg = defs[inst.type]
            if inst.type not in inners:
                inners[inst.type] = Workflow.from_ui({"nodes": sg.get("nodes") or [], "links": sg.get("links") or []})
            inner = inners[inst.type]
            wanted = inner_values(sg, defs, inst, dict.fromkeys(given, True), inner)
            for node in inner.nodes.values():
                key, held = (inst.type, node.id), set(wanted.get(node.id, {}))
                for slot in node.inputs:
                    link = inner.links.get(slot.link) if slot.link is not None else None
                    if link is not None and link.origin_id != BOUNDARY_INPUT:
                        held.add(slot.widget_name or slot.name)
                fed[key] = fed[key] & held if key in fed else held
                paths.setdefault(key, f"{path}:{node.id}")
                if node.type in defs and node.mode == MODE_NORMAL and depth < MAX_DEPTH:
                    walk(node, held, f"{path}:{node.id}", depth + 1)

        changed = False
        for node in self.nodes.values():
            if node.type in defs and node.mode == MODE_NORMAL:
                given = {slot.name for slot in node.inputs if slot.link is not None}
                walk(node, given, str(node.id), 1)
                changed |= self._roll_instance_seeds(node, str(node.id), given, defs, object_info, changes)
        for (def_id, node_id), held in fed.items():
            inner = inners[def_id]
            node, path = inner.nodes[node_id], paths[def_id, node_id]
            if node.type in defs:
                rolled = node.mode == MODE_NORMAL and self._roll_instance_seeds(
                    node, path, held, defs, object_info, changes
                )
            else:
                old = list(node.widgets_values) if isinstance(node.widgets_values, list) else []
                names = ["value"]
                if node.type == PRIMITIVE_TYPE:
                    rolled = inner.roll_primitive_control(node, object_info)
                elif node.type in object_info:
                    sockets = {slot.name for slot in node.inputs}
                    names = w.widget_slot_names(node.type, object_info, old, sockets)
                    node.widgets_values, rolled = w.roll_seed_controls(
                        node.type, node.widgets_values, object_info, socket_names=sockets, skip=held
                    )
                else:
                    continue
                if rolled and changes is not None:
                    changes += [
                        f"#{path} {name}: {_short(a)} -> {_short(b)}"
                        for name, a, b in zip(names, old, node.widgets_values, strict=False) if a != b
                    ]
            if rolled:
                changed = True
                raw = next(raw for raw in defs[def_id]["nodes"] if int(raw["id"]) == node_id)
                raw["widgets_values"] = node.widgets_values
                raw.pop("widgets_values_named", None)  # the editor would restore the old seed from it
        return changed

    def _roll_instance_seeds(
        self,
        node: Node,
        path: str,
        fed: set[str],
        defs: dict[str, dict[str, Any]],
        object_info: dict[str, Any],
        changes: list[str] | None,
    ) -> bool:
        """Roll the seeds a subgraph instance holds, except the inputs in ``fed``. As in
        the browser, the instance has the value and the inner widget's
        control_after_generate has the mode."""
        from .subgraph import host_position, host_widgets

        if not isinstance(node.widgets_values, list):
            return False
        changed = False
        layout = host_widgets(defs[node.type], defs, node.properties)
        skip = {host_position(layout, name) for name in fed}
        for i, host in enumerate(layout):
            if host is None or i >= len(node.widgets_values) or host.node.get("type") not in object_info:
                continue
            old, saved = node.widgets_values[i], host.node.get("widgets_values")
            if i in skip or not isinstance(old, int) or isinstance(old, bool) or not isinstance(saved, list):
                continue
            kind = str(host.node["type"])
            sockets = {str(slot.get("name")) for slot in host.node.get("inputs") or []}
            names = w.widget_slot_names(kind, object_info, saved, sockets)[: len(saved)]
            if host.node_widget not in names:
                continue
            at = names.index(host.node_widget)
            rolled, _ = w.roll_seed_controls(
                kind, [*saved[:at], old, *saved[at + 1:]], object_info, socket_names=sockets
            )
            if rolled[at] != old:
                node.widgets_values[i] = rolled[at]
                changed = True
                if changes is not None:
                    changes.append(f"#{path} {host.name}: {_short(old)} -> {_short(rolled[at])}")
        return changed

    def roll_primitive_control(
        self,
        node: Node,
        object_info: dict[str, Any],
        rng: random.Random | None = None,
    ) -> bool:
        """Re-roll one PrimitiveNode per its ``control_after_generate``, the way
        the browser does between queues (ComfyUI's ``addValueControlWidgets``).

        This is the ONLY way a headless caller can cycle a COMBO across runs:
        control_after_generate is applied by browser JS, never by ``/prompt``, so
        without this every repeated run re-submits the same dropdown value. It is
        what makes "cycle a character/checkpoint/LoRA dropdown across runs"
        possible through the MCP at all.

        Faithful to the frontend, including the parts that feel wrong: an index
        walk **clamps** at the ends of the option list rather than wrapping, and
        numbers clamp to min/max. Returns True if the value changed.
        """
        values = node.widgets_values
        if not isinstance(values, list) or len(values) < 2:
            return False  # no control widget (a STRING primitive never has one)
        mode = values[1]
        if mode not in ("randomize", "increment", "decrement"):
            return False
        resolved = self.primitive_target(node.id, object_info)
        if resolved is None:
            return False
        spec = resolved[0]
        roller = rng or random
        current = values[0]
        choices = w.combo_choices(spec)
        if choices:
            if mode == "randomize":
                index = roller.randrange(len(choices))
            else:
                try:
                    index = choices.index(current)
                except ValueError:
                    index = 0
                index += 1 if mode == "increment" else -1
            new: Any = choices[max(0, min(len(choices) - 1, index))]
        elif spec[0] in ("INT", "FLOAT") and isinstance(current, int | float) and not isinstance(current, bool):
            opts = w._opts(spec)
            step = opts.get("step") or 1
            low = opts.get("min")
            high = opts.get("max")
            if mode == "randomize":
                lo = float(low if low is not None else 0)
                hi = float(min(high if high is not None else w.MAX_SEED, w.FRONTEND_SEED_MAX))
                # the frontend randomizes on the step grid: floor(rand * span/step) * step + min
                span = max(int((hi - lo) / step), 0) if step else 0
                new = lo + roller.randrange(span + 1) * step
            else:
                new = current + (step if mode == "increment" else -step)
            if low is not None:
                new = max(low, new)
            if high is not None:
                new = min(high, new)
            new = int(new) if spec[0] == "INT" else round(float(new), 6)
        else:
            return False
        if new == current:
            return False
        node.widgets_values = [new, *values[1:]]
        return True

    def _resolve_link_origins(self) -> dict[tuple[int, int], tuple[int, int]]:
        """Map (target_id, target_slot) -> real (origin_id, origin_slot), seeing
        through Reroute and bypassed nodes."""
        resolved: dict[tuple[int, int], tuple[int, int]] = {}
        for link in self.links.values():
            target = self.nodes.get(link.target_id)
            want = (
                target.inputs[link.target_slot].type
                if target is not None and link.target_slot < len(target.inputs)
                else link.type
            )
            origin = self._trace_origin(link.origin_id, link.origin_slot, 0, want)
            if origin is not None:
                resolved[(link.target_id, link.target_slot)] = origin
        return resolved

    def _trace_origin(
        self, origin_id: int, origin_slot: int, depth: int, want_type: str | None = None
    ) -> tuple[int, int] | None:
        """Real producer behind an output, mirroring the frontend's queue-time
        resolution (ExecutableNodeDTO.resolveOutput/_getBypassSlotIndex). A
        bypassed node forwards the input chosen by ``_bypass_input_index``; if
        THAT input is unlinked the consumer's input is simply dropped - the
        frontend never falls through to another linked input."""
        if depth > 100:
            return None
        node = self.nodes.get(origin_id)
        if node is None:
            return None
        if node.type == "Reroute":
            for slot in node.inputs:
                upstream = self.links.get(slot.link) if slot.link is not None else None
                if upstream:
                    return self._trace_origin(
                        upstream.origin_id, upstream.origin_slot, depth + 1, want_type
                    )
            return None
        if node.mode != MODE_BYPASS:
            return (origin_id, origin_slot)
        if want_type is None:
            want_type = node.outputs[origin_slot].type if origin_slot < len(node.outputs) else "*"
        index = _bypass_input_index(node, origin_slot, want_type)
        if index < 0 or index >= len(node.inputs):
            return None
        slot = node.inputs[index]
        upstream = self.links.get(slot.link) if slot.link is not None else None
        if not upstream:
            return None
        return self._trace_origin(upstream.origin_id, upstream.origin_slot, depth + 1, slot.type)
