"""Flatten schema-1.0 subgraph instances for API serialization and validation.

ComfyUI's frontend expands subgraph instances client-side at queue time; the
backend only ever sees plain nodes. This module mirrors that expansion so
run_workflow / export(api) / validate work on subgraph-packaged workflows.

Boundary semantics (verified against the bundled subgraph-packaged templates,
e.g. 01_get_started_text_to_image):

- A definition's "inputs"/"outputs" lists are its boundary slots. Inner links
  use pseudo node ids -10 (input boundary) / -20 (output boundary), with the
  boundary-side slot index pointing into those lists.
- The instance node exposes only SOME boundary inputs as sockets, so instance
  input slots are matched to def inputs BY NAME (never by position). Instance
  outputs mirror def outputs by name (positional fallback).
- Exposed settings: the instance's widgets_values override the inner nodes' own
  values, one per exposed widget. Which widget a position means depends on when
  the FILE was saved, not on the ComfyUI version, so both forms stay supported:
  - frontend 1.46.3 and later (ComfyUI 0.29.0): the boundary inputs that feed an
    inner widget, in definition order (their ADR-SUBGRAPH-PROMOTION-0009);
  - before that: properties.proxyWidgets, a list of [innerNodeId(str), widgetName].
  `host_widgets` is the one place that knows this.
- An instance without a value (bundled templates in the older form ship an empty
  list) uses the inner node's own widget value.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from . import widgets as w
from .model import MODE_NORMAL, PRIMITIVE_TYPE, Link, Workflow

BOUNDARY_INPUT = -10
BOUNDARY_OUTPUT = -20
MAX_DEPTH = 10


@dataclass(frozen=True)
class HostWidget:
    """One position of a subgraph instance's widgets_values."""

    name: str  # what set_widget's `input` takes
    inner_id: int  # the node it feeds, one level in
    widget: str  # that node's input or widget name
    node: dict[str, Any]  # the node that finally holds the widget (saved form)
    node_widget: str  # ... and its widget's name


def input_targets(sg: dict[str, Any]) -> dict[int, list[tuple[Any, int]]]:
    """{boundary input index: [(inner node id, input slot)]}, in the order the
    browser picks the widget an input stands for (the input's own linkIds)."""
    found: dict[int, list[tuple[Any, Any, int]]] = {}
    for ln in sg.get("links") or []:
        if isinstance(ln, dict):
            lid, oid, oslot, tid, tslot = (
                ln.get(k) for k in ("id", "origin_id", "origin_slot", "target_id", "target_slot")
            )
        elif isinstance(ln, list | tuple) and len(ln) >= 5:
            lid, oid, oslot, tid, tslot = ln[:5]
        else:
            continue
        if oid == BOUNDARY_INPUT and isinstance(oslot, int) and isinstance(tslot, int):
            found.setdefault(oslot, []).append((lid, tid, tslot))
    for k, bslot in enumerate(sg.get("inputs") or []):
        rank = {lid: i for i, lid in enumerate(bslot.get("linkIds") or [])}
        found.get(k, []).sort(key=lambda t: rank.get(t[0], len(rank)))
    return {k: [(tid, tslot) for _, tid, tslot in targets] for k, targets in found.items()}


def host_position(layout: list[HostWidget | None], name: str) -> int | None:
    """The position ``name`` means: the input called that, else the first whose inner
    widget is (an older file names the widget). Two inputs can feed widgets of one name."""
    for attr in ("name", "node_widget"):
        for i, host in enumerate(layout):
            if host is not None and getattr(host, attr) == name:
                return i
    return None


_Layouts = dict[int, "list[HostWidget | None]"]  # by inner node: each nested one is read once


def _holder(
    node: dict[str, Any] | None, name: str, defs: dict[str, dict[str, Any]], depth: int, nested: _Layouts
) -> tuple[dict[str, Any] | None, str]:
    """The node that holds widget ``name`` of ``node``: itself, or a node further in
    when ``node`` is an instance. (None, name) when nothing holds it."""
    if node is None or node.get("type") not in defs:
        return node, name
    if id(node) not in nested:
        nested[id(node)] = host_widgets(defs[node["type"]], defs, node.get("properties"), depth + 1)
    pos = host_position(nested[id(node)], name)
    hit = nested[id(node)][pos] if pos is not None else None
    return (hit.node, hit.node_widget) if hit else (None, name)


def host_widgets(
    sg: dict[str, Any],
    defs: dict[str, dict[str, Any]],
    properties: Any = None,
    depth: int = 0,
) -> list[HostWidget | None]:
    """What each widgets_values position of an instance of ``sg`` sets. None marks a
    position that sets nothing any more (its inner node is gone)."""
    if depth > MAX_DEPTH:
        return []
    nested: _Layouts = {}
    inputs = _input_widgets(sg, defs, depth, nested)
    proxies = properties.get("proxyWidgets") if isinstance(properties, dict) else None
    if not proxies:
        return list(inputs)
    inner = {str(n["id"]): n for n in sg.get("nodes") or [] if isinstance(n, dict) and "id" in n}
    layout: list[HostWidget | None] = []
    for pair in proxies if isinstance(proxies, list) else []:
        hit = None
        if isinstance(pair, list | tuple) and len(pair) >= 2:
            owner, name = str(pair[0]), str(pair[1])
            if owner == "-1":  # the boundary input of that name, not a node
                hit = next((h for h in inputs if h.name == name), None)
            elif owner.isdigit():
                node, widget = _holder(inner.get(owner), name, defs, depth, nested)
                hit = HostWidget(name, int(owner), name, node, widget) if node is not None else None
        layout.append(hit)
    return layout


def _input_widgets(
    sg: dict[str, Any], defs: dict[str, dict[str, Any]], depth: int, nested: _Layouts
) -> list[HostWidget]:
    """The boundary inputs that stand for an inner widget, in definition input order."""
    inner = {str(n["id"]): n for n in sg.get("nodes") or [] if isinstance(n, dict) and "id" in n}
    layout: list[HostWidget] = []
    targets = input_targets(sg)
    for k, bslot in enumerate(sg.get("inputs") or []):
        for inner_id, slot in targets.get(k, []):
            raw = inner.get(str(inner_id))
            slots = (raw or {}).get("inputs") or []
            if raw is None or slot >= len(slots):
                continue
            if raw.get("type") in defs:
                name = str(slots[slot].get("name"))
                node, widget = _holder(raw, name, defs, depth, nested)
                if node is None:
                    continue
            elif slots[slot].get("widget"):
                name = widget = str(slots[slot]["widget"].get("name") or slots[slot].get("name"))
                node = raw
            else:
                continue
            layout.append(HostWidget(str(bslot.get("name")), int(inner_id), name, node, widget))
            break
    return layout


def take_quarantined(
    sg: dict[str, Any], defs: dict[str, dict[str, Any]], properties: dict[str, Any], values: Any, named: bool
) -> tuple[dict[str, Any], Any]:
    """(properties, widgets_values) with the values the editor set aside put in place.
    Converting an old file, the editor notes entries it can't convert in
    ``proxyWidgetErrorQuarantine``, and a ``hostValue`` there wins over widgets_values
    at every load until it saves the node again. Left in, it would undo an edit. A file
    with named values (``named``) holds them already."""
    entries = properties.get("proxyWidgetErrorQuarantine")
    if not isinstance(entries, list):
        return properties, values
    layout = host_widgets(sg, defs, properties)
    at = {h.name: pos for pos, h in reversed(list(enumerate(layout))) if h is not None}
    held: dict[str, Any] = {}
    kept: list[Any] = []
    for entry in entries:
        origin = entry.get("originalEntry") if isinstance(entry, dict) else None
        if isinstance(origin, list) and len(origin) >= 2 and str(origin[0]) == "-1" and (
            isinstance(origin[1], str) and origin[1] in at and entry.get("hostValue") is not None
        ):
            held.setdefault(origin[1], entry["hostValue"])
            entry = {k: v for k, v in entry.items() if k != "hostValue"}
        kept.append(entry)
    if held and not named:
        values = list(values) if isinstance(values, list) else []
        values += [None] * (max(at[name] for name in held) + 1 - len(values))
        for name, value in held.items():
            values[at[name]] = value
    return {**properties, "proxyWidgetErrorQuarantine": kept}, values


def inner_values(
    sg: dict[str, Any], defs: dict[str, dict[str, Any]], inst: Any, given: dict[str, Any], inner: Workflow
) -> dict[int, dict[str, Any]]:
    """{inner node id: {widget: value}} that instance ``inst`` sets inside ``sg``, with
    ``given`` ({input name: value}, from an outer instance) winning over its own."""
    layout = host_widgets(sg, defs, inst.properties)
    own = inst.widgets_values if isinstance(inst.widgets_values, list) else []
    targets = input_targets(sg)
    index = {str(b.get("name")): k for k, b in enumerate(sg.get("inputs") or [])}
    wanted: dict[int, dict[str, Any]] = {}

    def key_of(target: tuple[Any, int]) -> tuple[Any, str | None]:
        node = inner.nodes.get(target[0])
        slot = node.inputs[target[1]] if node is not None and target[1] < len(node.inputs) else None
        return target[0], (slot.widget_name or slot.name) if slot is not None else None

    def put(k: int, value: Any) -> None:
        for inner_id, key in map(key_of, targets.get(k, [])):  # one input can feed several
            if key is not None:
                wanted.setdefault(inner_id, {})[key] = value

    outer: dict[int, Any] = {}
    for name, value in given.items():
        at = host_position(layout, name)
        host = layout[at] if at is not None else None
        # an input of that name that holds no widget is not a stand-in for some inner one
        if at is not None and host is not None and (host.name == name or name not in index):
            outer[at] = value
    for pos, host in enumerate(layout):
        if host is None:
            continue
        value = outer[pos] if pos in outer else own[pos] if pos < len(own) else None
        if value is None:  # no value here (a null is a hole): the inner node's own one holds
            continue
        wanted.setdefault(host.inner_id, {})[host.widget] = value
        if inst.properties.get("proxyWidgets"):  # names a widget: the input wired to it, if any
            feeds_it = next((k for k, t in targets.items() if (host.inner_id, host.widget) in map(key_of, t)), -1)
        else:
            feeds_it = index.get(host.name, -1)
        put(feeds_it, value)
    for name, value in given.items():
        put(index.get(name, -1), value)
    return wanted


def holder(
    wf: Workflow, path: str, widget: str, seen: dict[str, tuple[Workflow, dict[int, dict[str, Any]]]] | None = None
) -> tuple[str, int, str] | None:
    """(instance path, widgets_values position, input name) of the instance whose own
    value sets ``widget`` of the inner node at ``path`` ("56:52"); None when the value is
    the inner one. Pass one ``seen`` dict to a series of calls: each instance is then
    read once."""
    defs = wf.subgraph_defs()
    seen = {} if seen is None else seen
    prefix, *inside = path.split(":")
    inst: Any = wf.nodes.get(int(prefix))
    given: dict[str, Any] = {}
    for inner_id in map(int, inside):
        if inst is None or inst.type not in defs:
            return None
        if prefix not in seen:
            sg = defs[inst.type]
            inner = Workflow.from_ui({"nodes": sg.get("nodes") or [], "links": sg.get("links") or []})
            # inner_values, with each value replaced by where it is held
            own = inst.widgets_values if isinstance(inst.widgets_values, list) else []
            places = [
                (prefix, i, host.name) if host is not None and value is not None else None
                for i, (host, value) in enumerate(zip(host_widgets(sg, defs, inst.properties), own, strict=False))
            ]
            seen[prefix] = inner, inner_values(sg, defs, replace(inst, widgets_values=places), given, inner)
        inner, values = seen[prefix]
        given, inst = values.get(inner_id, {}), inner.nodes.get(inner_id)
        prefix += f":{inner_id}"
    return given.get(widget)


def held_at(
    wf: Workflow, path: str, widget: str, seen: dict[str, tuple[Workflow, dict[int, dict[str, Any]]]] | None = None
) -> tuple[int, str] | None:
    """(node id, input name) for ``set_widget``, when a top-level instance holds the value."""
    at = holder(wf, path, widget, seen)
    return (int(at[0]), at[2]) if at is not None and ":" not in at[0] else None


def fill_holes(wf: Workflow, object_info: dict[str, Any]) -> list[str]:
    """Give every null on a subgraph instance the inner value that runs in its place.
    The editor reads a null as an empty setting, so a saved one would blank it there.
    Returns one "#id name: value" per position filled."""
    defs = wf.subgraph_defs()
    filled: list[str] = []
    saved: Any
    places: list[tuple[str, Any, Any, Any]] = [
        (f"#{n.id}", n.type, n.properties, n.widgets_values) for n in wf.nodes.values()
    ]
    for sg in defs.values():
        places += [
            (f"#{raw.get('id')} in {sg.get('name')!r}", raw.get("type"), raw.get("properties"), raw.get("widgets_values"))
            for raw in sg.get("nodes") or [] if isinstance(raw, dict)
        ]
    for label, kind, properties, values in places:
        if kind not in defs or not isinstance(values, list) or None not in values:
            continue
        for i, host in enumerate(host_widgets(defs[kind], defs, properties)[: len(values)]):
            if host is None or values[i] is not None or host.node.get("type") not in object_info:
                continue
            sockets = {str(slot.get("name")) for slot in host.node.get("inputs") or []}
            saved = host.node.get("widgets_values")
            named = w.widgets_to_named(str(host.node["type"]), saved, object_info, sockets)
            if (value := named.get(host.node_widget)) is not None:
                values[i] = value
                filled.append(f"{label} {host.name}: {str(value)[:60]!r}")
    return filled


def _set_inner(node: Any, wanted: dict[str, Any], object_info: dict[str, Any]) -> None:
    """Put instance values into an inner node's own widgets."""
    # instance context, same as model.set_widget: without it a custom
    # JS-widget input is invisible and the rebuild below drops its value
    sockets = {slot.name for slot in node.inputs}
    pending = dict(wanted)
    if isinstance(node.widgets_values, list):
        # write in place where a value only changes itself: a rebuild drops what the
        # schema doesn't name (CustomCombo's options) and adds what the file lacks
        specs = w.widget_specs(node.type, object_info, node.widgets_values, sockets)
        slots = w.widget_slot_names(node.type, object_info, node.widgets_values, sockets)
        # a copy: the list is the definition's own, shared by every instance
        node.widgets_values = list(node.widgets_values)
        for i, name in enumerate(slots[: len(node.widgets_values)]):
            if name in pending and not w.is_dynamic_combo(specs.get(name)):
                node.widgets_values[i] = pending.pop(name)
    while pending:
        named = w.widgets_to_named(node.type, node.widgets_values, object_info, sockets)
        keys = {
            name: key for name in pending
            if (key := name if name in named else next((k for k in named if k.endswith("__" + name)), None))
        }
        if not keys:
            return
        for name, key in keys.items():
            named[key] = pending.pop(name)
        # a dynamic combo's new option brings its own widgets, so go round again
        # for the values that had no widget yet
        node.widgets_values = w.named_to_widgets(node.type, named, object_info, sockets)


def has_subgraph_instances(wf: Workflow) -> bool:
    """True if any *active* node is a subgraph instance. Muted/bypassed
    instances don't count: to_api skips/traces through them unexpanded."""
    defs = wf.subgraph_defs()
    return bool(defs) and any(
        n.type in defs and n.mode == MODE_NORMAL for n in wf.nodes.values()
    )


def flatten(
    wf: Workflow, object_info: dict[str, Any]
) -> tuple[Workflow, dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Expanded copy of ``wf`` with every active subgraph instance replaced by
    its inner nodes, plus provenance for reporting:
    {new node id: {"path": "104:90", "subgraph": name, "instance": 104,
                   "definition": uuid, "inner_id": 90, "depth": 1}}
    ("path" uses the frontend's instanceId:innerId convention).

    ``definition`` + ``inner_id`` are what a caller needs to actually FIX an
    inner node: they are the ``definition_id``/``node_id`` of edit_workflow's
    ``*_in_definition`` ops. ``depth`` is 1 for a node one level in; those ops
    parse the definition into a Workflow and so only work at depth 1 (a nested
    definition raises NotImplementedError), which is why callers gate on it
    before naming a remedy.

    Returns a 3-tuple ``(flat, provenance, diagnostics)`` where *diagnostics*
    records boundary links that were silently dropped during expansion (target
    slot out of range, origin slot out of range, or output-side boundary
    dangler with no inner producer).

    Nested subgraphs expand iteratively (an inner node whose type is another
    definition uuid becomes an instance in the next pass). Raises ValueError
    on malformed definitions or nesting deeper than MAX_DEPTH.
    """
    defs = wf.subgraph_defs()
    flat = Workflow.from_ui(wf.to_ui())
    provenance: dict[int, dict[str, Any]] = {}
    diagnostics: list[dict[str, Any]] = []
    passed: dict[int, dict[str, Any]] = {}  # nested instance -> values from outside
    depth = 0
    while True:
        instances = [
            n for n in list(flat.nodes.values())
            if n.type in defs and n.mode == MODE_NORMAL
        ]
        if not instances:
            break
        if depth >= MAX_DEPTH:
            raise ValueError(f"subgraphs nested deeper than {MAX_DEPTH} levels")
        for inst in instances:
            _expand(
                flat, inst.id, defs[inst.type], object_info, provenance, diagnostics, defs, passed
            )
        depth += 1
    return flat, provenance, diagnostics


def _expand(
    flat: Workflow,
    inst_id: int,
    sg: dict[str, Any],
    object_info: dict[str, Any],
    provenance: dict[int, dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    defs: dict[str, dict[str, Any]],
    passed: dict[int, dict[str, Any]],
) -> None:
    inst = flat.nodes[inst_id]
    name = sg.get("name") or sg.get("id")
    if not isinstance(sg.get("nodes"), list) or not sg["nodes"]:
        raise ValueError(f"subgraph '{name}': definition has no inner nodes")
    inner = Workflow.from_ui({"nodes": sg["nodes"], "links": sg.get("links") or []})
    parent = provenance.get(inst.id)
    prefix = parent["path"] if parent else str(inst.id)
    depth = (parent["depth"] + 1) if parent else 1
    # Whether edit_workflow's *_in_definition ops can actually reach these nodes.
    # `Workflow.subgraph_as_workflow` refuses BOTH a nested node (depth > 1) and
    # any definition that itself contains an instance, so the honest gate is
    # both conditions - a finding that names a remedy which then raises is worse
    # than one that says "rebuild flat".
    editable = depth == 1 and not any(
        isinstance(n, dict) and n.get("type") in defs for n in sg["nodes"]
    )

    # the instance's own values, plus what an outer instance passes down to it
    wanted = inner_values(sg, defs, inst, passed.pop(inst.id, {}), inner)
    for inner_id, values in wanted.items():
        node = inner.nodes.get(inner_id)
        if node is not None and node.type in object_info:
            _set_inner(node, values, object_info)
        elif node is not None and node.type == PRIMITIVE_TYPE and "value" in values:
            node.widgets_values = [values["value"], *(node.widgets_values or [])[1:]]

    # what feeds each boundary input, from the instance's external wiring
    # (instance sockets are a named subset of the def's inputs)
    ext_feed: dict[int, tuple[int, int]] = {}
    for k, bslot in enumerate(sg.get("inputs") or []):
        socket = inst.input_by_name(str(bslot.get("name", "")))
        if socket is not None and socket.link is not None:
            ext = flat.links.get(socket.link)
            if ext is not None:
                ext_feed[k] = (ext.origin_id, ext.origin_slot)

    # move inner nodes into flat under fresh ids, link refs rebuilt below
    id_map: dict[int, int] = {}
    feeds: dict[int, list[int | None]] = {}  # the link each input itself names
    for node in list(inner.nodes.values()):
        new_id = flat._next_node_id
        flat._next_node_id += 1
        id_map[node.id] = new_id
        provenance[new_id] = {
            "path": f"{prefix}:{node.id}",
            "subgraph": name,
            "instance": inst.id,
            # the definition uuid and the node's id INSIDE it - i.e. exactly the
            # definition_id/node_id an edit_workflow *_in_definition op takes.
            # `node.id` is reassigned to new_id on the next line, so read it here.
            "definition": inst.type,
            "inner_id": node.id,
            "depth": depth,
            "editable": editable,
        }
        if node.type in defs and node.id in wanted:
            passed[new_id] = wanted[node.id]
        node.id = new_id
        feeds[new_id] = [slot.link for slot in node.inputs]
        for slot in node.inputs:
            slot.link = None
        for out in node.outputs:
            out.links = []
        flat.nodes[new_id] = node

    def add_link(
        origin_id: int, origin_slot: int, target_id: int, target_slot: int, ltype: str
    ) -> None:
        origin = flat.nodes.get(origin_id)
        target = flat.nodes.get(target_id)
        if origin is None or target is None:
            return
        if target_slot >= len(target.inputs):
            diagnostics.append({
                "subgraph": name,
                "inner_node_id": target_id,
                "input_slot": target_slot,
                "reason": "target input slot does not exist",
                "dropped_from": origin_id,
            })
            return
        if origin_slot >= len(origin.outputs):
            diagnostics.append({
                "subgraph": name,
                "inner_node_id": origin_id,
                "output_slot": origin_slot,
                "reason": "origin output slot does not exist",
                "dropped_to": target_id,
            })
            return
        lid = flat._next_link_id
        flat._next_link_id += 1
        flat.links[lid] = Link(lid, origin_id, origin_slot, target_id, target_slot, ltype)
        target.inputs[target_slot].link = lid
        if origin_slot < len(origin.outputs):
            origin.outputs[origin_slot].links.append(lid)

    def stale(ln: Link) -> bool:
        """A leftover: the input it points at names another link. The browser goes by
        the input, and an old link here can be any value (a step count as the seed)."""
        named = feeds.get(id_map.get(ln.target_id, -1), [])
        return ln.target_slot < len(named) and named[ln.target_slot] not in (None, ln.id)

    boundary_out: dict[int, tuple[int, int]] = {}
    for ln in inner.links.values():
        if stale(ln):
            continue
        if ln.origin_id == BOUNDARY_INPUT:
            feed = ext_feed.get(ln.origin_slot)
            if feed is not None and ln.target_id == BOUNDARY_OUTPUT:
                boundary_out[ln.target_slot] = feed  # an input wired straight through
            elif feed is not None and ln.target_id in id_map:
                add_link(feed[0], feed[1], id_map[ln.target_id], ln.target_slot, ln.type)
            # no external feed: an inner widget input keeps its widget value;
            # a non-widget required input stays unconnected (validate reports it)
        elif ln.target_id == BOUNDARY_OUTPUT:
            if ln.origin_id in id_map:
                boundary_out[ln.target_slot] = (id_map[ln.origin_id], ln.origin_slot)
        elif ln.origin_id in id_map and ln.target_id in id_map:
            add_link(
                id_map[ln.origin_id], ln.origin_slot,
                id_map[ln.target_id], ln.target_slot, ln.type,
            )

    # rewire external consumers of the instance's outputs to the inner producer
    def_outputs = sg.get("outputs") or []
    for k, out_slot in enumerate(inst.outputs):
        b = next(
            (i for i, o in enumerate(def_outputs) if o.get("name") == out_slot.name), k
        )
        producer = boundary_out.get(b)
        for lid in list(out_slot.links):
            ext = flat.links.get(lid)
            if ext is None:
                continue
            if producer is None:
                # no inner producer for this boundary output: drop the dangler
                diagnostics.append({
                    "subgraph": name,
                    "inner_node_id": ext.origin_id,
                    "output_slot": ext.origin_slot,
                    "reason": "boundary output has no connected producer in parent workflow",
                })
                flat.links.pop(lid, None)
                tgt = flat.nodes.get(ext.target_id)
                if (
                    tgt is not None
                    and ext.target_slot < len(tgt.inputs)
                    and tgt.inputs[ext.target_slot].link == lid
                ):
                    tgt.inputs[ext.target_slot].link = None
                continue
            ext.origin_id, ext.origin_slot = producer
            pnode = flat.nodes[producer[0]]
            if producer[1] < len(pnode.outputs):
                pnode.outputs[producer[1]].links.append(lid)
        # rewired consumer links no longer belong to the instance, so
        # remove_node's link sweep below must not see them here
        out_slot.links = []
    flat.remove_node(inst.id)
