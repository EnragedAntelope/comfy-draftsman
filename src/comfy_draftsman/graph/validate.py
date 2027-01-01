"""Workflow validation against the live instance's node catalog.

Because object_info comes from the running ComfyUI, combo choices embed the
actual model files present on disk - so combo membership checks double as
"is this model installed" checks. Findings carry fix suggestions, which makes
this the engine behind both validate_workflow and diagnose_workflow.
"""

from __future__ import annotations

import difflib
import re
from itertools import islice
from typing import Any

from ..knowledge import detect_family_from_filename
from . import widgets as w
from .model import (
    MODE_BYPASS,
    MODE_MUTE,
    MODE_NORMAL,
    PRIMITIVE_TYPE,
    VIRTUAL_TYPES,
    Node,
    Workflow,
    is_frontend_only,
    types_compatible,
)

# A combo's option list is authoritative when we can trust the /object_info
# snapshot: either it lists on-disk files (an "is this installed" check) or it
# belongs to a core node (baked enums like sampler_name/scheduler). Third-party
# nodes commonly repopulate their combos client-side (wildcard/LoRA/style
# pickers), so a saved value absent from their snapshot isn't necessarily wrong.

# How many disabled node ids to name in the single collapsed `node-disabled`
# note; the rest are counted. The full list is always in its `node_ids` field.
_DISABLED_IDS_SHOWN = 12


_ANNOTATED_FILE_RE = re.compile(r"^.+ \[(input|output|temp)\]$")


def _annotated_upload(spec: Any, value: Any) -> bool:
    """``"sub/file.png [output]"`` or ``"sub/file.png"`` on an upload combo
    (LoadImage & kin): ComfyUI's own VALIDATE_INPUTS accepts both, though the
    combo lists only the input folder's root (upload_image(subfolder=) files)."""
    opts = spec[1] if isinstance(spec, list | tuple) and len(spec) > 1 else None
    return (
        isinstance(value, str)
        and isinstance(opts, dict)
        and any(k.endswith("_upload") and opts[k] for k in opts)
        and (
            _ANNOTATED_FILE_RE.match(value) is not None
            or ("/" in value and ".." not in value and not value.startswith("/"))
        )
    )


_looks_like_file_combo = w.looks_like_file_combo
_is_custom_node = w.is_custom_node


def _upload_combo(spec: Any) -> bool:
    """An image_upload-style combo (LoadImage, LoadImageExtended): it lists the
    input folder, so a missing file is genuinely missing."""
    opts = spec[1] if isinstance(spec, list | tuple) and len(spec) > 1 else None
    return isinstance(opts, dict) and any(k.endswith("_upload") and opts[k] for k in opts)


def _authoritative_combo(
    class_type: str, choices: list[Any], object_info: dict[str, Any], spec: Any = None
) -> bool:
    """Whether a combo-membership failure should block (error) rather than warn:
    on-disk file listings always (model files, upload combos), and any combo on
    a core node. A pack's image combo WITHOUT an upload flag (Impact's
    ImageReceiver, filled at run time) stays advisory."""
    return (
        _looks_like_file_combo(choices)
        or _upload_combo(spec)
        or not _is_custom_node(class_type, object_info)
    )


def _editor_fills(class_type: str, spec: Any) -> bool:
    """An empty option list that says nothing about the value: only the editor knows
    the options (CustomCombo's own, LoadImageOutput's `remote` listing). Any other
    empty list is a folder with no file in it, and ComfyUI rejects every value."""
    opts = spec[1] if isinstance(spec, list | tuple) and len(spec) > 1 else None
    return class_type == "CustomCombo" or (isinstance(opts, dict) and bool(opts.get("remote")))


def _step_aligned(value: float, min_val: float, step: float) -> bool:
    """True if ``value`` sits on the widget's step grid. Accepts alignment to
    origin 0 OR to ``min``: a schema often sets ``min`` to a tiny epsilon (e.g.
    0.0001, meaning ">0") that would otherwise offset the whole grid and reject
    every normal value. Tolerance is step-relative to survive float error."""
    if step is None or step <= 0:
        return True
    for origin in {0.0, float(min_val or 0)}:
        k = round((value - origin) / step)
        if abs(origin + k * step - value) <= step * 1e-4:
            return True
    return False


def _finding(
    level: str, code: str, message: str, node_id: int | None = None, **extra: Any
) -> dict[str, Any]:
    finding: dict[str, Any] = {"level": level, "code": code, "message": message}
    if node_id is not None:
        finding["node_id"] = node_id
    finding.update(extra)
    return finding


def _bypass_hint(wf: Workflow, node: Node, object_info: dict[str, Any]) -> str:
    """'or bypass it' when every consumer of this node takes it on an OPTIONAL
    input - bypassing then just leaves those inputs empty for a test render."""
    targets = [wf.links[lid] for out in node.outputs for lid in out.links if lid in wf.links]
    for link in targets:
        consumer = wf.nodes.get(link.target_id)
        if consumer is None or link.target_slot >= len(consumer.inputs):
            return ""
        optional = (object_info.get(consumer.type) or {}).get("input", {}).get("optional") or {}
        if consumer.inputs[link.target_slot].name not in optional:
            return ""
    return (
        ". Its output only feeds optional inputs, so bypassing it (set_mode 4) "
        "runs test renders without it"
    ) if targets else ""


_combo_choices = w.combo_choices


_TYPE_WORDS = {"INT": "an integer", "FLOAT": "a number", "STRING": "a string", "BOOLEAN": "true/false"}


def widget_type_problem(input_name: str, spec: Any, value: Any) -> str | None:
    """'expects X, got Y' when ``value`` is the wrong Python type for the widget."""
    # widgetType, not the io type: a union like "FLOAT,INT" names no single
    # checkable kind, but its widgetType ("FLOAT") does
    kind = w.widget_kind(spec)
    ok = {
        "INT": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "FLOAT": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
        "STRING": lambda v: isinstance(v, str),
        "BOOLEAN": lambda v: isinstance(v, bool),
    }.get(kind) if isinstance(kind, str) else None
    if ok is None or ok(value):
        return None
    return f"'{input_name}' expects {_TYPE_WORDS[kind]}, got {type(value).__name__} {value!r}"


def _coerces(kind: Any, value: Any) -> bool:
    """Whether ComfyUI's queue-time cast (int()/float()/str()/bool() in
    execution.validate_inputs) accepts the value - then it runs, just not as meant."""
    try:
        {"INT": int, "FLOAT": float}.get(kind, str)(value)
    except (TypeError, ValueError):
        return False
    return True


def _name_alikes(value: Any, choices: list[Any], n: int) -> list[str]:
    """difflib matches; for a file list only ones sharing the file name's first
    word and not known to be another model family, since a merely similar name is
    another model (a missing Ideogram UNet once got a krea2 one as its closest,
    a missing H3 image model the H3 video one)."""
    names = [str(c) for c in choices]
    if not _looks_like_file_combo(choices):
        return difflib.get_close_matches(str(value), names, n=n, cutoff=0.4)

    def lead(s: str) -> str:
        return re.split(r"[_\-. ]", re.split(r"[\\/]", s)[-1].lower(), maxsplit=1)[0]

    same_lead = [c for c in names if lead(c) == lead(str(value))]
    if not same_lead:
        return []
    family = detect_family_from_filename(str(value))[0]
    close = difflib.get_close_matches(str(value), same_lead, n=len(same_lead), cutoff=0.4)
    alike = (c for c in close if not family or detect_family_from_filename(c)[0] in (None, family))
    return list(islice(alike, n))


def listed_spelling(
    class_type: str,
    input_name: str,
    value: Any,
    object_info: dict[str, Any],
    widgets_values: Any = None,
    socket_names: set[str] | None = None,
) -> Any:
    """A file path written with the other separator ('ideogram/x.safetensors'
    where Windows lists 'ideogram\\x.safetensors'), or a file name the combo
    lists once under a subfolder (a template's 'x.safetensors' kept as
    'flux/x.safetensors'), as the combo lists it; any other value comes back
    unchanged. ComfyUI matches combo values exactly."""
    if not isinstance(value, str) or class_type not in object_info:
        return value
    try:
        spec = w.widget_specs(class_type, object_info, widgets_values, socket_names).get(input_name)
    except (ValueError, KeyError):
        return value
    choices = _combo_choices(spec) if spec is not None else None
    if not choices or value in choices:
        return value
    for alt in (value.replace("/", "\\"), value.replace("\\", "/")):
        if alt in choices:
            return alt
    if _looks_like_file_combo(choices):
        base = re.split(r"[/\\]", value)[-1]
        same = [c for c in choices if isinstance(c, str) and re.split(r"[/\\]", c)[-1] == base]
        if len(same) == 1:  # two same-named files in different folders: no guess
            return same[0]
    return value


def check_widget_value(
    class_type: str,
    input_name: str,
    value: Any,
    object_info: dict[str, Any],
    widgets_values: Any = None,
    socket_names: set[str] | None = None,
) -> str | None:
    """Actionable error string if ``value`` is invalid for this widget, else
    None. Used by edit ops to reject made-up values at WRITE time - validate()
    catches the same problems later, but late feedback wastes a round trip.
    Widget-NAME checks live in set_widget/add_node; unknown names pass here.

    ``socket_names`` (an existing node's declared sockets) makes custom
    JS-widget inputs visible to the slot walk, so their spec is found and the
    positions of the widgets after them line up. Omit it for a fresh node."""
    if class_type not in object_info or input_name.endswith(w.SYNTHETIC_SUFFIXES):
        return None
    spec = w.widget_specs(class_type, object_info, widgets_values, socket_names).get(
        input_name
    )
    if spec is None:
        return None
    if value is None:
        return (
            f"'{input_name}' cannot be null - the ComfyUI editor crashes on null "
            "widget values (empty string is fine)"
        )
    choices = _combo_choices(spec)
    if choices is not None and (choices or not _editor_fills(class_type, spec)):
        if value in choices or _annotated_upload(spec, value):
            return None
        # A value absent from a non-authoritative combo (a third-party node that
        # populates its own list client-side: wildcard/LoRA/style picker) is most
        # likely legitimate - don't reject the write. validate() still surfaces it
        # as a non-blocking warning; core enums and file lists stay strict.
        if not _authoritative_combo(class_type, choices, object_info, spec):
            return None
        if not choices:
            return (
                f"'{input_name}' = {value!r} can't run here: this instance has no file to list for it. "
                "Add the file first (the list is cached - validate_workflow refreshes it), or pass "
                '"force": true to build the graph without it'
            )
        close = _name_alikes(value, choices, 3)
        listing = (
            f"close matches: {close}" if close else f"e.g. {[str(c) for c in choices[:8]]}"
        )
        browse = (
            f"; browse all {len(choices)} via get_node_info('{class_type}', "
            "choices_filter=...)"
            if len(choices) > 8
            else ""
        )
        return (
            f"'{input_name}' = {value!r} is not an available option on this "
            f"instance - {listing}{browse}. Only listed values run; "
            '"force": true overrides if you know better'
            + ("; don't swap in a name-alike LoRA - bypass the loader (set_mode 4) instead, unless it "
               "is clip-only (strength_model 0) and a downstream node needs it: then download it"
               if "lora" in input_name.lower() else "")
            + (
                "; file lists are cached - validate_workflow refreshes them if the file was just added"
                if _looks_like_file_combo(choices) else ""
            )
        )
    if problem := widget_type_problem(input_name, spec, value):
        return problem
    opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    if isinstance(value, int | float) and not isinstance(value, bool):
        low, high = opts.get("min"), opts.get("max")
        if (low is not None and value < low) or (high is not None and value > high):
            return f"'{input_name}' = {value} is outside the allowed range [{low}, {high}]"
        # no step check here: ComfyUI's /prompt checks only min/max, and real
        # workflows run off-step values (denoise 0.999); validate() notes them
    return None


def check_primitive_value(
    wf: Workflow, node: Node, value: Any, object_info: dict[str, Any]
) -> str | None:
    """Actionable error string if a PrimitiveNode's value is invalid for the
    widget(s) it mirrors, else None.

    A primitive's value is checked HERE and nowhere else: ``to_api`` inlines it
    into its consumer's input, and the consumer's own widget check is skipped
    because that slot is *connected*. Reuses ``check_widget_value``, so the same
    confidence gate applies - a client-populated third-party combo doesn't block.
    """
    for _spec, target, name in wf.primitive_targets(node.id, object_info):
        problem = check_widget_value(
            target.type,
            name,
            value,
            object_info,
            target.widgets_values,
            {s.name for s in target.inputs},
        )
        if problem:
            return f"drives {target.type} #{target.id}.{name}: {problem}"
    return None


def _autogrow_findings(
    wf: Workflow, node: Node, marker: str, template: dict[str, Any]
) -> list[dict[str, Any]]:
    """Check an autogrow container: at least `min` of its synthesized sockets must
    be wired. Gaps are fine - the backend collects whichever names the prompt
    carries, so `image0` + `image2` runs exactly as written and needs no
    renumbering (`Autogrow._expand_schema_for_dynamic`)."""
    names = template["names"]
    wired = [
        n
        for n in names
        # either spelling counts: an imported graph carries whatever the frontend
        # wrote, a draftsman-authored one carries the dotted API name
        for slot in (node.input_by_name(n) or node.input_by_name(f"{marker}.{n}"),)
        # a muted source or a bypassed dead end is omitted from the prompt, so it fills nothing
        if slot is not None and slot.link is not None
        and (origin := _source_origin(wf, slot)) is not None and wf.nodes[origin[0]].mode != MODE_MUTE
    ]
    if len(wired) >= template["min"]:
        return []
    return [
        _finding(
            "error",
            "autogrow-underfilled",
            f"{node.type} #{node.id}: '{marker}' needs at least {template['min']} "
            f"connected input(s), has {len(wired)}. It is a growing socket list, "
            f"not a single socket - connect to "
            f"{[f'{marker}.{n}' for n in names[:3]]}"
            + (f" … up to '{marker}.{names[-1]}'" if len(names) > 3 else "")
            + ". Gaps are allowed; the numbering never needs to be contiguous",
            node.id,
            input=marker,
        )
    ]


def _source_origin(wf: Workflow, slot: Any) -> tuple[int, int] | None:
    """Real producer behind a wired slot (it may be muted); None for a bypassed dead
    end. to_api omits both exactly as the frontend does at queue time."""
    link = wf.links.get(slot.link)
    return None if link is None else wf._trace_origin(link.origin_id, link.origin_slot, 0, slot.type)


def _connected_source_finding(
    wf: Workflow, node: Node, input_label: str, slot: Any, required: bool = True
) -> dict[str, Any] | None:
    """A wired slot whose source is a MUTED node, or resolves to nothing: `to_api`
    leaves the input out, as the browser does. That breaks a REQUIRED input; an
    optional one just runs empty, so there it is a warning."""
    origin = _source_origin(wf, slot)
    if origin is None:
        if not required:
            return _finding(
                "warning",
                "dead-input-source",
                f"{node.type} #{node.id}: optional input '{input_label}' is fed by a "
                "bypassed dead end, so it is left empty for this run. Fine if "
                "intended (a bypassed optional image); otherwise unbypass its source",
                node.id,
                input=input_label,
            )
        return _finding(
            "error",
            "dead-input-source",
            f"{node.type} #{node.id}: input '{input_label}' is wired but the chain "
            "feeding it resolves to nothing - a bypassed node passes its input "
            "through, so a bypassed node with that input unconnected forwards a "
            "hole. Connect the upstream source, or unbypass the node that should "
            "produce this value",
            node.id,
            input=input_label,
        )
    src = wf.nodes.get(origin[0])
    if src is not None and src.mode == MODE_MUTE:
        if not required:
            return _finding(
                "warning",
                "muted-input-source",
                f"{node.type} #{node.id}: optional input '{input_label}' is fed by muted "
                f"node #{src.id} ({src.type}), so it is left empty for this run. Fine if "
                f"intended; otherwise unmute #{src.id} (set_mode 0)",
                node.id,
                input=input_label,
            )
        return _finding(
            "error",
            "muted-input-source",
            f"{node.type} #{node.id}: input '{input_label}' is fed by muted node "
            f"#{src.id} ({src.type}) - a muted node is dropped from the prompt, so "
            "this required input arrives empty and ComfyUI rejects the node. "
            f"Unmute #{src.id} (set_mode 0), "
            "disconnect the input, or rewire it to an active source",
            node.id,
            input=input_label,
        )
    return None


def _autogrow_source_findings(
    wf: Workflow, node: Node, marker: str, template: dict[str, Any]
) -> list[dict[str, Any]]:
    """Each wired synthesized socket of an autogrow container needs the same
    dead/muted-source check as an ordinary slot. The marker name itself is never
    a real socket on the node, so neither the required nor optional loop's
    by-name lookup ever reaches these - they have to be walked separately."""
    findings: list[dict[str, Any]] = []
    for n in template["names"]:
        slot = node.input_by_name(n) or node.input_by_name(f"{marker}.{n}")
        if slot is None or slot.link is None:
            continue
        # each socket is optional; _autogrow_findings errors if dead ones underfill `min`
        finding = _connected_source_finding(wf, node, f"{marker}.{n}", slot, required=False)
        if finding is not None:
            findings.append(finding)
    return findings


def _primitive_findings(
    wf: Workflow, object_info: dict[str, Any]
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for node in wf.nodes.values():
        if node.type != PRIMITIVE_TYPE or node.mode in (MODE_MUTE, MODE_BYPASS):
            continue
        if not wf.primitive_targets(node.id, object_info):
            # harmless to the run (to_api drops virtual nodes), but it has no type
            # and drives nothing - so a warning, not a blocking error
            findings.append(
                _finding(
                    "warning",
                    "primitive-unbound",
                    f"PrimitiveNode #{node.id} drives no widget, so it has no type and "
                    "does nothing. Connect it to a widget input (it then mirrors that "
                    "socket's type) or remove it",
                    node.id,
                )
            )
            continue
        value = (
            node.widgets_values[0]
            if isinstance(node.widgets_values, list) and node.widgets_values
            else None
        )
        problem = check_primitive_value(wf, node, value, object_info)
        if problem:
            findings.append(
                _finding(
                    "error",
                    "primitive-value-invalid",
                    f"PrimitiveNode #{node.id} {problem}",
                    node.id,
                )
            )
    return findings


def _schema_output_type(
    node: Node, slot_index: int, object_info: dict[str, Any]
) -> str:
    """An output slot's type, preferring the live schema over the stored slot: a
    workflow saved against an older version of a pack can carry a type the node
    no longer declares."""
    outs = (object_info.get(node.type) or {}).get("output") or []
    if isinstance(outs, list) and 0 <= slot_index < len(outs):
        return str(outs[slot_index])
    if 0 <= slot_index < len(node.outputs):
        return node.outputs[slot_index].type
    return "*"


def _schema_input_type(node: Node, slot: Any, object_info: dict[str, Any]) -> str:
    """An input slot's type from the live schema, with any combo flavour reported
    as COMBO (what the frontend types a converted combo widget as)."""
    schema = object_info.get(node.type)
    if schema is not None:
        wanted = slot.widget_name or slot.name
        for name, spec in w._iter_schema_inputs(schema):
            if name != wanted:
                continue
            if w.combo_choices(spec) is not None:
                return "COMBO"
            kind = spec[0] if isinstance(spec, list | tuple) and spec else spec
            return str(kind)
    return slot.type


def _link_type_findings(
    wf: Workflow, object_info: dict[str, Any]
) -> list[dict[str, Any]]:
    """Mirror ComfyUI's executor type check on every wire.

    The server answers ``return_type_mismatch``, queues the prompt anyway, and
    executes only the rest of the graph - so a mistyped wire reads as a run that
    "succeeded" with missing outputs. Nothing else in draftsman checked link
    types at all, which is how a STRING wired into a COMBO widget validated
    clean. Virtual endpoints (Reroute/PrimitiveNode) adopt their neighbour's type
    and disabled nodes never run, so both are skipped.
    """
    findings: list[dict[str, Any]] = []
    for link in sorted(wf.links.values(), key=lambda x: x.id):
        origin, target = wf.nodes.get(link.origin_id), wf.nodes.get(link.target_id)
        if origin is None or target is None:
            continue
        if origin.type in VIRTUAL_TYPES or target.type in VIRTUAL_TYPES:
            continue
        if origin.type not in object_info or target.type not in object_info:
            continue  # missing-node-class already reports this
        if origin.mode != MODE_NORMAL or target.mode != MODE_NORMAL:
            continue
        if link.target_slot >= len(target.inputs):
            continue
        slot = target.inputs[link.target_slot]
        out_type = _schema_output_type(origin, link.origin_slot, object_info)
        in_type = _schema_input_type(target, slot, object_info)
        if types_compatible(out_type, in_type):
            continue
        findings.append(
            _finding(
                "error",
                "link-type-mismatch",
                f"{origin.type} #{origin.id} ({out_type}) -> {target.type} #{target.id}"
                f".{slot.name} ({in_type}): ComfyUI rejects this wire at queue time "
                "(return_type_mismatch) and runs only the rest of the graph. "
                + (
                    "Drive a COMBO widget with set_widget, or with a PrimitiveNode "
                    "(it mirrors the socket's type and can cycle it via "
                    "control_after_generate)"
                    if in_type == "COMBO"
                    else "Rewire it to a source of the expected type"
                ),
                target.id,
                input=slot.name,
            )
        )
    return findings


def validate(wf: Workflow, object_info: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate a workflow; subgraph instances are flattened first so inner
    nodes get the same checks, with findings carrying subgraph provenance."""
    from .subgraph import flatten, has_subgraph_instances, held_at

    if not has_subgraph_instances(wf):
        return _validate_nodes(wf, object_info)
    try:
        flat, provenance, diagnostics = flatten(wf, object_info)
    except ValueError as e:
        findings = _validate_nodes(wf, object_info)
        findings.append(
            _finding(
                "error",
                "subgraph-flatten-failed",
                f"could not flatten subgraph instances for validation/run: {e}",
            )
        )
        return findings
    findings = _validate_nodes(flat, object_info)
    for d in diagnostics:
        findings.append(
            _finding(
                "warning",
                "subgraph-missing-inner-inputs",
                f"subgraph '{d['subgraph']}': inner node #{d.get('inner_node_id', '?')} "
                f"dropped boundary link ({d.get('reason', 'unknown')}); "
                "the node may be missing its inputs/outputs arrays",
                d.get("inner_node_id"),
                subgraph=d.get("subgraph"),
            )
        )

    def saved_id(match: re.Match[str]) -> str:
        # an expanded node's id exists only in this flattened copy, and shifts when a
        # top-level node is added; "instance:inner" can be found in the file
        origin = provenance.get(int(match.group(1)))
        return f"#{origin['path']}" if origin else match.group(0)

    seen: dict[str, Any] = {}
    for f in findings:
        f["message"] = re.sub(r"#(\d+)\b", saved_id, f["message"])
        origin = provenance.get(f.get("node_id", -1))
        if origin:
            f["subgraph"] = origin["subgraph"]
            f["inner_node"] = origin["path"]
            # The remedy must name a real op. This tail used to read "edit_workflow
            # can't reach inside; rebuild flat to change it", which is false at
            # depth 1 - the *_in_definition ops exist - and cost a live session a
            # hand-rebuild of a 14-node graph to fix one wrong model path. Only
            # a nested/unparseable definition earns "rebuild flat" (see
            # subgraph.flatten's `editable`).
            held = held_at(wf, origin["path"], f["input"], seen) if f.get("input") else None
            if held is not None:
                # its value is not in the definition: a definition-scoped op can't fix it
                f["message"] += f" [set on subgraph node #{held[0]}: set_widget node_id={held[0]}, input={held[1]!r}]"
            elif origin.get("editable"):
                # the two ids an edit_workflow *_in_definition op needs. Kept as
                # structured fields, not prose: the how-to sentence belongs once
                # per result (server._subgraph_edit_hint), not on every finding.
                f["definition_id"] = origin["definition"]
                f["inner_node_id"] = origin["inner_id"]
                f["message"] += (
                    f" [inner node #{origin['inner_id']} of subgraph "
                    f"'{origin['subgraph']}' - editable in place]"
                )
            else:
                f["message"] += (
                    f" [inner node {origin['path']} of subgraph "
                    f"'{origin['subgraph']}', nested deeper than edit_workflow's "
                    "*_in_definition ops can parse; rebuild flat to change it]"
                )
    defs = wf.subgraph_defs()
    for node in wf.nodes.values():
        sg = defs.get(node.type)
        if sg is not None and node.mode == MODE_NORMAL:
            findings.append(
                _finding(
                    "info",
                    "subgraph-instance",
                    f"node #{node.id} is an instance of subgraph "
                    f"'{sg.get('name', node.type)}' - flattened automatically at "
                    "validate/run time; its inner findings (if any) are listed above",
                    node.id,
                    subgraph=sg.get("name"),
                )
            )
    return findings


def _merge_mismatches(node: Node, found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A node whose values all moved one slot yields a mismatch per widget; past
    two, one finding naming them reads better than a wall of near-duplicates."""
    if len(found) <= 2:
        return found
    errors = [f for f in found if f["level"] == "error"]
    names = [f["input"] for f in found]
    return [
        _finding(
            "error" if errors else "warning",
            "widget-type-mismatch",
            f"{node.type} #{node.id}: {len(found)} widgets hold a value of the wrong type "
            f"({', '.join(names[:6])}{', ...' if len(names) > 6 else ''}) - its saved values "
            "no longer line up with its current parameters; re-set each with set_widget",
            node.id,
            inputs=names,
            **({"headless": True} if errors and all(f.get("headless") for f in errors) else {}),
        )
    ]


def _validate_nodes(wf: Workflow, object_info: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    disabled: list[int] = []
    for node in wf.nodes.values():
        if node.type in VIRTUAL_TYPES:
            continue
        schema = object_info.get(node.type)
        if schema is None:
            subgraph = wf.subgraph_defs().get(node.type)
            if subgraph is None and is_frontend_only(node, object_info):
                continue  # display-only (rgthree Label): never reaches /prompt
            if subgraph is not None:
                # reached only for muted/bypassed instances (never executed) or
                # when flattening failed - active instances validate flattened
                findings.append(
                    _finding(
                        "warning",
                        "subgraph-instance",
                        f"node #{node.id} is an instance of subgraph "
                        f"'{subgraph.get('name', node.type)}' "
                        f"({len(subgraph.get('nodes', []) or [])} inner nodes), "
                        "left unflattened here (muted/bypassed or malformed "
                        "definition) - its internals aren't validated",
                        node.id,
                        subgraph=subgraph.get("name"),
                    )
                )
                continue
            findings.append(
                _finding(
                    "error",
                    "missing-node-class",
                    f"node #{node.id}: class '{node.type}' is not installed on this "
                    "instance - resolve it via the Comfy Registry (resolve_missing_nodes)",
                    node.id,
                    class_type=node.type,
                )
            )
            continue

        # Muted (mode 2) and bypassed (mode 4) nodes are dropped by to_api and
        # never reach ComfyUI, so their own widget values and unconnected inputs
        # cannot break the run - and muting a branch is THE standard way to
        # disable it. Checking them anyway produced blocking errors that refused
        # run_workflow/save_workflow for a graph whose prompt document doesn't
        # even contain those nodes. Collected and reported as ONE finding below
        # (a 25-node muted branch used to emit 25 near-identical notes); what a
        # disabled node does to its *consumers* is checked on the active consumer
        # itself (muted-input-source / dead-input-source).
        if node.mode in (MODE_MUTE, MODE_BYPASS):
            disabled.append(node.id)
            continue

        socket_names = {slot.name for slot in node.inputs}
        slots = w.widget_slot_names(node.type, object_info, node.widgets_values, socket_names)
        saved_names = w.saved_widget_names(node.properties, node.widgets_values, node.type) or []
        unmapped = False
        shifted = False  # the schema's widget count changed: positional values may have moved
        # the pack recorded every value's name: positions can't drift or misalign
        if (
            not saved_names
            and isinstance(node.widgets_values, list)
            and len(node.widgets_values) != len(slots)
        ):
            # dynamic nodes (text concatenators, switches...) declare dozens of
            # optional widgets in their schema but the frontend serializes only
            # the ones in use - a shortfall there is normal, not drift
            optional_widgets = sum(
                1
                for spec in (schema.get("input", {}).get("optional", {}) or {}).values()
                if w.is_widget_input(spec)
            )
            dynamic_short = len(node.widgets_values) < len(slots) and optional_widgets >= 6
            # display/output nodes (ShowText, rgthree "Display Any", preview nodes)
            # stash the text/data they show into widgets_values beyond their declared
            # schema widgets - an overflow there is the norm, not schema drift.
            display_overflow = len(node.widgets_values) > len(slots) and schema.get("output_node")
            surplus = len(node.widgets_values) > len(slots)
            if surplus and not w.positional_mapping_plausible(
                node.type, node.widgets_values, object_info, socket_names
            ):
                # every name would read the wrong value, so per-slot checks
                # below would only add false errors - one finding instead
                findings.append(
                    _finding(
                        "error",
                        "widget-layout-unmapped",
                        f"{node.type} #{node.id}: saved widget values don't line up "
                        "with its schema (the pack's JS adds or reorders widgets), so "
                        "draftsman can't read or set them by name. The saved file works "
                        "in ComfyUI; a headless run can't. Edit with set_widget "
                        "index=N (inspect_workflow shows positions)" + _bypass_hint(wf, node, object_info),
                        node.id,
                        headless=True,
                    )
                )
                unmapped = True
            elif display_overflow or (surplus and node.type in w.LM_JS_INPUTS):
                # expected for display nodes, and LoRA Manager nodes save their own
                # frontend state past the schema - stay silent (pure noise otherwise)
                pass
            elif surplus:
                findings.append(
                    _finding(
                        "info",
                        "widget-count-drift",
                        f"{node.type} #{node.id}: {len(node.widgets_values) - len(slots)} "
                        "saved value(s) past the schema's widgets (pack frontend state, "
                        "or a removed parameter) - ignored",
                        node.id,
                        expected=slots,
                    )
                )
            elif dynamic_short:
                shifted = True  # usually fine, unless a value's type says otherwise
                findings.append(
                    _finding(
                        "info",
                        "widget-count-drift",
                        f"{node.type} #{node.id}: {len(node.widgets_values)} of {len(slots)} "
                        "schema widgets serialized - this node declares many optional "
                        "widgets and serializes only the ones in use; usually harmless",
                        node.id,
                        expected=slots,
                    )
                )
            else:
                shifted = True
                findings.append(
                    _finding(
                        "warning",
                        "widget-count-drift",
                        f"{node.type} #{node.id}: has {len(node.widgets_values)} widget values "
                        f"but current schema expects {len(slots)} ({slots}) - the node's "
                        "parameters changed since this workflow was made. Values are read "
                        "by position, so those after the changed parameter may sit in the "
                        "wrong widget; check each with inspect_workflow and set_widget",
                        node.id,
                        expected=slots,
                    )
                )

        # real widget slots for the current selection, incl. dotted sub-widgets
        # of a dynamic combo's chosen option - so their values get validated too
        specs = w.widget_specs(node.type, object_info, node.widgets_values, socket_names)
        named = w.widgets_to_named(node.type, node.widgets_values, object_info, socket_names)
        if saved_names:
            named = {n: v for n, v in zip(saved_names, node.widgets_values, strict=True) if n in specs}
        elif unmapped:
            named = {}
        mismatches: list[dict[str, Any]] = []
        for name, value in named.items():
            if value is None and not name.endswith(w.SYNTHETIC_SUFFIXES):
                # the frontend runs string replacement over every widget value
                # when queueing, so a null crashes it even if the slot is
                # connected or optional
                findings.append(
                    _finding(
                        "error",
                        "null-widget-value",
                        f"{node.type} #{node.id}: widget '{name}' is null - the ComfyUI "
                        "editor crashes on null widget values (\"Cannot read properties "
                        "of null\"); set a concrete value (empty string is fine)",
                        node.id,
                        input=name,
                    )
                )
                continue
            if name.endswith(w.SYNTHETIC_SUFFIXES) or name not in specs:
                continue
            spec = specs[name]
            slot = node.input_by_name(name)
            if slot is not None and slot.link is not None:
                continue  # connected: widget value is overridden
            shift_hint = (
                " - this node's widget count changed, so values have likely shifted position"
                if shifted else ""
            )
            choices = _combo_choices(spec)
            if (
                choices is not None
                and value not in choices
                and (choices or not _editor_fills(node.type, spec))
                and not _annotated_upload(spec, value)
            ):
                close = _name_alikes(value, choices, 1)
                if choices and not any(type(c) is type(value) for c in choices):
                    # a number/boolean in a list of names is never a client-filled
                    # option: it is a value that belongs to another widget
                    mismatches.append(
                        _finding(
                            # ComfyUI rejects a value outside a list it owns
                            "error" if _authoritative_combo(node.type, choices, object_info, spec) else "warning",
                            "widget-type-mismatch",
                            f"{node.type} #{node.id}: combo '{name}' holds "
                            f"{type(value).__name__} {value!r}, not one of its options"
                            f"{shift_hint}",
                            node.id,
                            input=name,
                        )
                    )
                elif _authoritative_combo(node.type, choices, object_info, spec) and "lora" in name.lower():
                    # a name-alike LoRA can swap style or content entirely (a style
                    # LoRA once got an NSFW one as its "closest"): never suggest one
                    clip_only = named.get("strength_model") == 0 and named.get("strength_clip") not in (None, 0)
                    findings.append(
                        _finding(
                            "error",
                            "invalid-combo-value",
                            f"{node.type} #{node.id}: LoRA {value!r} is not installed - "
                            + ("it is clip-only (strength_model 0), so it changes how a downstream "
                               "node reads text (a magic-prompt or prompt-rewrite node) and that node "
                               "needs it: download it (the template's model note links it), or turn "
                               "off the feature that uses it - bypassing the loader alone breaks it"
                               if clip_only else
                               "a LoRA is optional, so bypass this loader (set_mode 4; model/clip pass "
                               "through) or pick a replacement yourself from list_models('loras')"),
                            node.id,
                            input=name,
                            value=value,
                        )
                    )
                elif _authoritative_combo(node.type, choices, object_info, spec):
                    # on-disk listing or a core node's baked enum: genuinely wrong
                    findings.append(
                        _finding(
                            "error",
                            "invalid-combo-value",
                            f"{node.type} #{node.id}: '{name}' = {value!r} is not available "
                            + (f"- closest installed option: {close[0]!r}" if close else
                               "- list options with get_node_info / list_models" if choices else
                               "- this instance has no file to list for it, so add the file")
                            + ("; upload_image puts a missing image in the input folder"
                               if re.search(r"\.(png|jpe?g|webp)$", str(value), re.IGNORECASE) else ""),
                            node.id,
                            input=name,
                            value=value,
                            suggestion=close[0] if close else None,
                        )
                    )
                elif not choices and w.looks_like_file_combo([value]):
                    # a pack's model loader with an empty folder - unless its own code
                    # fills the list, which only ComfyUI can tell
                    findings.append(
                        _finding(
                            "warning",
                            "combo-value-unlisted",
                            f"{node.type} #{node.id}: '{name}' = {value!r} looks missing - the node lists "
                            "no files on this instance, and ComfyUI then rejects any value unless the pack "
                            "checks it itself",
                            node.id,
                            input=name,
                            value=value,
                        )
                    )
                else:
                    # third-party node that likely fills this combo client-side
                    # (wildcard/LoRA/style picker): advisory, non-blocking -
                    # ComfyUI is the final judge.
                    findings.append(
                        _finding(
                            "info",
                            "combo-value-unlisted",
                            f"{node.type} #{node.id}: '{name}' = {value!r} is not in this "
                            "instance's schema options - fine if this custom node fills the "
                            "list client-side (wildcard/LoRA/style picker); otherwise "
                            "list options with get_node_info",
                            node.id,
                            input=name,
                            suggestion=close[0] if close else None,
                        )
                    )
                continue
            if problem := widget_type_problem(name, spec, value):
                coerces = _coerces(w.widget_kind(spec), value)
                mismatches.append(
                    _finding(
                        # ComfyUI casts what it can: that runs, but not as meant
                        "warning" if coerces else "error",
                        "widget-type-mismatch",
                        f"{node.type} #{node.id}: {problem}"
                        + (shift_hint or (" - ComfyUI would cast it" if coerces else
                                          " - ComfyUI rejects it at queue time"))
                        + ("" if coerces else _bypass_hint(wf, node, object_info)),
                        node.id,
                        input=name,
                        # the run would fail, but a pack whose JS reorders widgets loads
                        # fine in the editor - so it blocks a headless run, not a save
                        **({} if coerces else {"headless": True}),
                    )
                )
                continue
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if isinstance(value, int | float) and not isinstance(value, bool):
                low, high = opts.get("min"), opts.get("max")
                if (low is not None and value < low) or (high is not None and value > high):
                    findings.append(
                        _finding(
                            "error",
                            "out-of-range",
                            f"{node.type} #{node.id}: '{name}' = {value} outside "
                            f"[{low}, {high}]",
                            node.id,
                            input=name,
                        )
                    )
                step = opts.get("step")
                if step is not None and step > 0:
                    min_val = opts.get("min", 0) or 0
                    if not _step_aligned(value, min_val, step):
                        findings.append(
                            _finding(
                                "info",
                                "step-misaligned",
                                f"{node.type} #{node.id}: '{name}' = {value} is off the widget's step "
                                f"{step} - it runs, but the editor may show or round it differently",
                                node.id,
                                input=name,
                            )
                        )
        findings.extend(_merge_mismatches(node, mismatches))

        for name, spec in schema.get("input", {}).get("required", {}).items():
            # base widgets, and custom JS-widget inputs the node didn't serialize
            # as a socket, are populated from widgets_values - not "unconnected"
            if w.is_widget_input(spec) or w._is_custom_widget(name, spec, socket_names):
                continue
            autogrow = w.autogrow_template(spec)
            if autogrow is not None:
                # the marker names a CONTAINER, never a socket - asking whether it
                # is "connected" is a category error, and it produced a blocking
                # error on 56 required markers across a stock instance. What the
                # backend actually requires is the first `min` synthesized slots.
                findings.extend(_autogrow_findings(wf, node, name, autogrow))
                findings.extend(_autogrow_source_findings(wf, node, name, autogrow))
                continue
            slot = node.input_by_name(name)
            if slot is not None and slot.link is not None:
                finding = _connected_source_finding(wf, node, name, slot)
                if finding is not None:
                    findings.append(finding)
                continue
            if slot is not None and slot.link is None and name in saved_names:
                continue  # to_api sends the value the pack recorded by name
            if slot is not None and slot.link is None and slot.widget_name:
                # a custom-typed input the node exposes as a widget-backed slot
                # (carries a `widget` marker): its value is pack-specific frontend
                # JS state (e.g. LoraManager's autocomplete), not a plain scalar
                # the raw /prompt API can send. Driving it headlessly would silently
                # no-op the node's whole branch - so block loudly with the fix.
                kind = spec[0] if isinstance(spec, list | tuple) and spec else spec
                findings.append(
                    _finding(
                        "error",
                        "js-widget-input",
                        f"{node.type} #{node.id}: required input '{name}' (type "
                        f"{kind}) is a custom widget its pack's frontend JS fills in "
                        "the browser; the raw API can't, so a headless run would "
                        "no-op this node's branch. Connect it, or swap this node for "
                        "the pack's plain-STRING variant / a core equivalent"
                        + _bypass_hint(wf, node, object_info),
                        node.id,
                        input=name,
                        headless=True,
                    )
                )
            elif slot is None or slot.link is None:
                findings.append(
                    _finding(
                        "error",
                        "unconnected-input",
                        f"{node.type} #{node.id}: required input '{name}' is not connected",
                        node.id,
                        input=name,
                    )
                )

        # Optional inputs are never required to be wired, but a wired one still
        # reaches to_api the same way a required one does - an optional slot fed
        # by a dead or muted source produces the identical dangling-reference
        # crash. This is the gap that let a live session mute a node feeding
        # ClownsharKSampler_Beta's optional `options_group` autogrow and hit a raw
        # ComfyUI KeyError instead of a validate() rejection: the required-only
        # loop above never even looks at optional specs.
        for name, spec in (schema.get("input", {}).get("optional", {}) or {}).items():
            if w.is_widget_input(spec) or w._is_custom_widget(name, spec, socket_names):
                continue
            autogrow = w.autogrow_template(spec)
            if autogrow is not None:
                findings.extend(_autogrow_findings(wf, node, name, autogrow))
                findings.extend(_autogrow_source_findings(wf, node, name, autogrow))
                continue
            slot = node.input_by_name(name)
            if slot is None or slot.link is None:
                continue  # optional and unwired - nothing to check
            finding = _connected_source_finding(wf, node, name, slot, required=False)
            if finding is not None:
                findings.append(finding)
    findings.extend(_primitive_findings(wf, object_info))
    findings.extend(_link_type_findings(wf, object_info))
    if disabled:
        # one note for the whole set: repeating it per node was pure token cost
        # on a graph with a disabled branch, and said nothing new each time
        shown = ", ".join(f"#{nid}" for nid in sorted(disabled)[:_DISABLED_IDS_SHOWN])
        more = len(disabled) - _DISABLED_IDS_SHOWN
        findings.append(
            _finding(
                "info",
                "node-disabled",
                f"{len(disabled)} node(s) muted/bypassed - skipped at run time and "
                f"not validated: {shown}"
                + (f" (+{more} more)" if more > 0 else "")
                + ". set_mode 0 re-enables one",
                node_ids=sorted(disabled),
            )
        )
    return _unreached_headless(wf, findings, object_info)


def executed_ids(api: dict[str, Any], object_info: dict[str, Any]) -> set[str]:
    """Ids ComfyUI executes: output nodes and their ancestors (it prunes the rest)."""
    todo = [k for k, v in api.items() if (object_info.get(str(v.get("class_type"))) or {}).get("output_node")]
    seen: set[str] = set()
    while todo:
        nid = todo.pop()
        if nid in seen or nid not in api:
            continue
        seen.add(nid)
        todo += [str(v[0]) for v in api[nid]["inputs"].values() if isinstance(v, list) and len(v) == 2]
    return seen


def _unreached_headless(
    wf: Workflow, findings: list[dict[str, Any]], object_info: dict[str, Any]
) -> list[dict[str, Any]]:
    """A headless error on a node no output reaches (its only consumer is
    bypassed or muted) can't break the run: ComfyUI prunes the node. Info, not a block."""
    if not any(f.get("headless") and f["level"] == "error" for f in findings):
        return findings
    try:
        executed = executed_ids(wf.to_api(object_info), object_info)
    except Exception:  # an unbuildable graph reports its own errors
        return findings
    if not executed:
        return findings
    for f in findings:
        if f.get("headless") and f["level"] == "error" and str(f.get("node_id")) not in executed:
            f["level"] = "info"
            f["message"] += (
                " - but no output reaches this node (its consumers are bypassed or muted), "
                "so ComfyUI never runs it"
            )
    return findings
