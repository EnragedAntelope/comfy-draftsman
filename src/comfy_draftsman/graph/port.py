"""Retarget a workflow to a different model family (SDXL -> FLUX/Krea, ...).

Mechanical, knowledge-driven porting:
- sampler settings retuned to the target family's floor (CFG, steps,
  sampler, scheduler)
- loader topology swapped when the family requires it (checkpoint vs
  separate UNET/CLIP/VAE loaders), rewiring all consumers
- latent node class swapped (e.g. EmptyLatentImage -> EmptySD3LatentImage)
- technique nodes (FaceDetailer, ...) retuned from the family's technique
  blocks - detailer settings are family-specific, never universal
- model files picked from what is actually installed; anything that cannot
  be resolved mechanically comes back as an explicit flag for the agent

Subgraphs are ported too, in two stages. Nodes are swapped in each graph: the
top level and every definition in use. Settings are then decided on the
flattened graph, which is what runs, and written where that value is held: the
node itself, the subgraph node that exposes it, or the definition.

Everything the port cannot do safely is reported, never guessed silently.
"""

from __future__ import annotations

import copy
from collections.abc import Set
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import knowledge
from . import widgets as w
from .model import MODE_NORMAL, Workflow
from .subgraph import BOUNDARY_INPUT, flatten, holder
from .validate import _combo_choices

_SAMPLER_WIDGET_MAP = {
    "cfg": ("cfg",),
    "steps": ("steps",),
    "samplers": ("sampler_name",),
    "schedulers": ("scheduler",),
}
_TECHNIQUE_KEY_MAP = {"sampler": "sampler_name"}


@dataclass
class _Level:
    """One graph nodes are swapped in: the top level, or a subgraph definition."""

    graph: Workflow
    definition: str | None = None
    prefix: str = ""  # "57:", the path of the first instance


@dataclass
class _Pick:
    """A value for a node the port added or re-filed, set once the graph is final."""

    definition: str | None
    node_id: int
    name: str
    value: Any


def _levels(wf: Workflow) -> dict[str | None, _Level]:
    defs = wf.subgraph_defs()
    levels: dict[str | None, _Level] = {None: _Level(wf)}
    queue = [levels[None]]
    for level in queue:  # grows as definitions are found
        for node in level.graph.nodes.values():
            if node.type in defs and node.type not in levels:
                sg = defs[node.type]
                graph = Workflow.from_ui({"nodes": sg.get("nodes") or [], "links": sg.get("links") or []})
                levels[node.type] = _Level(graph, node.type, f"{level.prefix}{node.id}:")
                queue.append(levels[node.type])
    return levels


def _instances(levels: dict[str | None, _Level], definition: str) -> list[Any]:
    return [n for level in levels.values() for n in level.graph.nodes.values() if n.type == definition]


def _flat(wf: Workflow, object_info: dict[str, Any]) -> tuple[Workflow, dict[int, dict[str, Any]]]:
    """The graph that runs, with its provenance. Muted and bypassed subgraphs are opened
    as well: an ordinary node is ported whatever its mode."""
    defs = wf.subgraph_defs()
    opened = Workflow.from_ui(copy.deepcopy(wf.to_ui()))
    for node in opened.nodes.values():
        if node.type in defs:
            node.mode = MODE_NORMAL
    for sg in opened.subgraph_defs().values():
        for raw in sg.get("nodes") or []:
            if raw.get("type") in defs:
                raw["mode"] = MODE_NORMAL
    flat, provenance, _ = flatten(opened, object_info)
    return flat, provenance


class _Settings:
    """Reads and writes the settings of the graph that runs, where each is held."""

    def __init__(
        self, wf: Workflow, levels: dict[str | None, _Level], object_info: dict[str, Any],
        changes: list[str], flags: list[str],
    ) -> None:
        self.wf, self.levels, self.object_info = wf, levels, object_info
        self.changes, self.flags = changes, flags
        self.flat, self.provenance = _flat(wf, object_info) if len(levels) > 1 else (wf, {})
        self._seen: dict[str, Any] = {}
        self._written: set[tuple[str, int]] = set()
        self._wired: set[Any] = set()

    def origin(self, node_id: int) -> tuple[str | None, int]:
        """(definition or None, node id there) of a node of the flat graph."""
        at = self.provenance.get(node_id)
        return (at["definition"], at["inner_id"]) if at else (None, node_id)

    def path(self, node_id: int) -> str:
        at = self.provenance.get(node_id)
        return at["path"] if at else str(node_id)

    def _node(self, path: str) -> tuple[str | None, Any]:
        """(definition it is in, the editable node) at ``path``."""
        definition: str | None = None
        *outer, last = map(int, path.split(":"))
        for node_id in outer:
            definition = self.levels[definition].graph.nodes[node_id].type
        return definition, self.levels[definition].graph.nodes[last]

    def set(self, node_id: int, name: str, value: Any) -> bool:
        """Set ``name`` unless the slot or value is unusable. False only when the value
        is not among the combo's choices (so a caller may try the next candidate)."""
        node, object_info = self.flat.nodes[node_id], self.object_info
        if name not in _slots(self.flat, node_id, object_info):
            return True
        if not w.positional_mapping_plausible(
            node.type, node.widgets_values, object_info, {s.name for s in node.inputs}
        ):
            return True  # pack JS misaligned its widgets: no name is usable
        choices = _choices(node.type, name, object_info)
        if choices is not None and value not in choices:
            return False
        path = self.path(node_id)
        slot = node.input_by_name(name)
        link = self.flat.links.get(slot.link) if slot is not None and slot.link is not None else None
        if link is not None:
            source = self.flat.nodes[link.origin_id]
            held = source.widgets_values
            key = (self.origin(node_id), name, self.origin(source.id))  # once per shared definition
            done = source.type.startswith("Primitive") and isinstance(held, list) and held[:1] == [value]
            if not done and key not in self._wired:
                self._wired.add(key)
                self.flags.append(
                    f"{node.type} #{path}: {name} comes from {source.type} "
                    f"#{self.path(source.id)} - set {value!r} there"
                )
            return True
        at = holder(self.wf, path, name, self._seen) if ":" in path else None
        definition, target = self._node(at[0] if at else path)
        graph = self.levels[definition].graph
        old = target.widgets_values[at[1]] if at else graph.get_widget(target.id, name, object_info)
        if old == value:
            return True
        if at:
            target.widgets_values = [*target.widgets_values[: at[1]], value, *target.widgets_values[at[1] + 1:]]
        else:
            graph.set_widget(target.id, name, value, object_info)
        if definition is not None:
            self._written.add((definition, target.id))
        where = f" [on subgraph node #{at[0]}, input {at[2]!r}]" if at else ""
        self.changes.append(f"{node.type} #{path}: {name} {old!r} -> {value!r}{where}")
        return True

    def save(self) -> None:
        """Put the values set inside definitions into the workflow."""
        defs = self.wf.subgraph_defs()
        for definition, node_id in self._written:
            raw = next(raw for raw in defs[definition]["nodes"] if int(raw["id"]) == node_id)
            raw["widgets_values"] = self.levels[definition].graph.nodes[node_id].widgets_values
            raw.pop("widgets_values_named", None)  # the editor would restore the old values from it


def _slots(wf: Workflow, node_id: int, object_info: dict[str, Any]) -> list[str]:
    try:
        return w.widget_slot_names(wf.nodes[node_id].type, object_info)
    except (ValueError, KeyError):
        return []


def _choices(class_type: str, name: str, object_info: dict[str, Any]) -> list[Any] | None:
    sections = object_info.get(class_type, {}).get("input", {})
    spec = sections.get("optional", {}).get(name) or sections.get("required", {}).get(name)
    return _combo_choices(spec) if spec is not None else None


def _matching_files(choices: list[Any], patterns: list[str]) -> list[str]:
    return [
        str(choice)
        for choice in choices
        if any(p.lower() in str(choice).lower().replace("\\", "/") for p in patterns)
    ]


def _retune_samplers(settings: _Settings, guidance: dict[str, Any]) -> None:
    sampling = guidance.get("sampling", {})
    for node in list(settings.flat.nodes.values()):
        category = (settings.object_info.get(node.type, {}).get("category") or "").lower()
        if "sampling" not in category:
            continue
        for knowledge_key, widget_names in _SAMPLER_WIDGET_MAP.items():
            source = sampling.get(knowledge_key)
            if source is None:
                continue
            # a list is ordered best-first (a learned pick leads the floor's), so
            # take the first one this instance actually offers
            candidates = [source["default"]] if isinstance(source, dict) else source
            for widget_name in widget_names:
                for value in candidates:
                    if settings.set(node.id, widget_name, value):
                        break


def _swap_latent_nodes(level: _Level, guidance, object_info, changes) -> None:
    target_class = guidance.get("latent_node")
    if not target_class or target_class not in object_info:
        return
    for node in level.graph.nodes.values():
        if node.type in ("EmptyLatentImage", "EmptySD3LatentImage") and node.type != target_class:
            named = w.widgets_to_named(node.type, node.widgets_values, object_info)
            node.type = target_class
            node.properties["Node name for S&R"] = target_class
            node.widgets_values = w.named_to_widgets(target_class, named, object_info)
            changes.append(f"latent node #{level.prefix}{node.id} -> {target_class}")


def _samples(flat: Workflow, node_id: int, object_info: dict[str, Any]) -> tuple[bool, str]:
    """(is this loader's model the one that makes the image, what uses it instead). Only
    a model that goes to known nodes and never to a sampler is a helper, like SAM3."""
    seen, queue, users = {node_id}, [node_id], []
    for current in queue:
        for out in flat.nodes[current].outputs:
            for link_id in out.links if out.type == "MODEL" else []:
                link = flat.links.get(link_id)
                user = flat.nodes.get(link.target_id) if link is not None else None
                if user is None or user.id in seen:
                    continue
                schema = object_info.get(user.type)
                if schema is None or "sampling" in (schema.get("category") or "").lower() or (
                    "sampler_name" in _slots(flat, user.id, object_info)
                ):
                    return True, ""
                seen.add(user.id)
                queue.append(user.id)
                users.append(user.type)
    return not users, users[-1] if users else ""


def _swap_loader_topology(
    level: _Level, guidance, object_info, changes, flags, skip: Set[tuple[str | None, int]], instances: list[Any],
    boundary: list[Any],
) -> list[_Pick]:
    """Swap this graph's checkpoint loaders. ``instances`` are the subgraph nodes that
    show this definition, and ``boundary`` its inputs."""
    wf, picks = level.graph, []
    loader_nodes = guidance.get("loader_nodes")
    checkpoints = [
        n for n in list(wf.nodes.values())
        if n.type == "CheckpointLoaderSimple" and (level.definition, n.id) not in skip
    ]
    if guidance.get("loader") != "unet_clip_vae" or not loader_nodes:
        if checkpoints and guidance.get("detect"):
            # same topology: swap the checkpoint file to one from the target family
            patterns = guidance["detect"].get("checkpoint_patterns", [])
            matches = _matching_files(_choices("CheckpointLoaderSimple", "ckpt_name", object_info) or [], patterns)
            for ckpt in checkpoints:
                if matches:
                    picks.append(_Pick(level.definition, ckpt.id, "ckpt_name", matches[0]))
                else:
                    flags.append(
                        f"no installed checkpoint matches {guidance['family']} (patterns {patterns}) - "
                        f"download one, then set ckpt_name on #{level.prefix}{ckpt.id}"
                    )
        return picks

    role_for_output = {"MODEL": "model", "CLIP": "clip", "VAE": "vae"}
    for ckpt in checkpoints:
        replacements: dict[str, int] = {}
        top = ckpt.pos[1]
        for role, spec_def in loader_nodes.items():
            class_type = spec_def["class"]
            if class_type not in object_info:
                flags.append(f"loader node '{class_type}' not available on this instance")
                continue
            new_node = wf.add_node(class_type, object_info=object_info)
            new_node.pos = [ckpt.pos[0], top]
            top += new_node.size[1] + 40  # the title bar, and a gap
            label = f"#{level.prefix}{new_node.id}"
            picks += [
                _Pick(level.definition, new_node.id, name, value)
                for name, value in (spec_def.get("widgets") or {}).items()
            ]
            file_widget_patterns: dict[str, list[str]] = {}
            if spec_def.get("file_widget"):
                file_widget_patterns[spec_def["file_widget"]] = spec_def.get("file_patterns", [])
            for widget_name, patterns in (spec_def.get("file_widgets") or {}).items():
                file_widget_patterns[widget_name] = patterns
            for widget_name, patterns in file_widget_patterns.items():
                matches = _matching_files(_choices(class_type, widget_name, object_info) or [], patterns)
                if matches:
                    picks.append(_Pick(level.definition, new_node.id, widget_name, matches[0]))
                    if len(matches) > 1:
                        flags.append(
                            f"{class_type}.{widget_name} ({label}): picked "
                            f"{matches[0]!r} from {len(matches)} candidates - review "
                            f"alternatives: {matches[1:6]}"
                        )
                else:
                    flags.append(
                        f"no installed file matches {patterns} for {class_type}.{widget_name} "
                        f"({label}) - download the {guidance['family']} {role} file and set it"
                    )
            replacements[role] = new_node.id
            changes.append(f"added {class_type} {label} ({role})")

        # hand every consumer of the checkpoint's outputs, the subgraph's own outputs
        # included, to the loader that now makes them
        for out in ckpt.outputs:
            role = role_for_output.get(out.type)
            new_id = replacements.get(role) if role is not None else None
            for link_id in list(out.links):
                link = wf.links.get(link_id)
                if link is None:
                    continue
                if new_id is None:
                    target = wf.nodes.get(link.target_id)
                    what = f"{target.type}.{target.inputs[link.target_slot].name}" if target else "the subgraph's output"
                    flags.append(f"could not rewire {what} (was checkpoint {out.type})")
                    continue
                link.origin_id, link.origin_slot = new_id, 0
                wf.nodes[new_id].outputs[0].links.append(link_id)
                out.links.remove(link_id)
        name = wf.get_widget(ckpt.id, "ckpt_name", object_info)
        if "model" in replacements and (file_widget := loader_nodes["model"].get("file_widget")):
            _hand_over_setting(wf, ckpt, wf.nodes[replacements["model"]], file_widget, object_info, instances, boundary)
        wf.remove_node(ckpt.id)
        changes.append(
            f"replaced CheckpointLoaderSimple #{level.prefix}{ckpt.id} ({name}) with separate loaders"
        )
    return picks


def _hand_over_setting(
    wf: Workflow, ckpt, loader, file_widget: str, object_info, instances: list[Any], boundary: list[Any]
) -> None:
    """Where the subgraph node shows the checkpoint's ckpt_name, let that setting choose
    the new model file, so the model can still be changed from outside. One that also
    names the file of another kind of loader (LTX's audio VAE) stays with that one."""
    slot = ckpt.input_by_name("ckpt_name")
    link = wf.links.get(slot.link) if slot is not None and slot.link is not None else None
    shared = link is not None and any(
        other.origin_id == BOUNDARY_INPUT and other.origin_slot == link.origin_slot
        and (user := wf.nodes.get(other.target_id)) is not None and user.type not in (ckpt.type, loader.type)
        for other in wf.links.values()
    )
    if link is not None and link.origin_id == BOUNDARY_INPUT and not shared:
        new_slot = wf._materialize_widget_input(loader, file_widget, object_info)
        if new_slot is not None:
            new_slot.link, slot.link = link.id, None
            link.target_id, link.target_slot = loader.id, len(loader.inputs) - 1
            # its name is its identity; the label is what the editor shows, and what the
            # editor itself changes when you rename one
            if link.origin_slot < len(boundary) and boundary[link.origin_slot].get("label") in (None, "", "ckpt_name"):
                boundary[link.origin_slot]["label"] = file_widget
    for inst in instances:  # an older file names the inner node instead
        pairs = (inst.properties or {}).get("proxyWidgets")
        if isinstance(pairs, list):
            old = [str(ckpt.id), "ckpt_name"]
            inst.properties["proxyWidgets"] = [
                [str(loader.id), file_widget] if isinstance(p, list) and [str(x) for x in p[:2]] == old else p
                for p in pairs
            ]


def _flag_kept_loaders(settings: _Settings, guidance: dict[str, Any], picked: set[tuple[str | None, int]]) -> None:
    """A separate model loader is never swapped: say which still hold another family's file."""
    model = (guidance.get("loader_nodes") or {}).get("model") or {}
    patterns = [*((guidance.get("detect") or {}).get("checkpoint_patterns") or []), *(model.get("file_patterns") or [])]
    kept: dict[str, str] = {}
    for node in settings.flat.nodes.values():
        if node.type != "UNETLoader" or settings.origin(node.id) in picked:
            continue
        name = settings.flat.get_widget(node.id, "unet_name", settings.object_info)
        if _matching_files([name], patterns) or not _samples(settings.flat, node.id, settings.object_info)[0]:
            continue
        kept.setdefault(str(name), settings.path(node.id))
    if kept:
        files = ", ".join(f"#{path} {name!r}" for name, path in kept.items())
        settings.flags.append(
            f"still loads the old model: {files} - separate loaders are not swapped; "
            f"set {guidance['family']} files for the model, text encoder and VAE"
        )


def _retune_techniques(settings: _Settings, guidance: dict[str, Any]) -> None:
    changes = settings.changes
    for technique, values in (guidance.get("techniques") or {}).items():
        if not isinstance(values, dict):
            continue
        compact = technique.replace("_", "")
        for node in list(settings.flat.nodes.values()):
            if compact not in node.type.lower().replace("_", ""):
                continue
            for key, value in values.items():
                if key in ("note",):
                    continue
                before = len(changes)
                settings.set(node.id, str(_TECHNIQUE_KEY_MAP.get(key, key)), value)
                if len(changes) > before:
                    changes[-1] += f" [technique {technique}]"


def port_workflow(
    wf: Workflow,
    target_family: str,
    object_info: dict[str, Any],
    learned_dir: Path | str | None = None,
) -> dict[str, Any]:
    try:
        guidance = knowledge.get_guidance(target_family, learned_dir=learned_dir)
    except KeyError:
        return {
            "target_family": target_family,
            "changes": [],
            "flags": [],
            "error": f"no knowledge for family '{target_family}'",
            "families": knowledge.list_families(learned_dir),
            "hint": (
                "research this family's loader topology + sampling online, then "
                "record_learning it (include a 'detect' block so it's recognized "
                "next time). Re-run port_workflow afterwards, or wire it manually "
                "with edit_workflow using get_model_guidance for settings."
            ),
        }
    changes: list[str] = []
    flags: list[str] = []

    levels = _levels(wf)
    try:
        before = _Settings(wf, levels, object_info, changes, flags)
    except ValueError as exc:  # a definition that can't be opened can't run either
        flags.append(f"subgraphs not ported: {exc}")
        levels = {None: levels[None]}
        before = _Settings(wf, levels, object_info, changes, flags)
    sampled: set[tuple[str | None, int]] = set()  # by any instance of the definition
    helpers: dict[tuple[str | None, int], str] = {}
    for node in before.flat.nodes.values():
        if node.type == "CheckpointLoaderSimple":
            samples, user = _samples(before.flat, node.id, object_info)
            if samples:
                sampled.add(before.origin(node.id))
            else:
                helpers.setdefault(before.origin(node.id), f"#{before.path(node.id)} alone: its model feeds {user}")
    skip = helpers.keys() - sampled
    flags += [f"left CheckpointLoaderSimple {helpers[key]}, not a sampler" for key in helpers if key in skip]

    picks: list[_Pick] = []
    defs = wf.subgraph_defs()
    for definition, level in levels.items():
        done = len(changes)
        picks += _swap_loader_topology(
            level, guidance, object_info, changes, flags, skip,
            _instances(levels, definition) if definition else [], defs[definition].get("inputs") or [] if definition else [],
        )
        _swap_latent_nodes(level, guidance, object_info, changes)
        if definition and len(changes) > done:
            wf.update_subgraph(definition, level.graph)

    settings = _Settings(wf, levels, object_info, changes, flags)
    for pick in picks:
        for node in list(settings.flat.nodes.values()):
            if settings.origin(node.id) == (pick.definition, pick.node_id):
                settings.set(node.id, pick.name, pick.value)
    _flag_kept_loaders(settings, guidance, {(p.definition, p.node_id) for p in picks})
    _retune_samplers(settings, guidance)
    _retune_techniques(settings, guidance)
    settings.save()

    if "guidance" in guidance.get("sampling", {}) and not any(
        n.type == "FluxGuidance" for n in settings.flat.nodes.values()
    ):
        flags.append(
            "this family uses a guidance node (e.g. FluxGuidance "
            f"~{guidance['sampling']['guidance']['default']}) on the positive conditioning - "
            "add one with edit_workflow"
        )
    if guidance.get("research"):
        flags.append(f"verify against current sources: {guidance['research']}")
    return {"target_family": target_family, "changes": changes, "flags": flags}
