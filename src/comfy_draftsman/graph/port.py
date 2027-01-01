"""Retarget a workflow to a different model family (SDXL -> FLUX/Krea, ...).

Mechanical, knowledge-driven porting:
- sampler settings retuned to the target family's floor (CFG, steps,
  sampler, scheduler)
- the model, text encoder and VAE loaded the target's way, from one checkpoint
  or separate files, rewiring all consumers (``port_loaders``)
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
from pathlib import Path
from typing import Any

from .. import knowledge
from . import widgets as w
from .model import MODE_NORMAL, Workflow
from .port_loaders import (
    Level,
    Origin,
    Swap,
    Target,
    choices,
    drop_unused_inputs,
    levels_of,
    plan,
    remove_input,
    shown_inputs,
    slots,
)
from .subgraph import flatten, holder
from .validate import check_widget_value

_SAMPLER_WIDGET_MAP = {
    "cfg": ("cfg",),
    "steps": ("steps",),
    "samplers": ("sampler_name",),
    "schedulers": ("scheduler",),
}
_TECHNIQUE_KEY_MAP = {"sampler": "sampler_name"}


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
        self, wf: Workflow, levels: dict[str | None, Level], object_info: dict[str, Any],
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

    def set(self, node_id: int, name: str, value: Any, added: bool = False) -> bool:
        """Set ``name`` unless the slot or value is unusable. False only when the value
        is not among the combo's choices (so a caller may try the next candidate).
        ``added``: the node is new, so only its new value is worth reporting."""
        node, object_info = self.flat.nodes[node_id], self.object_info
        if name not in slots(self.flat, node_id, object_info):
            return True
        if not w.positional_mapping_plausible(
            node.type, node.widgets_values, object_info, {s.name for s in node.inputs}
        ):
            return True  # pack JS misaligned its widgets: no name is usable
        offered = choices(node.type, name, object_info)
        if offered is not None and value not in offered:
            return False
        path = self.path(node_id)
        slot = node.input_by_name(name)
        link = self.flat.links.get(slot.link) if slot is not None and slot.link is not None else None
        if link is not None and link.origin_id in self.flat.nodes:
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
        if old == value and not added:
            return True
        sockets = {s.name for s in node.inputs}
        problem = offered is None and check_widget_value(node.type, name, value, object_info, node.widgets_values, sockets)
        if problem:  # a scheduler made for a few steps (SDTurboScheduler) takes no more
            flag = f"{node.type} #{path}: {problem} - left at {old!r}"
            if flag not in self.flags:
                self.flags.append(flag)
            return True
        if at:
            target.widgets_values = [*target.widgets_values[: at[1]], value, *target.widgets_values[at[1] + 1:]]
        else:
            graph.set_widget(target.id, name, value, object_info)
        if definition is not None:
            self._written.add((definition, target.id))
        where = f" [on subgraph node #{at[0]}, input {at[2]!r}]" if at else ""
        self.changes.append(f"{node.type} #{path}: {name} {'=' if added else f'{old!r} ->'} {value!r}{where}")
        return True

    def save(self) -> None:
        """Put the values set inside definitions into the workflow."""
        defs = self.wf.subgraph_defs()
        for definition, node_id in self._written:
            raw = next(raw for raw in defs[definition]["nodes"] if int(raw["id"]) == node_id)
            raw["widgets_values"] = self.levels[definition].graph.nodes[node_id].widgets_values
            raw.pop("widgets_values_named", None)  # the editor would restore the old values from it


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


def _swap_latent_nodes(level: Level, guidance: dict[str, Any], object_info: dict[str, Any], changes: list[str]) -> bool:
    target_class = guidance.get("latent_node")
    if not target_class or target_class not in object_info:
        return False
    done = len(changes)
    for node in level.graph.nodes.values():
        have = object_info.get(node.type, {})
        if node.type == target_class or not node.type.startswith("Empty") or "LATENT" not in (have.get("output") or []):
            continue
        if not {"width", "height", "batch_size"} <= set(slots(level.graph, node.id, object_info)):
            continue  # sound, 3D: not a picture's size
        named = w.widgets_to_named(node.type, node.widgets_values, object_info)
        node.type = target_class
        node.properties["Node name for S&R"] = target_class
        node.widgets_values = w.named_to_widgets(target_class, named, object_info)
        fits = set(slots(level.graph, node.id, object_info))
        for i in reversed([i for i, slot in enumerate(node.inputs) if slot.name not in fits]):
            remove_input(level.graph, node, i)  # a video's length
        changes.append(f"latent node #{level.prefix}{node.id} -> {target_class}")
    return len(changes) > done


def _flag_add_ons(settings: _Settings, target: Target) -> None:
    """LoRAs, ControlNets and the like only work with the model they were made for."""
    found: dict[str, str] = {}
    for node in settings.flat.nodes.values():
        made = {out.type for out in node.outputs}
        if node.mode != MODE_NORMAL or not (
            made & {"CONTROL_NET", "MODEL_PATCH", "STYLE_MODEL", "IPADAPTER"} or ("MODEL" in made and "lora" in node.type.lower())
        ):
            continue
        held = node.widgets_values if isinstance(node.widgets_values, list) else []
        file = next((v for v in held if isinstance(v, str) and v.endswith((".safetensors", ".sft", ".pth", ".bin"))), "")
        if file and target.family_of("lora_name", file) != target.family:
            found.setdefault(file, f"{node.type} #{settings.path(node.id)} {file!r}")
    if found:
        named = [*found.values()][:6] + ([f"and {len(found) - 6} more"] if len(found) > 6 else [])
        settings.flags.append(f"made for the old model - replace or remove: {', '.join(named)}")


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
        target = Target(target_family, object_info, learned_dir)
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

    levels = levels_of(wf)
    try:
        before = _Settings(wf, levels, object_info, changes, flags)
    except ValueError as exc:  # a definition that can't be opened can't run either
        flags.append(f"subgraphs not ported: {exc}")
        levels = {None: levels[None]}
        before = _Settings(wf, levels, object_info, changes, flags)
    shown = shown_inputs(wf)
    made = plan(before, target, flags)
    swap = Swap(wf, levels, made, target, changes, flags)
    swap.run()
    guidance = target.guidance(target.file)  # of the variant the file is
    for definition, level in levels.items():
        if _swap_latent_nodes(level, guidance, object_info, changes):
            swap.dirty.add(definition)
    for definition, level in levels.items():  # from the outside in: a write also changes the nodes around it
        if definition is not None and definition in swap.dirty:
            wf.update_subgraph(definition, level.graph)
    drop_unused_inputs(wf, shown)

    settings = _Settings(wf, levels_of(wf) if len(levels) > 1 else levels, object_info, changes, flags)
    at: dict[Origin, list[int]] = {}
    for node in settings.flat.nodes.values():
        at.setdefault(settings.origin(node.id), []).append(node.id)
    for pick in swap.picks:
        for node_id in at.get((pick.definition, pick.node_id), []):
            if not settings.set(node_id, pick.name, pick.value, pick.added):
                kind = settings.flat.nodes[node_id].type
                flags.append(f"{kind} #{settings.path(node_id)} has no {pick.name} {pick.value!r} here - update ComfyUI")
    if made.swap:
        _flag_add_ons(settings, target)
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
    variant = {"variant": guidance["variant"]} if guidance.get("variant") else {}
    return {"target_family": target_family, **variant, "changes": changes, "flags": flags}
