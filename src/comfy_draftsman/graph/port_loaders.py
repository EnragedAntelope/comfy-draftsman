"""The loader half of port_workflow: which nodes load the model, the text encoder and the
VAE, and what loads the target family instead.

``plan`` reads the flattened graph, where it is clear which loaders make the image; ``swap``
changes them in each graph they are in. A family either loads one checkpoint or separate
files (``loader_nodes`` in its knowledge), and both directions work."""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import knowledge
from . import widgets as w
from .model import MODE_NORMAL, Node, Workflow
from .subgraph import BOUNDARY_INPUT, input_targets
from .validate import _combo_choices

CHECKPOINT = "CheckpointLoaderSimple"
_OUTPUTS = {"MODEL": "model", "CLIP": "clip", "VAE": "vae"}  # in the checkpoint loader's order
_DEFAULTS = {"model": ("UNETLoader", "unet_name"), "clip": ("CLIPLoader", "clip_name"), "vae": ("VAELoader", "vae_name")}
# words in a model's file name that say what it is for: an edit model is best replaced by one
_TASKS = {
    "edit": "edit", "kontext": "edit", "_e1": "edit", "inpaint": "inpaint", "fill": "inpaint", "canny": "canny",
    "depth": "depth", "refiner": "refiner", "i2v": "i2v", "vace": "vace", "animate": "animate", "camera": "camera",
    "high_noise": "high", "low_noise": "low", "unconditional": "unconditional", "upscal": "upscale", "_sr_": "upscale",
    "pid_": "upscale", "layered": "layered", "control": "control",
}
Origin = tuple[str | None, int]  # (subgraph definition or None, node id there)


@dataclass
class Level:
    """One graph nodes are swapped in: the top level, or a subgraph definition."""

    graph: Workflow
    definition: str | None = None
    prefix: str = ""  # "57:", the path of the first instance


@dataclass
class Pick:
    """A value for a node the port added or re-filed, set once the graph is final."""

    definition: str | None
    node_id: int
    name: str
    value: Any
    added: bool  # the node is new: what it held before means nothing


@dataclass
class _Loader:
    """How a family loads one of its files."""

    kind: str
    widgets: dict[str, Any]
    files: dict[str, Any]  # widget -> name patterns, best first


@dataclass
class Plan:
    swap: dict[Origin, str] = field(default_factory=dict)  # loader -> role
    files: dict[Origin, str] = field(default_factory=dict)  # model loader -> its file


def levels_of(wf: Workflow) -> dict[str | None, Level]:
    """Every graph in use, a graph before the ones inside it."""
    defs = wf.subgraph_defs()
    found: dict[str | None, Level] = {None: Level(wf)}
    queue = [found[None]]
    for level in queue:  # grows as definitions are found
        for node in level.graph.nodes.values():
            if node.type in defs and node.type not in found:
                sg = defs[node.type]
                graph = Workflow.from_ui({"nodes": sg.get("nodes") or [], "links": sg.get("links") or []})
                found[node.type] = Level(graph, node.type, f"{level.prefix}{node.id}:")
                queue.append(found[node.type])
    seen: set[str | None] = set()
    done: list[str | None] = []

    def visit(definition: str | None) -> None:
        seen.add(definition)  # first: a broken file can contain itself
        for node in found[definition].graph.nodes.values():
            if node.type in found and node.type not in seen:
                visit(node.type)
        done.append(definition)

    visit(None)
    return {definition: found[definition] for definition in reversed(done)}


def slots(wf: Workflow, node_id: int, object_info: dict[str, Any]) -> list[str]:
    return _slots_of(wf.nodes[node_id].type, object_info)


def _slots_of(kind: str, object_info: dict[str, Any]) -> list[str]:
    try:
        return w.widget_slot_names(kind, object_info)
    except (ValueError, KeyError):
        return []


def _file_slots(kind: str, object_info: dict[str, Any]) -> list[str]:
    return [name for name in _slots_of(kind, object_info) if re.fullmatch(r"\w+_name\d?", name)]


def choices(class_type: str, name: str, object_info: dict[str, Any]) -> list[Any] | None:
    sections = object_info.get(class_type, {}).get("input", {})
    spec = sections.get("optional", {}).get(name) or sections.get("required", {}).get(name)
    return _combo_choices(spec) if spec is not None else None


def _named(filename: str, pattern: str) -> bool:
    """A whole file name means that file, ``*`` is a wildcard, else part of the path. As a
    part, 'ae.safetensors' would be in every '..._vae.safetensors'."""
    path, p = filename.lower().replace("\\", "/"), pattern.lower()
    base = path.rsplit("/", 1)[-1]
    if p.endswith((".safetensors", ".sft", ".gguf")):
        return base == p
    return fnmatch.fnmatch(base, p) if "*" in p else p in path


def _tasks(filename: str) -> set[str]:
    return {task for word, task in _TASKS.items() if word in filename.lower()}


def role_of(node: Node) -> str | None:
    """What a loader node loads, pack versions (GGUF, MultiGPU) included."""
    if node.type == CHECKPOINT:
        return "checkpoint"
    made, name = [out.type for out in node.outputs], node.type.lower()
    words = {"model": "unetloader", "clip": "cliploader", "vae": "vaeloader"}
    return next((role for role, word in words.items() if word in name and made == [role.upper()]), None)


def reach(flat: Workflow, node_id: int, kinds: set[str]) -> set[int]:
    """The nodes that what this one makes gets to, along links of these types."""
    seen, queue = {node_id}, [node_id]
    for current in queue:
        for out in flat.nodes[current].outputs:
            if out.type not in kinds and out.type != "*" and not out.type.startswith("COMFY_MATCHTYPE"):
                continue
            for link_id in out.links:
                link = flat.links.get(link_id)
                if link is not None and link.target_id in flat.nodes and link.target_id not in seen:
                    seen.add(link.target_id)
                    queue.append(link.target_id)
    return seen - {node_id}


def samples(flat: Workflow, node_id: int, object_info: dict[str, Any]) -> tuple[bool, str]:
    """(is this loader's model the one that makes the image, what uses it instead). Only
    a model that goes to known nodes and never to a sampler is a helper, like SAM3."""
    users = [flat.nodes[i] for i in sorted(reach(flat, node_id, {"MODEL"}))]
    for user in users:
        schema = object_info.get(user.type)
        if schema is None or "sampling" in (schema.get("category") or "").lower() or (
            "sampler_name" in slots(flat, user.id, object_info)
        ):
            return True, ""
    return not users, users[-1].type if users else ""


def _loads_a_model(node: Node, object_info: dict[str, Any]) -> bool:
    """A pack's own loader class: it makes a MODEL from a file, not from another MODEL."""
    return (
        any(out.type == "MODEL" and out.links for out in node.outputs)
        and not any(slot.type == "MODEL" for slot in node.inputs)
        and ("loader" in node.type.lower() or bool(_file_slots(node.type, object_info)))
    )


def _only_reads_text(kind: str, object_info: dict[str, Any]) -> bool:
    """A prompt writer (TextGenerate) uses the text encoder as a language model."""
    made = object_info.get(kind, {}).get("output") or []
    return "STRING" in made and not {"CLIP", "CONDITIONING"} & set(made)


class Target:
    """The family a workflow is ported to: its guidance, and its files installed here."""

    def __init__(self, family: str, object_info: dict[str, Any], learned_dir: Path | str | None) -> None:
        self.family, self.object_info, self._learned_dir = family, object_info, learned_dir
        self._guidance: dict[str | None, dict[str, Any]] = {}
        self.file: str | None = None  # the model file in use: it decides the variant and its companions
        self.guidance()  # KeyError for an unknown family
        self.family_of: Callable[[str, str], str | None] = knowledge.family_detector(learned_dir)
        self._picked: dict[tuple[str, str, str], tuple[str, list[str]]] = {}
        self._missing: dict[tuple[str, str, str, str], list[str]] = {}

    def guidance(self, file: str | None = None) -> dict[str, Any]:
        if file not in self._guidance:
            self._guidance[file] = knowledge.get_guidance(self.family, file, learned_dir=self._learned_dir)
        return self._guidance[file]

    def loaders(self, file: str | None) -> dict[str, _Loader]:
        """Role -> loader for a family with separate files, else {}. A role that is not
        in the family's ``loader_nodes`` is missing; the model loader is always known."""
        guidance = self.guidance(file)
        if guidance.get("loader") != "unet_clip_vae":
            return {}
        known: dict[str, _Loader] = {}
        for role, (kind, widget) in _DEFAULTS.items():
            raw = (guidance.get("loader_nodes") or {}).get(role)
            if raw is None and role != "model":
                continue
            raw = raw or {}
            files = dict(raw.get("file_widgets") or {})
            if not files or raw.get("file_patterns"):
                files[raw.get("file_widget") or widget] = raw.get("file_patterns") or []
            known[role] = _Loader(raw.get("class") or kind, raw.get("widgets") or {}, files)
        return known

    def _patterns(self, patterns: Any) -> list[str]:
        """Patterns can depend on the model: {part of its file name: patterns}."""
        if isinstance(patterns, dict):
            patterns = next((p for part, p in patterns.items() if str(part) in (self.file or "").lower()), [])
        return [str(p) for p in patterns]

    def candidates(self, role: str, kind: str, widget: str, patterns: Any, old: str) -> list[str]:
        """The installed files that fit, best first."""
        offered = [str(c) for c in choices(kind, widget, self.object_info) or []]
        wanted = self._patterns(patterns)
        if role in ("model", "checkpoint"):
            own = (self.guidance().get("detect") or {}).get("checkpoint_patterns") or []
            # by the family a name belongs to, not by the pattern alone: 'flux' is in 'flux2'.
            # An upscaler (pid_flux1_...) makes no image of its own, so it only replaces one
            found = [
                f for f in offered
                if knowledge._matches(f, [*own, *wanted]) and self.family_of(widget, f) in (self.family, None)
                and "upscale" not in _tasks(f) - _tasks(old)
            ]
            rank = {f: next((i for i, p in enumerate(wanted) if _named(f, p)), len(wanted)) for f in found}
            # a file named after the family before one that is only in its folder (a fine-tune)
            return sorted(found, key=lambda f: (
                len(_tasks(f) ^ _tasks(old)), rank[f], not knowledge._matches(_base(f), own), len(_base(f))
            ))
        refused = [p[1:] for p in wanted if p.startswith("!")]
        for pattern in wanted:
            fits = [f for f in offered if _named(f, pattern) and not any(_named(f, r) for r in refused)]
            if fits and not pattern.startswith("!"):
                return sorted(fits, key=lambda f: len(_base(f)))
        return []

    def pick(self, role: str, kind: str, widget: str, patterns: Any, old: str, label: str) -> str | None:
        found = self.candidates(role, kind, widget, patterns, old)
        if found:
            self._picked.setdefault((kind, widget, found[0]), (label, found))
            return found[0]
        if role in ("model", "checkpoint"):
            needs = str((self.guidance().get("detect") or {}).get("checkpoint_patterns") or patterns)
        elif not (needs := str([p for p in self._patterns(patterns) if p[0] != "!"] or "")):
            parts = self.guidance().get("components") or {}
            needs = str(parts.get("vae" if role == "vae" else "text_encoders") or "its model card names it")
        self._missing.setdefault((role, kind, widget, needs), []).append(label)
        return None

    def report(self) -> list[str]:
        flags = [
            f"{kind}.{widget} ({label}): picked {first!r} from {len(found)} candidates - review "
            f"alternatives: {found[1:6]}"
            for (kind, widget, first), (label, found) in self._picked.items() if len(found) > 1
        ]
        for (role, kind, widget, needs), labels in self._missing.items():
            flags.append(
                f"no installed file matches {needs} for {kind}.{widget} ({', '.join(labels)}) - "
                f"download the {self.family} {role} file and set it; until then another model's file is loaded"
            )
        return flags


def _base(filename: str) -> str:
    return filename.replace("\\", "/").rsplit("/", 1)[-1]


def _file(wf: Workflow, node: Node, object_info: dict[str, Any]) -> tuple[str, str]:
    """(widget, file) of a model loader."""
    widget = next(iter(_file_slots(node.type, object_info)), "ckpt_name" if node.type == CHECKPOINT else "unet_name")
    if node.type in object_info:
        return widget, str(wf.get_widget(node.id, widget, object_info) or "")
    held = node.widgets_values
    return widget, str(held[0]) if isinstance(held, list) and held else ""


def plan(settings: Any, target: Target, flags: list[str]) -> Plan:
    """Which loaders to swap. A loader that does something else stays: a detector's model,
    a prompt writer's language model, the sound VAE, a helper pipeline of its own."""
    flat, object_info = settings.flat, target.object_info
    roles = {n.id: role for n in flat.nodes.values() if (role := role_of(n))}
    made, paths = Plan(), {settings.origin(i): settings.path(i) for i in reversed(flat.nodes)}

    def left(i: int, file: str, why: str) -> None:
        flag = f"left {flat.nodes[i].type} #{paths[settings.origin(i)]}{f' {file!r}' if file else ''} alone: {why}"
        if flag not in flags:  # once, also when the subgraph is used twice
            flags.append(flag)

    sampled: set[Origin] = set()  # by any instance of the definition
    helpers: dict[Origin, str] = {}
    for node in flat.nodes.values():
        role = roles.get(node.id)
        if role in ("model", "checkpoint"):
            is_main, user = samples(flat, node.id, object_info)
            if is_main:
                sampled.add(settings.origin(node.id))
            elif role == "checkpoint":
                helpers.setdefault(settings.origin(node.id), user)
        elif role is None and _loads_a_model(node, object_info) and samples(flat, node.id, object_info)[0]:
            left(node.id, "", "not a loader this can swap")
    flags += [
        f"left {CHECKPOINT} #{paths[origin]} alone: its model feeds {user}, not a sampler"
        for origin, user in helpers.items() if origin not in sampled
    ]

    models = {i: _file(flat, flat.nodes[i], object_info) for i in roles if settings.origin(i) in sampled}
    families = {i: target.family_of(*file) for i, file in models.items()}
    clips = {i: reach(flat, i, {"CLIP", "CONDITIONING"}) for i, role in roles.items() if role == "clip"}
    vaes = {i: reach(flat, i, {"VAE", "LATENT", "CONDITIONING"}) for i, role in roles.items() if role == "vae"}
    conditioned = {i: reach(flat, i, {"MODEL"}) for i in models}
    decoded = {i: reach(flat, i, {"MODEL", "GUIDER", "LATENT"}) for i in models}

    def ready(i: int) -> bool:
        """Already the target family, text encoder included."""
        want = target.loaders(models[i][1] if families[i] else None).get("clip")
        own = [flat.nodes[c] for c, users in clips.items() if users & conditioned[i]]
        fits = want is None or all(_is_loader(flat, clip, want, object_info) for clip in own)
        if families[i] is None and own and want is not None and fits:
            left(i, models[i][1], f"its text encoder is {target.family}'s already")
            return True
        return families[i] == target.family and fits

    changing: set[int] = set()
    for i, (_, file) in models.items():
        if families[i] is None and any(families.values()):
            left(i, file, "not a model family known here - if it belongs to the old model, swap it by hand")
        elif not ready(i):
            changing.add(i)
            if families[i] != target.family:
                made.swap[settings.origin(i)] = roles[i]
                made.files[settings.origin(i)] = file
    target.file = next((models[i][1] for i in models if families[i] == target.family), None)

    for i, users in clips.items():
        owners = {m for m in models if users & conditioned[m]}
        encodes = any(
            flat.nodes[u].type not in object_info or any(o.type == "CONDITIONING" for o in flat.nodes[u].outputs)
            for u in users
        )
        if owners & changing or (changing and not owners and encodes):
            made.swap[settings.origin(i)] = "clip"
    for i, users in vaes.items():
        owners = {m for m in models if users & decoded[m]}
        direct = {
            flat.nodes[flat.links[k].target_id].type for k in flat.nodes[i].outputs[0].links
            if k in flat.links and flat.links[k].target_id in flat.nodes
        }
        sound = "audio" in flat.nodes[i].type.lower() or (direct and all("audio" in kind.lower() for kind in direct))
        if direct and not sound and (owners & changing or (changing and not owners)):
            made.swap[settings.origin(i)] = "vae"
    return made


def _is_loader(wf: Workflow, node: Node, want: _Loader, object_info: dict[str, Any]) -> bool:
    """Is this the loader, with the options, that ``want`` describes? Its files aside."""
    return set(_file_slots(node.type, object_info)) == set(want.files) and all(
        name in slots(wf, node.id, object_info) and wf.get_widget(node.id, name, object_info) == value
        for name, value in want.widgets.items()
    )


def remove_input(graph: Workflow, node: Node, index: int) -> None:
    """Take an input slot off a node; links into the later ones move up with them."""
    if node.inputs[index].link in graph.links:
        graph.disconnect(node.id, node.inputs[index].name)
    del node.inputs[index]
    for slot in node.inputs[index:]:
        if slot.link in graph.links:
            graph.links[slot.link].target_slot -= 1


class Swap:
    """Carries out a plan in each graph. ``dirty`` are the definitions it changed."""

    def __init__(
        self, wf: Workflow, levels: dict[str | None, Level], made: Plan, target: Target,
        changes: list[str], flags: list[str],
    ) -> None:
        self.levels, self.plan, self.target = levels, made, target
        self.changes, self.flags, self.object_info = changes, flags, target.object_info
        self.defs = wf.subgraph_defs()
        self.picks: list[Pick] = []
        self.dirty: set[str | None] = set()
        self.todo: dict[int, str] = {}  # of the graph at hand: the loaders to swap
        self._added: set[int] = set()
        self._unset: dict[str, list[str]] = {}
        self._now: dict[str, dict[str, str]] = {}  # new model file -> {old one: where}

    def run(self) -> None:
        target = self.target
        for (definition, node_id), role in self.plan.swap.items():
            if target.file is None and role in ("model", "checkpoint"):
                kind, widget, patterns = self._model_loader(self.levels[definition].graph.nodes[node_id], role)
                old = self.plan.files[(definition, node_id)]
                target.file = next(iter(target.candidates(role, kind, widget, patterns, old)), None)
        self.loaders = target.loaders(target.file)
        separate = bool(self.target.guidance(target.file).get("loader_nodes")) and bool(self.loaders)
        for level in self.levels.values():
            todo = {i: role for (definition, i), role in self.plan.swap.items() if definition == level.definition}
            if not todo:
                continue
            self.dirty.add(level.definition)
            self.todo, self._added = todo, set()
            nodes = [(level.graph.nodes[i], role) for i, role in todo.items()]
            if not self.loaders:
                self._to_checkpoint(level, nodes)
                continue
            for node, role in nodes:
                if role == "checkpoint" and separate:
                    self._split_checkpoint(level, node)
                elif role == "checkpoint":
                    self._pick_file(level, node, role, "ckpt_name", [], self._old(level, node))
                elif role in self.loaders:
                    self._replace(level, node, role)
                else:
                    self._unset.setdefault(role, []).append(f"{node.type} #{level.prefix}{node.id}")
        if any(self._unset.values()):
            what = " and ".join({"clip": "text encoder", "vae": "VAE"}[r] for r in self._unset)
            labels = ", ".join(label for labels in self._unset.values() for label in labels)
            known = bool(target.guidance(target.file).get("components"))
            self.flags.append(
                f"{'no loader details for' if self.loaders else 'not in the checkpoint of'} {target.family}: set the "
                f"{what} yourself ({labels}). " + ("See components in get_model_guidance" if known else
                'To have it done next time, record_learning {"loader_nodes": {"clip": {"class": "CLIPLoader", '
                '"widgets": {"type": "..."}, "file_widgets": {"clip_name": ["part of the file name"]}}, '
                '"vae": {"file_widgets": {"vae_name": ["..."]}}}}')
            )
        for new, before in self._now.items():
            if len(before) > 1:
                was = ", ".join(f"{name!r} ({where})" for name, where in before.items())
                self.flags.append(f"{was} are all {new!r} now - one of the stages may be redundant")
        self.flags += target.report()

    def _old(self, level: Level, node: Node) -> str:
        return self.plan.files.get((level.definition, node.id), "")

    def _model_loader(self, node: Node, role: str) -> tuple[str, str, Any]:
        """(class, file widget, patterns) that will load the model in this loader's place."""
        want = self.target.loaders(None).get("model")
        details = self.target.guidance().get("loader_nodes")
        if want is None or (role == "checkpoint" and not details):
            return CHECKPOINT, "ckpt_name", []
        kind = node.type if role == "model" and self._can_keep(node, "model", want) else want.kind
        return kind, next(iter(want.files)), next(iter(want.files.values()))

    def _can_keep(self, node: Node, role: str, want: _Loader) -> bool:
        """A pack's loader (GGUF) stays when it can load the new files too."""
        if set(_file_slots(node.type, self.object_info)) != set(want.files):
            return False
        for name, value in want.widgets.items():
            if value not in (choices(node.type, name, self.object_info) or []):
                return node.type == want.kind and name in _slots_of(node.type, self.object_info)
        return node.type == want.kind or all(
            self.target.candidates(role, node.type, name, patterns, "") for name, patterns in want.files.items()
        )

    def _pick_file(self, level: Level, node: Node, role: str, widget: str, patterns: Any, *old: str) -> None:
        """Set the file of a loader that takes the place of the ``old`` ones."""
        label = f"#{level.prefix}{node.id}"
        value = self.target.pick(role, node.type, widget, patterns, old[0] if old else "", label)
        if value is not None:
            self.picks.append(Pick(level.definition, node.id, widget, value, node.id in self._added))
            for name in filter(None, old if role in ("model", "checkpoint") else ()):
                self._now.setdefault(value, {}).setdefault(name, label)

    def _fill(self, level: Level, node: Node, role: str, old: str) -> None:
        want = self.loaders[role]
        self.picks += [Pick(level.definition, node.id, name, value, node.id in self._added) for name, value in want.widgets.items()]
        for widget, patterns in want.files.items():
            self._pick_file(level, node, role, widget, patterns, old)

    def _add(self, level: Level, kind: str, like: Node, pos: list[float]) -> Node | None:
        if kind not in self.object_info:
            flag = f"loader node '{kind}' not available on this instance"
            if flag not in self.flags:
                self.flags.append(flag)
            return None
        node = level.graph.add_node(kind, object_info=self.object_info)
        node.pos, node.mode = pos, like.mode
        self._added.add(node.id)
        return node

    def _split_checkpoint(self, level: Level, ckpt: Node) -> None:
        graph, old = level.graph, self._old(level, ckpt)
        used = {_OUTPUTS.get(out.type) for out in ckpt.outputs if out.links}
        new: dict[str | None, Node] = {}
        top = ckpt.pos[1]
        for role, want in self.loaders.items():
            if used and role not in used:
                continue
            node = self._add(level, want.kind, ckpt, [ckpt.pos[0], top])
            if node is None:
                continue
            top += node.size[1] + 40  # the title bar, and a gap
            self._fill(level, node, role, old)
            new[role] = node
            self.changes.append(f"added {want.kind} #{level.prefix}{node.id} ({role})")
        # hand every consumer of the checkpoint's outputs, the subgraph's own outputs
        # included, to the loader that now makes them
        for out in ckpt.outputs:
            node = new.get(_OUTPUTS.get(out.type))
            if node is not None:
                _move_links(graph, ckpt, node, out.type, 0, out.links)
            for link in [graph.links[k] for k in out.links if k in graph.links]:
                user = graph.nodes.get(link.target_id)
                what = f"{user.type}.{user.inputs[link.target_slot].name}" if user else "the subgraph's output"
                self.flags.append(f"could not rewire {what} (was checkpoint {out.type})")
        if "model" in new:
            self._hand_over(level, ckpt, new["model"], {"ckpt_name": next(iter(self.loaders["model"].files))})
        graph.remove_node(ckpt.id)
        self.changes.append(f"replaced {CHECKPOINT} #{level.prefix}{ckpt.id} ({old}) with separate loaders")

    def _replace(self, level: Level, node: Node, role: str) -> None:
        graph, want, label = level.graph, self.loaders[role], f"#{level.prefix}{node.id}"
        kept = self._text_links(graph, node) if role == "clip" else []
        if not kept and self._can_keep(node, role, want):
            for name in want.files:
                self._leave_shared(level, node, name)
            self._fill(level, node, role, self._old(level, node))
            return
        new = self._add(level, want.kind, node, [node.pos[0], node.pos[1] + (node.size[1] + 40 if kept else 0)])
        if new is None:
            return
        self._fill(level, new, role, self._old(level, node))
        _move_links(graph, node, new, role.upper(), 0, [k for k in node.outputs[0].links if k not in kept])
        if kept:
            users = ", ".join(sorted({graph.nodes[graph.links[k].target_id].type for k in kept}))
            self.changes.append(f"added {want.kind} #{level.prefix}{new.id} (clip); {label} keeps its file for {users}")
            return
        names = dict(zip(_file_slots(node.type, self.object_info), want.files, strict=False))
        have = set(_slots_of(want.kind, self.object_info))
        names |= {slot.name: slot.name for slot in node.inputs if slot.name in have and slot.name not in names}
        self._hand_over(level, node, new, names)
        graph.remove_node(node.id)
        self.changes.append(f"replaced {node.type} {label} with {want.kind} #{level.prefix}{new.id}")

    def _to_checkpoint(self, level: Level, nodes: list[tuple[Node, str]]) -> None:
        graph = level.graph
        for role in self.target.guidance(self.target.file).get("loader_nodes") or {}:  # what the checkpoint lacks (LTX)
            users = [node for node, r in nodes if r == role or (
                r == "checkpoint" and any(out.links and _OUTPUTS.get(out.type) == role for out in node.outputs)
            )]
            self._unset.setdefault(role, []).extend(f"{node.type} #{level.prefix}{node.id}" for node in users)
            nodes = [(node, r) for node, r in nodes if r != role]
        hub = next((node for node, role in nodes if role == "checkpoint"), None)
        for node, role in nodes:
            if role == "checkpoint":
                self._pick_file(level, node, role, "ckpt_name", [], self._old(level, node))
        parts = sorted((p for p in nodes if p[1] != "checkpoint"), key=lambda p: p[1] != "model")
        if not parts:
            return
        shown = hub is None  # a new checkpoint loader takes over the setting the model had
        if hub is None:
            hub = self._add(level, CHECKPOINT, parts[0][0], list(parts[0][0].pos))
            if hub is None:
                return
            # without a model here it is loaded in another graph: the same file then
            old = [self._old(level, node) for node, role in parts if role == "model"]
            self._pick_file(level, hub, "checkpoint", "ckpt_name", [], *(old or list(self.plan.files.values())[:1]))
        if any(node.mode == MODE_NORMAL for node, _ in parts):
            hub.mode = MODE_NORMAL  # some of the loaders it stands for may be bypassed
        gone = []
        for node, role in parts:
            kept = self._text_links(graph, node) if role == "clip" else []
            links = [k for k in node.outputs[0].links if k not in kept]
            _move_links(graph, node, hub, role.upper(), list(_OUTPUTS.values()).index(role), links)
            if kept:
                continue
            show = shown and role == "model" and hub.input_by_name("ckpt_name") is None
            files = _file_slots(node.type, self.object_info)
            self._hand_over(level, node, hub, {files[0]: "ckpt_name"} if show and files else {})
            graph.remove_node(node.id)
            gone.append(f"{node.type} #{level.prefix}{node.id}")
        if gone:
            self.changes.append(f"replaced {', '.join(gone)} with {CHECKPOINT} #{level.prefix}{hub.id}")

    def _text_links(self, graph: Workflow, node: Node) -> list[int]:
        """The links of a text encoder that only a prompt writer uses."""
        return [
            k for k in node.outputs[0].links
            if (link := graph.links.get(k)) is not None and link.target_id in graph.nodes
            and _only_reads_text(graph.nodes[link.target_id].type, self.object_info)
        ]

    # --- settings the subgraph node shows -----------------------------------------

    def _exposed(self, graph: Workflow, node: Node, name: str) -> tuple[Any, bool]:
        """(the link from the subgraph's own input to this widget, whether that input also
        feeds a node that stays): LTX's audio VAE names the same checkpoint file."""
        slot = node.input_by_name(name)
        link = graph.links.get(slot.link) if slot is not None and slot.link is not None else None
        if link is None or link.origin_id != BOUNDARY_INPUT:
            return None, False
        return link, any(
            other.origin_id == BOUNDARY_INPUT and other.origin_slot == link.origin_slot
            and other.target_id in graph.nodes and other.target_id not in self.todo
            for other in graph.links.values()
        )

    def _leave_shared(self, level: Level, node: Node, name: str) -> None:
        if self._exposed(level.graph, node, name)[1]:
            level.graph.disconnect(node.id, name)

    def _hand_over(self, level: Level, old: Node, new: Node, names: dict[str, str]) -> None:
        """Let a setting the subgraph node shows choose the new file, so it can still be
        changed from outside. ``names``: {old widget: new one}."""
        graph = level.graph
        for was, now in names.items():
            link, shared = self._exposed(graph, old, was)
            if link is None or shared:
                continue
            slot = graph._materialize_widget_input(new, now, self.object_info)
            if slot is None:
                continue
            old_slot = old.input_by_name(was)
            assert old_slot is not None
            slot.link, old_slot.link = link.id, None
            link.target_id, link.target_slot = new.id, len(new.inputs) - 1
            self._relabel(level.definition, link.origin_slot, was, now)
        for outer in self.levels.values():  # an older file names the inner node instead
            for inst in outer.graph.nodes.values():
                pairs = (inst.properties or {}).get("proxyWidgets") if inst.type == level.definition else None
                if not isinstance(pairs, list) or not any(_pair(p)[0] == str(old.id) for p in pairs):
                    continue
                self.dirty.add(outer.definition)
                renamed = [
                    p if _pair(p)[0] != str(old.id) else [str(new.id), names[_pair(p)[1]]] if _pair(p)[1] in names else None
                    for p in pairs
                ]
                _keep_pairs(inst, renamed)

    def _relabel(self, definition: str | None, index: int, was: str, now: str) -> None:
        """Show a handed over setting as ``now``, unless it has a name of somebody's own.
        Its name is its identity; the label is what the editor shows, and what the editor
        itself changes when you rename one. It reads the one on the node, if it has one."""
        inputs = self.defs[definition].get("inputs") or [] if definition is not None else []
        if index >= len(inputs) or not re.fullmatch(rf"{re.escape(was)}(_\d+)?", inputs[index].get("label") or inputs[index]["name"]):
            return
        inputs[index]["label"] = now
        for outer in self.levels.values():
            for inst in outer.graph.nodes.values():
                slot = inst.input_by_name(inputs[index]["name"]) if inst.type == definition else None
                if slot is None:
                    continue
                slot.extra["label"] = now
                self.dirty.add(outer.definition)
                link = outer.graph.links.get(slot.link) if slot.link is not None else None
                if link is not None and link.origin_id == BOUNDARY_INPUT:
                    self._relabel(outer.definition, link.origin_slot, was, now)


def _pair(raw: Any) -> tuple[str, str]:
    return (str(raw[0]), str(raw[1])) if isinstance(raw, list | tuple) and len(raw) >= 2 else ("", "")


def _keep_pairs(inst: Node, pairs: list[Any]) -> None:
    """Set an older instance's list of shown settings; None drops one with its value."""
    inst.properties["proxyWidgets"] = [p for p in pairs if p is not None]
    if isinstance(inst.widgets_values, list):
        inst.widgets_values = [
            v for i, v in enumerate(inst.widgets_values) if i >= len(pairs) or pairs[i] is not None
        ]


def _move_links(graph: Workflow, old: Node, new: Node, kind: str, slot: int, links: Iterable[int]) -> None:
    """Hand these links to another node's output. They keep their ids, which a
    subgraph's outputs refer to."""
    for out in old.outputs:
        for link_id in [k for k in links if out.type == kind and k in out.links and k in graph.links]:
            graph.links[link_id].origin_id, graph.links[link_id].origin_slot = new.id, slot
            new.outputs[slot].links.append(link_id)
            out.links.remove(link_id)


def shown_inputs(wf: Workflow) -> dict[str, set[str]]:
    """{definition: names of its inputs that feed something}."""
    found = {}
    for definition, sg in wf.subgraph_defs().items():
        fed = input_targets(sg)
        found[definition] = {str(slot.get("name")) for k, slot in enumerate(sg.get("inputs") or []) if fed.get(k)}
    return found


def drop_unused_inputs(wf: Workflow, before: dict[str, set[str]]) -> None:
    """Remove the subgraph inputs that fed something ``before`` and feed nothing now, from
    the definition and from every node that shows it."""
    while True:  # taking one off a nested subgraph can leave one around it without use
        defs, now = wf.subgraph_defs(), shown_inputs(wf)
        definition = next((d for d, names in before.items() if names - now[d]), None)
        if definition is None:
            return
        sg, gone = defs[definition], before[definition] - now[definition]
        before = {**before, definition: now[definition]}
        for index in reversed([k for k, slot in enumerate(sg["inputs"]) if str(slot.get("name")) in gone]):
            del sg["inputs"][index]
            for link in sg.get("links") or []:
                if link["origin_id"] == BOUNDARY_INPUT and link["origin_slot"] > index:
                    link["origin_slot"] -= 1
        for level in levels_of(wf).values():
            instances = [n for n in level.graph.nodes.values() if n.type == definition]
            for inst in instances:
                for index in reversed([k for k, slot in enumerate(inst.inputs) if slot.name in gone]):
                    remove_input(level.graph, inst, index)
                pairs = (inst.properties or {}).get("proxyWidgets")
                if isinstance(pairs, list):
                    _keep_pairs(inst, [None if _pair(p)[0] == "-1" and _pair(p)[1] in gone else p for p in pairs])
            if instances and level.definition is not None:
                wf.update_subgraph(level.definition, level.graph)
