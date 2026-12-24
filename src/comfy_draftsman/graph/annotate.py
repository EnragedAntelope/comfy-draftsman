"""Turn a working graph into a workflow a regular person can read.

- classifies nodes into pipeline stages and lays them out in stage bands
- wraps each stage in a titled, colored group
- titles semantically important nodes (positive/negative prompts, loaders)
- paints "knobs you're meant to touch" green
- writes one MarkdownNote per stage in two registers: what to touch, and
  which tuned settings to leave alone - sourced from the knowledge floor
  (+ learned overlay) for the detected model family
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any

from .. import knowledge
from . import knobs
from .layout import (
    X_GUTTER,
    Y_GAP,
    _ranks,
    apply_staged_layout,
    is_text_display,
    resolve_overlaps,
)
from .model import PRIMITIVE_TYPE, REROUTE_TYPE, VIRTUAL_TYPES, Node, Workflow

NOTE_MARKER = "comfy-draftsman"

# node color swatches from the ComfyUI frontend palette
GREEN = ("#232", "#353")  # touch-me
NOTE_COLOR = ("#432", "#653")

STAGES: list[tuple[str, str, str]] = [
    # (key, group title, group color) - ordered by how OFTEN a reader touches
    # it, not purely by dataflow rank: the things a user changes every run
    # (source media, the prompt box itself) sit on the left edge, ahead of
    # machinery (loaders, conditioning wiring) most runs never touch. Data
    # still flows strictly left to right: inputs -> prompt_build ->
    # conditioning (models also feeds conditioning + sampling directly).
    ("inputs", "Inputs", "#88553d"),
    ("prompt_build", "Prompt Building", "#3d5c47"),
    ("models", "Models & LoRAs", "#3f5159"),
    ("conditioning", "Conditioning", "#4a3d59"),
    ("sampling", "Sampling", "#42425c"),
    ("post", "Post-Processing", "#5c5029"),
    ("output", "Output", "#653d3d"),
    # organize_workflow(layout="panel") uses only these, in place of the above
    ("controls", "Controls", "#3d5c47"),
    ("plumbing", "Pipeline", "#3f5159"),
    # either layout: nodes no output depends on (they never run)
    ("unused", "Unconnected", "#444444"),
]
_STAGE_INDEX = {key: i for i, (key, _, _) in enumerate(STAGES)}
# group titles organize writes besides STAGES', and the emoji forms releases
# before 0.24 wrote - still ours to replace on a re-organize
_EXTRA_GROUP_TITLES = {"Models", "Image Size", "Prompts"}
_LEGACY_GROUP_TITLES = {
    "📥 Inputs", "✍️ Prompt Building", "🧠 Models & LoRAs", "🔌 Conditioning",
    "🎛️ Sampling", "✨ Post-Processing", "💾 Output", "🧠 Models", "📐 Image Size", "✍️ Prompts",
}

_INPUT_CLASSES = {"LoadImage", "LoadImageMask", "LoadAudio", "LoadVideo", "VHS_LoadVideo"}
_POST_HINTS = ("detailer", "upscale", "facerestore", "interpolat", "rife", "segs", "postprocess")
_KNOB_WIDGETS = {"text", "prompt", "wildcard_text", "width", "height", "image"}
_PROMPT_WIDGETS = {"text", "prompt", "wildcard_text"}


def _is_canvas_node(class_type: str) -> bool:
    """Empty-latent canvas nodes (EmptyLatentImage & family) - they ARE the
    resolution knob, so they belong with the user-facing inputs on the left."""
    name = class_type.lower()
    return "empty" in name and "latent" in name


def classify(node: Node, object_info: dict[str, Any], default: str = "sampling") -> str:
    """The node's stage from its own schema. ``default`` is returned when the
    schema says nothing (organize passes "" and lets graph position decide)."""
    if node.type in _INPUT_CLASSES:
        return "inputs"
    if _is_canvas_node(node.type):
        return "inputs"
    if node.type == PRIMITIVE_TYPE:
        # a primitive exists precisely to be adjusted by hand (that is why the
        # frontend gives it control_after_generate), so it belongs on the left
        # edge with the other tweakables - not in the middle of the sampler band
        return "inputs"
    if "utilities/primitive" in ((object_info.get(node.type) or {}).get("category") or "").lower():
        return "inputs"  # core PrimitiveInt/Float/String/...: the same hand-tweaked knobs
    stage = _classify_by_schema(node, object_info)
    if stage is None:
        return default
    # An UNWIRED prompt box on a conditioning ENCODER (CLIPTextEncode & kin) is
    # the classic single "type your prompt here" box - the most commonly
    # edited thing in almost any workflow, so it belongs on the left edge with
    # the other hand-tweakable inputs. A node already destined for
    # "prompt_build" (a wildcard bank, concatenator, LLM/VLM step) stays there
    # even when unwired - it's the entry point of a multi-step prompt
    # pipeline, and splitting the first node of that pipeline into a
    # different band than the rest of it would break the very thing this
    # reorganization is for. Anything else (TextOverlay-style image effects
    # with an incidental "text" widget) is never redirected by this rule.
    if stage == "conditioning":
        prompt_widgets = _PROMPT_WIDGETS & set(_safe_slots(node, object_info))
        if prompt_widgets and all(not _wired_input(node, w) for w in prompt_widgets):
            return "inputs"
    return stage


def _classify_by_schema(node: Node, object_info: dict[str, Any]) -> str | None:
    schema = object_info.get(node.type)
    name = node.type.lower()
    if schema is not None:
        category = (schema.get("category") or "").lower()
        # out_types is needed by BOTH checks below, so compute it once, ahead
        # of the output_node branch it now gates.
        out_types = {str(t).upper() for t in (schema.get("output") or [])}
        # output_node is NOT "writes a file to disk" - some packs set it on a
        # pure text-producing node too (confirmed live: EA Nodes' EA_LMStudio,
        # a vision-LLM prompt enhancer with three STRING outputs, declares
        # output_node: true - almost certainly for UI-preview reasons, not
        # because it terminates the pipeline). Landing that node in "Output"
        # buried the very prompt-building step the Inputs/Prompt Building
        # bands exist to surface. A real save node has no output slots at
        # all (or a non-STRING one), so gating on "not STRING-only" keeps
        # genuine terminal writers in Output without over-trusting the flag.
        if schema.get("output_node") and not (out_types and out_types <= {"STRING"}):
            return "output"
        if out_types and out_types <= {"STRING"}:
            # pure text machinery (wildcards, concatenators, LLM/VLM prompt
            # steps, character builders) - the reader wants to see what feeds
            # the final prompt one step before the encoder. Checked BEFORE the
            # category: packs file prompt builders under "conditioning/..."
            # even though they never output CONDITIONING.
            return "prompt_build"
        in_types = {
            str(spec[0]).upper()
            for section in ("required", "optional")
            for spec in (schema.get("input", {}).get(section, {}) or {}).values()
            if isinstance(spec, list | tuple) and spec and isinstance(spec[0], str)
        }
        if out_types == {"MODEL"} and "MODEL" in in_types:
            # MODEL->MODEL patches (ModelSamplingFlux, FreSca, APG, ...) continue
            # the loader/LoRA chain; filing them under Sampling strands them
            # thousands of px from the model they patch
            return "models"
        if "loaders" in category or (
            out_types & {"MODEL", "CLIP", "VAE"}
            and not in_types & {"MODEL", "CLIP", "VAE", "IMAGE", "LATENT", "CONDITIONING"}
        ):
            # makes a model from nothing but file names: a loader, whatever menu its
            # pack files it under (Image Saver's "UNet loader with Name")
            return "models"
        if "conditioning" in category:
            return "conditioning"
        if "sampling" in category or "latent" in category:
            return "sampling"
        # the whole word: "ImageSaver/utils" is a pack's menu, not an image effect
        if re.match(r"(image|mask)s?(?![a-z0-9])", category):
            return "post"
        # category didn't decide - infer from the data types flowing through
        if "CONDITIONING" in out_types:
            return "conditioning"
        if "IMAGE" in in_types and "IMAGE" in out_types:
            return "post"  # image-in/image-out = post-processing (overlays, filters)
    if any(hint in name for hint in _POST_HINTS):
        return "post"
    return None  # undecided: _restage_by_graph places it by its consumers


def _is_display_companion(node: Node, object_info: dict[str, Any]) -> bool:
    """Nodes that exist only in service of another node and must sit NEXT TO it,
    not be swept into a far-away group - a reader pairing six previews with six
    samplers by following wires across the canvas is exactly the layout failure
    this fixes.

    Display-only nodes (Show Text, PreviewImage...) and Reroutes qualify: a
    Reroute is pure wire-tidying, so stranding it in whatever band it happened to
    classify into lengthens the very wire it exists to shorten. SaveImage-style
    disk writers are NOT companions; they are real outputs."""
    if node.type == REROUTE_TYPE or is_text_display(node.type):
        return True
    schema = object_info.get(node.type) or {}
    return bool(schema.get("output_node")) and "preview" in node.type.lower()


def _companion_sources(
    wf: Workflow, object_info: dict[str, Any], stage_of_key: dict[int, str]
) -> dict[int, int]:
    """companion node id -> the (non-companion) node it displays, resolved
    through chains of display nodes; companions inherit their source's stage."""
    direct: dict[int, int] = {}
    for node in wf.nodes.values():
        if node.id not in stage_of_key or not _is_display_companion(node, object_info):
            continue
        src = next(
            (
                wf.links[s.link].origin_id
                for s in node.inputs
                if s.link is not None and s.link in wf.links
                and wf.links[s.link].origin_id in stage_of_key
            ),
            None,
        )
        if src is not None:
            direct[node.id] = src
    resolved: dict[int, int] = {}
    for nid, src in direct.items():
        seen = {nid}
        while src in direct and src not in seen:  # ShowText fed by ShowText
            seen.add(src)
            src = direct[src]
        if src not in seen:
            resolved[nid] = src
            stage_of_key[nid] = stage_of_key[src]
    return resolved


def _source_stage(wf: Workflow, node: Node, stage_of_key: dict[int, str]) -> str | None:
    """Stage of the node feeding the first linked non-BOOLEAN input (a switch's
    BOOLEAN selector says nothing about where its data lives)."""
    for slot in node.inputs:
        link = wf.links.get(slot.link) if slot.link is not None else None
        if link is not None and str(slot.type).upper() != "BOOLEAN" and link.origin_id in stage_of_key:
            return stage_of_key[link.origin_id]
    return None


def _restage_by_graph(
    wf: Workflow,
    object_info: dict[str, Any],
    stage_of_key: dict[int, str],
    undecided: set[int] | None = None,
) -> None:
    """Stage fixes that need graph position, not just the node's own schema.

    - Routing nodes (``utilities/logic``: If/Else switches) take the stage of
      their leftmost consumer, so wires keep flowing inputs -> consumer instead
      of the switch being stranded in Sampling because the schema can't say.
    - ``undecided`` nodes (the schema said nothing: LoRA pool/randomizer
      config nodes, detector loaders, resolution pickers) do the same, so a
      Pool -> Randomizer -> LoRA loader chain lands in Models and a detector
      provider sits with the detailer it feeds. No consumer -> Sampling.
    - An IMAGE->IMAGE "post" node that is NOT downstream of the sampling stage
      (an i2i reference scaler feeding VAEEncode) is preprocessing, not
      post-processing: it joins the stage of its source. Skipped when the graph
      has no sampling stage at all - a pure image-processing graph is all post.
    """
    rank = _ranks(wf)
    consumers: dict[int, list[int]] = {}
    for link in wf.links.values():
        consumers.setdefault(link.origin_id, []).append(link.target_id)

    def category(node: Node) -> str:
        return ((object_info.get(node.type) or {}).get("category") or "").lower()

    switches = {n for n in stage_of_key if "utilities/logic" in category(wf.nodes[n])}
    # an unwired number picker (aspect ratio / resolution selector) is a knob the
    # user sets, like a primitive - not machinery of the node it happens to feed
    pickers = {
        n for n in undecided or set()
        if all(s.link is None for s in wf.nodes[n].inputs)
        and (outs := {str(t).upper() for t in (object_info.get(wf.nodes[n].type) or {}).get("output") or []})
        and outs <= {"INT", "FLOAT"}
    }
    for nid in pickers:
        stage_of_key[nid] = "inputs"
    movable = switches | ((undecided or set()) - pickers)
    for nid in sorted(movable, key=lambda n: (-rank.get(n, 0), n)):  # consumers first
        stages = [
            _STAGE_INDEX[stage_of_key[c]] for c in consumers.get(nid, []) if c in stage_of_key
        ]
        if stages:
            stage_of_key[nid] = STAGES[min(stages)][0]
        elif nid in switches and (src := _source_stage(wf, wf.nodes[nid], stage_of_key)) is not None:
            stage_of_key[nid] = src

    # STRING plumbing (a filename builder for a save node, a detailer's prompt)
    # sits with what it feeds, not in Prompt Building with the main prompt.
    # A display node only counts when it passes text on (PreviewAny into the encoder).
    for nid in sorted(stage_of_key, key=lambda n: (-rank.get(n, 0), n)):
        if stage_of_key[nid] != "prompt_build":
            continue
        fed = [
            _STAGE_INDEX[stage_of_key[c]]
            for c in consumers.get(nid, [])
            if c in stage_of_key
            and (consumers.get(c) or not _is_display_companion(wf.nodes[c], object_info))
        ]
        if fed and min(fed) >= _STAGE_INDEX["post"]:
            stage_of_key[nid] = STAGES[min(fed)][0]

    frontier = [n for n, s in stage_of_key.items() if s == "sampling"]
    if not frontier:
        return
    after: set[int] = set()
    while frontier:
        for child in consumers.get(frontier.pop(), []):
            if child not in after:
                after.add(child)
                frontier.append(child)
    for nid in sorted(stage_of_key, key=lambda n: (rank.get(n, 0), n)):
        if stage_of_key[nid] == "post" and nid not in after:
            src = _source_stage(wf, wf.nodes[nid], stage_of_key)
            if src is not None:
                stage_of_key[nid] = src


ZEROOUT_TYPE = "ConditioningZeroOut"

# titles we generate ourselves - safe to rewrite on a later organize pass;
# anything else is human-authored and must never be clobbered
INERT_NEGATIVE_TITLE = "Negative (no effect at CFG 1)"
ROLE_TITLES = {
    "Positive Prompt", "Negative Prompt", INERT_NEGATIVE_TITLE,
    "✅ Positive Prompt", "🚫 Negative Prompt", "🚫 Negative (no effect at CFG 1)",
}


def _outputs_conditioning(node: Node) -> bool:
    return any(o.type == "CONDITIONING" for o in node.outputs)


def _feeds_encoder_text(wf: Workflow, node: Node) -> bool:
    """True if this node's output is wired directly into a conditioning
    encoder's text/prompt input - i.e. it IS the prompt source, not a distant
    upstream fragment (wildcard bank, concatenator input, ...)."""
    for out in node.outputs:
        for lid in out.links:
            link = wf.links.get(lid)
            if link is None:
                continue
            target = wf.nodes.get(link.target_id)
            if target is None or link.target_slot >= len(target.inputs):
                continue
            slot_name = target.inputs[link.target_slot].name.lower()
            if slot_name in ("text", "prompt") and _outputs_conditioning(target):
                return True
    return False


def _reached_roles(
    wf: Workflow, node: Node, depth: int = 0, via_zeroout: bool = False
) -> set[tuple[str, bool]]:
    """Sampler roles ('positive'/'negative') this node's conditioning reaches,
    each tagged with whether the path passed through a ConditioningZeroOut."""
    results: set[tuple[str, bool]] = set()
    if depth > 5:
        return results
    for out in node.outputs:
        for lid in out.links:
            link = wf.links.get(lid)
            if link is None:
                continue
            target = wf.nodes.get(link.target_id)
            if target is None or link.target_slot >= len(target.inputs):
                continue
            input_name = target.inputs[link.target_slot].name.lower()
            if input_name in ("positive", "negative"):
                results.add((input_name, via_zeroout))
            downstream_zeroed = via_zeroout or target.type == ZEROOUT_TYPE
            results |= _reached_roles(wf, target, depth + 1, downstream_zeroed)
    return results


def _prompt_role(wf: Workflow, node: Node) -> str | None:
    """Positive/negative for a text-encode node. A ConditioningZeroOut in the
    path is the negative branch, so the text feeding it is the *positive* source
    (this is the turbo/distilled pattern: positive prompt -> ZeroOut -> negative)."""
    roles = _reached_roles(wf, node)
    if not roles:
        return None
    direct = {role for role, zeroed in roles if not zeroed}
    if "positive" in direct:  # prefer a real positive when a node feeds both
        return "positive"
    if "negative" in direct:
        return "negative"
    # only reaches a sampler through a ZeroOut -> it's the positive source
    if any(role == "negative" and zeroed for role, zeroed in roles):
        return "positive"
    return "positive" if any(role == "positive" for role, _ in roles) else None


def _short_name(stem: str, limit: int = 32) -> str:
    """A file name cut to ``limit`` at the end of a word, never inside one."""
    if len(stem) <= limit:
        return stem
    return re.sub(r"[_\-. ]+[^_\-. ]*$", "", stem[: limit + 1])[:limit] or stem[:limit]


def _title_nodes(wf: Workflow, object_info: dict[str, Any]) -> int:
    """Role-title prompt/loader nodes. Returns how many titles were written."""
    titled = 0
    for node in wf.nodes.values():
        schema = object_info.get(node.type)
        if schema is None:
            continue
        if node.type == ZEROOUT_TYPE and node.title is None:
            node.title = "Negative (zeroed)"
            titled += 1
            continue
        has_text_widget = any(s == "text" for s in _safe_slots(node, object_info))
        retitlable = node.title is None or node.title in ROLE_TITLES
        is_prompt_source = _outputs_conditioning(node) or _feeds_encoder_text(wf, node)
        if (node.type == "CLIPTextEncode" or has_text_widget) and retitlable and is_prompt_source:
            role = _prompt_role(wf, node)
            new = None
            if role == "positive":
                new = "Positive Prompt"
            elif role == "negative":
                new = (
                    INERT_NEGATIVE_TITLE
                    if _negative_is_inert(wf, node, object_info)
                    else "Negative Prompt"
                )
            if new is not None and new != node.title:  # a re-run counts nothing
                node.title = new
                titled += 1
        if "loaders" in (schema.get("category") or "") and node.title is None:
            filenames = [
                v
                for v in _named_widgets(node, object_info).values()
                if isinstance(v, str) and "." in v
            ]
            if filenames:
                stem = Path(filenames[0].replace("\\", "/")).stem
                display = schema.get("display_name") or node.type
                node.title = f"{display}: {_short_name(stem)}"
                titled += 1
    return titled


def _safe_slots(node: Node, object_info: dict[str, Any]) -> list[str]:
    from . import widgets as w

    try:
        return w.widget_slot_names(node.type, object_info, node.widgets_values)
    except (ValueError, KeyError):
        return []


def _named_widgets(node: Node, object_info: dict[str, Any]) -> dict[str, Any]:
    from . import widgets as w

    try:
        return w.widgets_to_named(node.type, node.widgets_values, object_info)
    except (ValueError, KeyError):
        return {}


_MODEL_FILE_RE = re.compile(r"\.(safetensors|ckpt|sft|gguf|pt)$", re.IGNORECASE)


def _member_filenames(members: list[Node], object_info: dict[str, Any]) -> list[str]:
    """String widget values on these nodes that look like model file
    references - for matching against a family's curated download sources."""
    names: list[str] = []
    for n in members:
        for value in _named_widgets(n, object_info).values():
            if isinstance(value, str) and _MODEL_FILE_RE.search(value):
                names.append(value)
    return names


def _wired_input(node: Node, name: str) -> bool:
    """True if this widget has been converted to an input and has a link feeding
    it - i.e. the value comes from upstream and is NOT hand-editable."""
    slot = node.input_by_name(name)
    return slot is not None and slot.link is not None


def _negative_samplers(wf: Workflow, node: Node, depth: int = 0) -> list[Node]:
    """Nodes whose ``negative`` input this node's conditioning reaches."""
    found: list[Node] = []
    if depth > 5:
        return found
    for out in node.outputs:
        for lid in out.links:
            link = wf.links.get(lid)
            target = wf.nodes.get(link.target_id) if link is not None else None
            if target is None or link is None or link.target_slot >= len(target.inputs):
                continue
            if target.inputs[link.target_slot].name.lower() == "negative":
                found.append(target)
            else:
                found.extend(_negative_samplers(wf, target, depth + 1))
    return found


def _negative_is_inert(wf: Workflow, node: Node, object_info: dict[str, Any]) -> bool:
    """True when every sampler/guider this negative prompt feeds runs at a
    hand-set CFG <= 1, where the negative branch has no effect at all."""
    samplers = _negative_samplers(wf, node)
    if not samplers:
        return False
    for sampler in samplers:
        cfg = _named_widgets(sampler, object_info).get("cfg")
        if (
            _wired_input(sampler, "cfg")
            or not isinstance(cfg, int | float)
            or isinstance(cfg, bool)
            or cfg > 1.0
        ):
            return False
    return True


def _is_orphan(node: Node, object_info: dict[str, Any]) -> bool:
    """Feeds nothing and is no output itself: a leftover, not a knob."""
    if node.type == PRIMITIVE_TYPE and node.outputs and not any(o.links for o in node.outputs):
        return True
    schema = object_info.get(node.type)
    if schema is None:
        return False
    outs = {str(t).upper() for t in (schema.get("output") or [])}
    # a STRING-only "output_node" is a text box flagged for its UI preview
    # (see _classify_by_schema), not a terminal writer
    writes = schema.get("output_node") and not (outs and outs <= {"STRING"})
    return not writes and not any(o.links for o in node.outputs)


def _is_model_patch(node: Node, object_info: dict[str, Any]) -> bool:
    """MODEL->MODEL patch (ModelSamplingFlux, FreSca...) holding no model file:
    tuned machinery, not a knob. LoraLoaderModelOnly holds a file, so it is."""
    schema = object_info.get(node.type) or {}
    outs = {str(t).upper() for t in (schema.get("output") or [])}
    ins = {
        str(spec[0]).upper()
        for section in ("required", "optional")
        for spec in (schema.get("input", {}).get(section, {}) or {}).values()
        if isinstance(spec, list | tuple) and spec and isinstance(spec[0], str)
    }
    if outs != {"MODEL"} or "MODEL" not in ins:
        return False
    values = node.widgets_values if isinstance(node.widgets_values, list) else []
    return not any(isinstance(v, str) and _MODEL_FILE_RE.search(v) for v in values)


def _has_unwired_choice(node: Node, object_info: dict[str, Any]) -> bool:
    """An unwired combo or prompt-text widget, judged from the SCHEMA (names and
    types), never from saved values - those can be misaligned on packs whose JS
    reorders widgets."""
    from . import widgets as w

    schema = object_info.get(node.type) or {}
    for section in ("required", "optional"):
        for name, spec in (schema.get("input", {}).get(section, {}) or {}).items():
            if not w.is_widget_input(spec) or _wired_input(node, name):
                continue
            if name in _PROMPT_WIDGETS or w.combo_choices(spec):
                return True
    return False


def _unused_nodes(wf: Workflow, object_info: dict[str, Any], staged: set[int]) -> set[int]:
    """Staged nodes no output node depends on - ComfyUI never runs them. Empty
    when the graph has no output yet (half-built), and a class the instance
    doesn't know is never judged."""
    outputs = [n for n in staged if (object_info.get(wf.nodes[n].type) or {}).get("output_node")]
    if not outputs:
        return set()
    feeders: dict[int, list[int]] = {}
    for link in wf.links.values():
        feeders.setdefault(link.target_id, []).append(link.origin_id)
    reached, todo = set(), list(outputs)
    while todo:
        nid = todo.pop()
        if nid not in reached:
            reached.add(nid)
            todo += feeders.get(nid, [])
    return {
        n for n in staged - reached
        if wf.nodes[n].type in object_info or wf.nodes[n].type in VIRTUAL_TYPES
    }


def _is_distilled(guidance: dict[str, Any] | None) -> bool:
    """The family itself only runs at CFG 1 (its floor caps cfg at 1)."""
    cfg = ((guidance or {}).get("sampling") or {}).get("cfg")
    return isinstance(cfg, dict) and isinstance(cfg.get("max"), int | float) and cfg["max"] <= 1


# a seed only steers the image on a node that makes noise, latents or images;
# an LLM/prompt node's seed is set-once machinery, not a per-run control
_IMAGE_OUTPUTS = {"NOISE", "LATENT", "IMAGE"}


def _panel_stage(
    wf: Workflow, node: Node, object_info: dict[str, Any], stage: str, guidance: dict[str, Any] | None = None
) -> str:
    """layout="panel": what a user edits between runs (green knobs, plus
    samplers/detailers with unwired steps/cfg/seed...) vs the plumbing that
    connects them. Model/VAE/encoder loaders are set once, so they are plumbing;
    LoRA loaders stay controls. Knobs the family pins (6 fixed steps) don't count."""
    if stage == "models" and "lora" not in node.type.lower():
        return "plumbing"
    if _is_knob(wf, node, object_info, stage):
        return "controls"
    if _is_orphan(node, object_info) or _is_model_patch(node, object_info):
        return "plumbing"
    named = _named_widgets(node, object_info)
    editable = set(knobs._KNOB_EFFECTS) - {"control_after_generate", "batch_size"}
    outs = {str(t).upper() for t in ((object_info.get(node.type) or {}).get("output") or [])}
    for k, value in named.items():
        if k not in editable or _wired_input(node, k) or knobs.locked_value(k, value, guidance):
            continue
        if k in ("seed", "noise_seed") and not outs & _IMAGE_OUTPUTS:
            continue
        return "controls"
    return "plumbing"


def _is_knob(wf: Workflow, node: Node, object_info: dict[str, Any], stage: str | None) -> bool:
    """A node a user edits by hand (organize paints these green)."""
    if stage == "unused":
        return False  # editing it changes nothing
    slots = set(_safe_slots(node, object_info))
    prompt_knobs = slots & _PROMPT_WIDGETS
    # a text/prompt knob that is wired from upstream isn't editable - don't
    # paint it "touch me" green (that combination misleads a human reader).
    # "inputs" (a bare encoder box) and "prompt_build" (a wildcard bank/
    # LLM step's own text) are the two stages where a prompt knob can be
    # genuinely hand-typed; classify() never routes a WIRED one into
    # either, so the wired check below is redundant-but-cheap insurance.
    editable_prompt_knob = (
        stage in ("inputs", "prompt_build")
        and any(not _wired_input(node, name) for name in prompt_knobs)
        # a negative prompt at CFG 1 changes nothing - not a knob
        and not (
            _prompt_role(wf, node) == "negative"
            and _negative_is_inert(wf, node, object_info)
        )
    )
    canvas_knob = _is_canvas_node(node.type) and any(
        not _wired_input(node, name)
        for name in slots
        if name != "batch_size" and "__" not in name
    )
    has_values = bool(node.widgets_values)
    return not _is_orphan(node, object_info) and (
        node.type in _INPUT_CLASSES
        or editable_prompt_knob
        or canvas_knob
        # a primitive IS a hand-set value, whatever socket it mirrors
        or knobs.is_primitive_value(node, object_info)
        # model/LoRA pickers - but not MODEL->MODEL tuning patches
        or (stage == "models" and has_values and not _is_model_patch(node, object_info))
        # prompt builders: character/style pickers, wildcard banks
        or (
            stage == "prompt_build"
            and not _is_display_companion(node, object_info)
            and _has_unwired_choice(node, object_info)
        )
    )


def _paint_knobs(wf: Workflow, object_info: dict[str, Any], stage_of_key: dict[int, str]) -> list[str]:
    """Highlight user-editable knobs green. Returns the painted nodes, '#id title'."""
    painted: list[str] = []
    for node in wf.nodes.values():
        if _is_knob(wf, node, object_info, stage_of_key.get(node.id)):
            node.color, node.bgcolor = GREEN
            painted.append(f"#{node.id} {node.title or node.type}")
        elif (node.color, node.bgcolor) == GREEN:
            # organize is idempotent, so a node that STOPPED being a knob (its
            # prompt got wired from upstream, say) must lose the "touch me"
            # green too - a stale highlight tells the reader to edit a box they
            # can't type into. Only our own swatch is cleared; a colour a human
            # picked is left alone.
            node.color, node.bgcolor = None, None
    return painted


def _is_partial_denoise(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value < 1.0


# guidance text comes from YAML and from what agents recorded: keep notes typable
_PLAIN_TEXT = str.maketrans({
    "\u2014": "-", "\u2013": "-", "\u2026": "...", "\u2192": "->", "\u00a0": " ",
    "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
})


def _wrap(text: str, width: int = 58) -> str:
    return "\n".join(textwrap.fill(line, width) for line in text.splitlines())


def _graph_knobs(members: list[Node], object_info: dict[str, Any]) -> set[str]:
    """Widget + connected-input names actually present on this stage's nodes -
    the ground truth for what a 'safe ranges' note is allowed to mention. A
    node without a 'cfg' widget in its schema (BasicGuider/SamplerCustomAdvanced
    - H3's guidance-distilled chain) must never have CFG guidance asserted
    about it, however confident the family guidance text is."""
    knobs: set[str] = set()
    for n in members:
        knobs |= set(_safe_slots(n, object_info))
        knobs |= {slot.name for slot in n.inputs}
    return knobs


_MEDIA_INPUT_TYPES = {"IMAGE": "images", "AUDIO": "audio", "VIDEO": "video"}


def _output_medium(members: list[Node], object_info: dict[str, Any]) -> str:
    """What an output-stage node actually writes, read from its OWN declared
    input types - never hardcoded. Mixed or undetermined falls back to the
    honest generic 'files' rather than guessing."""
    media: set[str] = set()
    for n in members:
        schema = object_info.get(n.type) or {}
        input_types = {
            str(spec[0]).upper()
            for section in ("required", "optional")
            for spec in (schema.get("input", {}).get(section, {}) or {}).values()
            if isinstance(spec, list | tuple) and spec and isinstance(spec[0], str)
        }
        for type_name, label in _MEDIA_INPUT_TYPES.items():
            if type_name in input_types:
                media.add(label)
    if len(media) == 1:
        return next(iter(media))
    return "files"


_RESOLUTION_SHOWN = 8


def _resolution_text(resolutions: Any) -> str | None:
    """Render a family's resolutions field - list form (["1024x1024", ...])
    or the richer learned-overlay dict form ({"note": ..., "native": {ratio:
    [w, h]}}) - into one line for the Inputs band. Never invents a value:
    returns None when the field is absent or an unrecognized shape."""
    if isinstance(resolutions, list) and resolutions:
        shown = ", ".join(str(r) for r in resolutions[:_RESOLUTION_SHOWN])
        more = len(resolutions) - _RESOLUTION_SHOWN
        return f"Native resolutions: {shown}" + (f" (+{more} more)." if more > 0 else ".")
    if isinstance(resolutions, dict):
        parts: list[str] = []
        if isinstance(resolutions.get("note"), str):
            parts.append(resolutions["note"])
        native = resolutions.get("native")
        if isinstance(native, dict) and native:
            pairs = []
            for ratio, dims in list(native.items())[:_RESOLUTION_SHOWN]:
                if isinstance(dims, list | tuple) and len(dims) == 2:
                    pairs.append(f"{ratio} {dims[0]}x{dims[1]}")
            if pairs:
                parts.append("Native sizes by aspect: " + ", ".join(pairs) + ".")
        return " ".join(parts) if parts else None
    return None


def _size_sources(wf: Workflow, canvases: list[Node], object_info: dict[str, Any]) -> list[str]:
    """Names of the nodes wired into the canvases' width/height (a resolution
    picker, a primitive) - there, not on the canvas, is where the size is set."""
    names: list[str] = []
    for canvas in canvases:
        for dim in ("width", "height"):
            slot = canvas.input_by_name(dim)
            link = wf.links.get(slot.link) if slot is not None and slot.link is not None else None
            source = wf.nodes.get(link.origin_id) if link is not None else None
            if source is not None:
                names.append(
                    source.title or (object_info.get(source.type) or {}).get("display_name") or source.type
                )
    return list(dict.fromkeys(names))


def _note_text(
    stage: str,
    wf: Workflow,
    object_info: dict[str, Any],
    guidance: dict[str, Any] | None,
    members: list[Node],
    title: str | None = None,
    wrap_width: int = 58,
) -> str | None:
    g = guidance or {}
    family = g.get("display_name", "this model")
    notes = g.get("notes", {})
    lines: list[str] = []
    source_lines: list[str] = []
    table_members = members
    if stage == "models":
        lines.append("Swap models here to change the whole look.")
        if notes.get("loaders"):
            lines.append(notes["loaders"])
        # curated download links only - never a synthesized URL. Matched
        # against this band's actual filenames, so an unrelated family's
        # sources entry (a different checkpoint) never appears here.
        for src in knowledge.matching_sources(g, _member_filenames(members, object_info)):
            if src["url"]:
                source_lines.append(f"- {src['what']}: {src['url']}")
    elif stage == "prompt_build":
        # a producer node (wildcard bank, concatenator, LLM/VLM prompt step) -
        # the reader edits ITS pieces, not the wired encoder box further along
        lines.append(
            "Builds the final prompt automatically (word banks, concatenation, "
            "or an LLM/VLM step) - edit the pieces here; the wired prompt box "
            "further along can't be typed into."
        )
        if notes.get("conditioning"):
            lines.append(notes["conditioning"])
    elif stage == "conditioning":
        # pure wiring: an encoder/apply node fed either by a hand-typed prompt
        # box in Inputs or by Prompt Building - nothing here is user-editable
        # a size picker (ResolutionSelector) can sit here too: then the table has knobs
        sized = any(
            k in ("aspect_ratio", "megapixels") and not _wired_input(n, k)
            for n in members for k in _named_widgets(n, object_info)
        )
        lines.append(
            ("Wires the prompt into the model - only the size knobs below are edited "
             if sized else "Wires the prompt into the model - nothing to edit ")
            + "here; change the prompt itself upstream (Inputs or Prompt Building)."
        )
    elif stage == "sampling":
        graph_knobs = _graph_knobs(members, object_info)
        sampling = g.get("sampling", {})
        # the graph's own steps/cfg (steps on BasicScheduler, cfg on CFGGuider,
        # or both on a KSampler). The family numbers are a REFERENCE for the
        # base model; when the graph sits outside them (a turbo/lightning LoRA
        # arrives through lora_name, which variant matching deliberately
        # ignores) quoting them would contradict the graph
        current: dict[str, Any] = {}
        # base pass first: a refiner/detail pass (denoise < 1) runs its own
        # short schedule and would read as "outside the reference"
        named = [_named_widgets(n, object_info) for n in members]
        base = [v for v in named if not _is_partial_denoise(v.get("denoise"))]
        for widgets in base + [v for v in named if v not in base]:
            for k, v in widgets.items():
                if k in ("steps", "cfg"):
                    current.setdefault(k, v)
        outside = any(
            isinstance((v := current.get(k)), int | float)
            and not isinstance(v, bool)
            and isinstance((b := sampling.get(k) or {}).get("min"), int | float)
            and isinstance(b.get("max"), int | float)
            and not b["min"] <= v <= b["max"]
            for k in ("steps", "cfg")
        )
        if outside:
            ref = ", ".join(
                f"{label} {b['min']}-{b['max']}"
                for k, label in (("steps", "steps"), ("cfg", "CFG"))
                if isinstance((b := sampling.get(k) or {}).get("min"), int | float)
                and isinstance(b.get("max"), int | float)
            )
            shown = ", ".join(f"{k}={current[k]}" for k in ("steps", "cfg") if k in current)
            lines.append(
                f"Note: this graph runs {shown}, outside {family}'s base reference ({ref}) - "
                "likely an acceleration LoRA or variant; the base-model sampling numbers are omitted."
            )
        elif notes.get("sampling"):
            lines.append(notes["sampling"])
        if notes.get("latent"):
            lines.append(notes["latent"])
        cfg_block = sampling.get("cfg") or {}
        # a prose statement (H3: "No CFG - guidance-distilled") beats a numeric
        # range when there isn't one - but only when the graph actually has a
        # cfg knob to talk about (BasicGuider/SamplerCustomAdvanced don't)
        if not outside and isinstance(cfg_block.get("note"), str) and "cfg" in graph_knobs:
            lines.append(cfg_block["note"])
        # each clause requires BOTH a real numeric min/max AND the knob being
        # present on this graph's actual sampling nodes - the bug this fixes
        # rendered "Safe ranges: CFG None-None, steps None-None." from a
        # learned overlay whose cfg block was prose-only, with no numbers
        range_clauses = [
            f"{label} {block['min']}-{block['max']}"
            for knob_key, label in (("cfg", "CFG"), ("steps", "steps"))
            if knob_key in graph_knobs
            and isinstance((block := sampling.get(knob_key) or {}).get("min"), int | float)
            and isinstance(block.get("max"), int | float)
        ]
        if range_clauses and not outside:
            lines.append("Family reference: " + ", ".join(range_clauses) + ".")
    elif stage == "post":
        for technique, settings in (g.get("techniques") or {}).items():
            hint = technique.replace("_", " ")
            if any(hint.split()[0] in n.type.lower() for n in members) and settings.get("note"):
                lines.append(settings["note"])
        if not lines:
            # no technique guidance matched: describe what's actually here
            # (never claim tuning or refer to spatial position - layouts vary)
            steps = list(
                dict.fromkeys(
                    n.title or (object_info.get(n.type) or {}).get("display_name") or n.type
                    for n in members
                )
            )
            listed = ", ".join(steps[:4]) + (", ..." if len(steps) > 4 else "")
            lines.append(f"Extra image steps applied after generation: {listed}.")
    elif stage == "unused":
        lines.append(
            "No output depends on these nodes, so they never run. Wire them in, or "
            "delete them."
        )
        table_members = []  # their knobs change nothing
    elif stage == "controls":
        lines.append("Everything you normally change between runs. Green nodes are knobs.")
    elif stage == "plumbing":
        lines.append("The machinery that wires the controls together - normally left alone.")
        table_members = []  # its knobs live in Controls
    elif stage == "output":
        medium = _output_medium(members, object_info)
        # "video"/"audio" are mass nouns (singular verb); "images"/"files" are
        # plural - confirmed live: "Finished video land here" read wrong
        verb = "lands" if medium in ("video", "audio") else "land"
        lines.append(f"Finished {medium} {verb} here (check the filename prefix).")
    elif stage == "inputs":
        if any(n.type in _INPUT_CLASSES for n in members):
            lines.append("Load your source image/media here.")
        canvases = [n for n in members if _is_canvas_node(n.type)]
        if canvases:
            sources = _size_sources(wf, canvases, object_info)
            lines.append(
                f"The image size comes from {', '.join(sources)} - set it there."
                if sources
                else "Set the image size (width / height / batch) here."
            )
            res_text = _resolution_text(g.get("resolutions"))
            if res_text:
                lines.append(res_text)
        if any(knobs.is_primitive_value(n, object_info) for n in members):
            lines.append(
                "The green value boxes here feed settings further along the "
                "graph - change them here, not at the node they connect to."
            )
        # classify() only ever routes an UNWIRED prompt/wildcard box here, so
        # every prompt-widget member in this band is directly hand-editable
        if any(_PROMPT_WIDGETS & set(_safe_slots(n, object_info)) for n in members):
            lines.append("Type what you want in the green prompt box(es) here.")
            if notes.get("conditioning"):
                lines.append(notes["conditioning"])
    # a knob table and technique tradeoffs apply to ANY stage generically (a
    # LoRA's strength_model in Models, a sampler's steps in Sampling, an
    # upscale node's feather in Post, ...) - knob_rows/technique_note only
    # ever match nodes that actually carry a glossary-known widget/pattern,
    # so this naturally comes back empty for stages with nothing to say
    locked: list[str] = []
    table_rows = knobs.knob_rows(table_members, object_info, guidance, locked)
    if locked:
        lines.append(f"Fixed by the model - leave as is: {', '.join(dict.fromkeys(locked))}.")
    technique_lines = [
        f"**{n.title or n.type}**: {note}"
        for n in members
        if (note := knobs.technique_note(n.type, distilled=_is_distilled(guidance)))
    ]
    if not lines and not table_rows and not technique_lines and not source_lines:
        return None
    note_title = title or dict((k, t) for k, t, _ in STAGES)[stage]
    parts = [f"### {note_title}"]
    if lines:
        parts.append("\n\n".join(_wrap(line, wrap_width) for line in lines))
    if table_rows:
        header = "| knob | now | range / choices | effect |\n|---|---|---|---|"
        parts.append(header + "\n" + "\n".join(table_rows))
    if technique_lines:
        parts.append("\n\n".join(_wrap(line, wrap_width) for line in technique_lines))
    if source_lines:
        # bare URLs are never passed through _wrap - textwrap would break a
        # long link across physical lines and cost it its copy-pastability
        parts.append("Where to get these files:\n" + "\n".join(source_lines))
    return "\n\n".join(parts)


def _park_foreign_notes(wf: Workflow, stage_of: dict[int, int]) -> list[str]:
    """Human-authored Note/MarkdownNote nodes are excluded from the staged
    layout (they aren't classified/positioned), so when the layout moves
    everything around them, they stay put and land on top of it - the 49
    overlapping pairs a real session hit with 7 hand-written MarkdownNotes.

    Park only the ones that actually collide with something. A foreign note
    sitting in clear space was placed there on purpose and must not move -
    only a note in the way gets relocated, into a column left of the graph."""
    foreign = [
        n
        for n in wf.nodes.values()
        if n.type in ("Note", "MarkdownNote") and n.properties.get("draftsman") != NOTE_MARKER
    ]
    if not foreign:
        return []
    others = [wf.nodes[nid] for nid in stage_of]

    def collides(note: Node) -> bool:
        x0, y0 = note.pos[0], note.pos[1]
        x1, y1 = x0 + note.size[0], y0 + note.size[1]
        return any(
            x0 < o.pos[0] + o.size[0]
            and o.pos[0] < x1
            and y0 < o.pos[1] + o.size[1]
            and o.pos[1] < y1
            for o in others
        )

    to_park = [n for n in foreign if collides(n)]
    park_x = -max((n.size[0] for n in to_park), default=0.0) - X_GUTTER
    y_cursor = 0.0
    parked = []
    for note in to_park:
        note.pos = [park_x, y_cursor]
        y_cursor += note.size[1] + Y_GAP
        text = str((note.widgets_values or [""])[0]).strip().splitlines()
        name = note.title or (text[0][:40] if text else note.type)
        parked.append(f"#{note.id} {name!r} -> column left of the graph at x={park_x:g}, y={note.pos[1]:g}")
    return parked


def annotate(
    wf: Workflow,
    object_info: dict[str, Any],
    learned_dir: Path | str | None = None,
    layout: str = "pipeline",
) -> dict[str, Any]:
    """Organize, group, title, highlight, and annotate the workflow in place.
    layout="panel" groups by what a user edits (Controls | Pipeline |
    Unconnected) instead of by pipeline stage.

    Four ordered phases so a later one can always see (and fix) what an
    earlier one produced: (1) lay out nodes into stage bands, (2) place
    guidance notes above each band, (3) resolve any overlaps that survived -
    including human-authored notes the layout never touches, (4) compute group
    bounds from the FINAL positions, so a moved note's group never traps the
    empty space it left behind."""
    # drop notes we generated on a previous run (idempotency); keep human notes
    for nid in [
        n.id for n in wf.nodes.values() if n.properties.get("draftsman") == NOTE_MARKER
    ]:
        wf.remove_node(nid)
    # the relayout moves every node, so no old group box still fits - but a
    # human's groups vanishing silently is a surprise, so name them in the report
    generated = {title for _, title, _ in STAGES} | _EXTRA_GROUP_TITLES | _LEGACY_GROUP_TITLES
    own_groups = [g.title for g in wf.groups if g.title not in generated]
    wf.groups = []

    detail = knowledge.detect_family_detail(wf, object_info, learned_dir=learned_dir)
    family = detail["family"]
    guidance = None
    if family:
        # variant matching (turbo/lightning/...) must look at the DIFFUSION
        # MODEL's own filename, never a LoRA's - a LoRA named "...turbo..."
        # must not select the turbo variant of an unrelated base model
        filenames = knowledge.primary_model_filenames(wf, object_info)
        guidance = knowledge.get_guidance(
            family, model_filename=filenames[0] if filenames else None, learned_dir=learned_dir
        )

    stage_of_key: dict[int, str] = {}
    undecided: set[int] = set()
    for node in wf.nodes.values():
        if node.type in ("Note", "MarkdownNote"):
            continue
        key = classify(node, object_info, default="")
        if not key:
            undecided.add(node.id)
        stage_of_key[node.id] = key or "sampling"
    _restage_by_graph(wf, object_info, stage_of_key, undecided)
    # display nodes follow whatever they display (stage + position)
    companion_of = _companion_sources(wf, object_info, stage_of_key)
    knob_stage = dict(stage_of_key)  # knob judgement needs the pipeline stage
    unused = _unused_nodes(wf, object_info, set(stage_of_key))
    for nid in stage_of_key:
        if layout == "panel":
            stage_of_key[nid] = _panel_stage(wf, wf.nodes[nid], object_info, knob_stage[nid], guidance)
        if nid in unused:
            stage_of_key[nid] = "unused"
    for nid, src in companion_of.items():
        stage_of_key[nid] = stage_of_key[src]  # displays stay beside their source
    stage_of = {nid: _STAGE_INDEX[key] for nid, key in stage_of_key.items()}
    titled = _title_nodes(wf, object_info)  # before layout: a title sets a node's minimum width
    # phase 1: lay out
    band_boxes = apply_staged_layout(wf, object_info, stage_of, companion_of=companion_of)
    foreign_parked = _park_foreign_notes(wf, stage_of)

    painted = _paint_knobs(wf, object_info, {n: "unused" if n in unused else s for n, s in knob_stage.items()})
    notes_added = 0

    members_by_stage: dict[int, list[Node]] = {}
    for nid, stage in stage_of.items():
        members_by_stage.setdefault(stage, []).append(wf.nodes[nid])

    # phase 2: place notes (group bounds are NOT computed yet - they depend on
    # final, post-resolve positions, which don't exist until phase 3 runs)
    stage_meta: list[tuple[int, str, str, int | None]] = []
    for stage_index in sorted(band_boxes):
        key, default_title, color = STAGES[stage_index]
        members = members_by_stage.get(stage_index, [])
        if not members:
            continue
        min_x = min(n.pos[0] for n in members)
        min_y = min(n.pos[1] for n in members)
        max_x = max(n.pos[0] + n.size[0] for n in members)
        # Dynamic title for models stage: only mention LoRAs if a LoRA loader is present
        title = default_title
        if key == "models":
            has_lora = any(
                "lora" in n.type.lower()
                and "loaders" in (object_info.get(n.type, {}).get("category") or "").lower()
                for n in members
            )
            if not has_lora:
                title = "Models"
        elif key == "inputs" and all(_is_canvas_node(n.type) for n in members):
            title = "Image Size"
        elif key == "inputs" and all(
            _PROMPT_WIDGETS & set(_safe_slots(n, object_info)) for n in members
        ):
            title = "Prompts"
        note_w = max(min(max_x - min_x, 380.0), 300.0)
        # wrap to the note's REAL width, not a fixed column count, so the
        # height estimate below matches what actually renders
        wrap_width = max(20, int(note_w // 7))
        text = _note_text(key, wf, object_info, guidance, members, title=title, wrap_width=wrap_width)
        note_id: int | None = None
        if text:
            # frontend renders markdown at ~17px/line; blank separator lines
            # collapse, headings add a little
            rendered_lines = sum(1 for line in text.splitlines() if line.strip())
            note_h = 17.0 * rendered_lines + 70.0
            note = wf.add_node("MarkdownNote", title=title)
            note.widgets_values = [text.translate(_PLAIN_TEXT)]
            note.size = [note_w, note_h]
            note.pos = [min_x, min_y - note_h - Y_GAP]
            note.color, note.bgcolor = NOTE_COLOR
            note.properties["draftsman"] = NOTE_MARKER
            notes_added += 1
            note_id = note.id
        stage_meta.append((stage_index, title, color, note_id))

    # phase 3: resolve overlaps - a too-wide note poking into a neighboring
    # band, a parked foreign note whose column undershot, or anything else
    # phases 1-2 couldn't rule out. Nodes only ever move down, never sideways.
    overlap_warning = None
    resolve_overlaps(wf)
    from .lint import lint  # local import: lint.py imports from this module

    surviving = [f for f in lint(wf, object_info) if f["code"] == "overlap"]
    if surviving:
        overlap_warning = surviving[0]["message"]

    # phase 4: group bounds from FINAL positions - computed last so a note (or
    # anything else) that phase 3 moved is never left outside its own group.
    # Same helper edit_workflow's add_group/set_group ops use, so a hand-made
    # group and a generated one are geometrically identical.
    for stage_index, title, color, note_id in stage_meta:
        members = members_by_stage[stage_index]
        boxed = list(members)
        if note_id is not None and note_id in wf.nodes:
            boxed.append(wf.nodes[note_id])
        wf.group_from_nodes(title, [n.id for n in boxed], color=color)
    report: dict[str, Any] = {
        "family": family,
        "variant": (guidance or {}).get("variant"),
        "stages": {STAGES[i][0]: len(m) for i, m in sorted(members_by_stage.items())},
        "applied": {
            "layout": "staged pipeline bands (nodes repositioned; preview/Show Text "
            "nodes sit beside their source)",
            "groups": [f"#{g.id} {g.title}" for g in wf.groups],
            "guidance_notes_added": notes_added,
            "nodes_retitled": titled,
            "knobs_highlighted_green": len(painted),
            "knobs": painted[:20],
            "foreign_notes_parked": len(foreign_parked),
        },
    }
    if foreign_parked:
        report["parked_notes"] = foreign_parked[:10]
    if own_groups:
        report["groups_replaced"] = (
            f"{own_groups}: the user's own groups no longer fit the new layout and "
            "were replaced - tell them; re-import the saved workflow to undo"
        )
    if family:
        report["family_matched_on"] = detail["matched_on"]
    else:
        report["family_note"] = (
            "no model family detected - notes are generic; get_model_guidance + "
            "record_learning teach one"
        )
    if overlap_warning:
        # honest failure: organize_workflow must never silently ship a layout
        # it has itself diagnosed as broken
        report["warning"] = f"layout still has overlaps after auto-resolve: {overlap_warning}"
    return report
