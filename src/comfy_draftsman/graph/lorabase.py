"""Which model each LoRA lands on, and whether its training base names a
different variant of that model (a Base-trained character LoRA on SFT).

Pure: the server fetches each LoRA's ``ss_base_model_version`` and passes it in.
"""

from __future__ import annotations

import re
from typing import Any

from . import widgets as w
from .model import MODE_BYPASS, MODE_MUTE, Node, Workflow

# variant words a training base or model filename names; two different ones in
# the same family mean the LoRA was trained for the other variant
_VARIANTS = {"base", "sft", "dev", "schnell", "turbo", "distill", "distilled", "lightning", "edit"}
_MODEL_EXT = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".sft")


def _tokens(text: str) -> set[str]:
    stem = text.replace("\\", "/").rsplit("/", 1)[-1]
    for ext in _MODEL_EXT:
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
    return set(re.findall(r"[a-z]+|[0-9]+", stem.lower()))


# precision/quantization words in a filename: a bf16-trained LoRA on an int8 file
# of the same variant is the same model
_PRECISION = {"bf", "fp", "int", "nf", "convrot", "scaled", "e", "m", "fn", "q", "k", "gguf", "mixed", "fp16"}
# metadata keys that can name the training checkpoint; kohya's version key often
# names only the family ("moss_image"), its model-name key the exact file
_BASE_KEYS = ("ss_base_model_version", "ss_sd_model_name", "base_model", "base")


def training_base(meta: dict[str, Any]) -> str | None:
    """The first metadata value naming a model variant, else the version key."""
    values = [v for k in _BASE_KEYS if isinstance(v := meta.get(k), str) and v]
    return next((v for v in values if _tokens(v) & _VARIANTS), values[0] if values else None)


def variant_mismatch(base_version: str, model_file: str) -> bool:
    """True when the base names a variant the model file does not, both name a
    variant, and the base's family words all appear in the filename. A fine-tune
    whose name carries no variant word stays silent - unknown is not a finding."""
    base, model = _tokens(base_version), _tokens(model_file)
    family = {t for t in base - _VARIANTS - _PRECISION if not t.isdigit() and t != "v"}
    base_var, model_var = base & _VARIANTS, model & _VARIANTS
    return bool(family and family <= model and base_var and model_var and not base_var & model_var)


def _live(node: Node | None) -> bool:
    return node is not None and node.mode not in (MODE_MUTE, MODE_BYPASS)


def lora_names(node: Node, object_info: dict[str, Any]) -> list[str]:
    """LoRA files a node applies: a LoRA Manager list's active entries (bare
    names), or a ``lora_name`` widget."""
    values = node.widgets_values if isinstance(node.widgets_values, list) else []
    if values and isinstance(values[0], dict) and isinstance(values[0].get("last_used"), list):
        # a LoRA Manager randomizer: what it picked last run (folder/name, no extension)
        return [e["name"] for e in values[0]["last_used"] if isinstance(e, dict) and isinstance(e.get("name"), str)]
    names = w.saved_widget_names(node.properties, node.widgets_values, node.type)
    if names and "loras" in names:
        entries = node.widgets_values[names.index("loras")]
        return [
            e["name"] for e in (entries if isinstance(entries, list) else [])
            if isinstance(e, dict) and isinstance(e.get("name"), str) and e.get("active", True) is not False
        ]
    try:
        value = w.widgets_to_named(node.type, node.widgets_values, object_info).get("lora_name")
    except (ValueError, KeyError, TypeError):
        return []
    return [value] if isinstance(value, str) and value.lower().endswith(_MODEL_EXT) else []


def _model_file(wf: Workflow, node: Node, depth: int = 12) -> str | None:
    """The model file at the root of the MODEL chain feeding ``node``: the first
    upstream node that outputs MODEL without taking one."""
    for _ in range(depth):
        slot = node.input_by_name("model")
        if slot is None or slot.link not in wf.links:
            return None
        nxt = wf.nodes.get(wf.links[slot.link].origin_id)
        if nxt is None:
            return None
        node = nxt
        if node.input_by_name("model") is None:
            values = node.widgets_values.values() if isinstance(node.widgets_values, dict) else node.widgets_values or []
            return next((v for v in values if isinstance(v, str) and v.lower().endswith(_MODEL_EXT)), None)
    return None


def _model_consumer(wf: Workflow, node: Node, depth: int = 4) -> Node | None:
    """A node with no model input (a LoRA stacker) applies through whatever its
    stack output feeds: follow it downstream to the first node that has one."""
    frontier = [node]
    for _ in range(depth):
        nxt = []
        for cur in frontier:
            for out in cur.outputs:
                for lid in out.links:
                    target = wf.nodes.get(wf.links[lid].target_id) if lid in wf.links else None
                    if not _live(target):
                        continue
                    assert target is not None
                    if target.input_by_name("model") is not None:
                        return target
                    nxt.append(target)
        frontier = nxt
    return None


def lora_targets(wf: Workflow, object_info: dict[str, Any]) -> list[tuple[int, str, str]]:
    """(node id, LoRA name, model file it lands on) for every live LoRA."""
    out: list[tuple[int, str, str]] = []
    for node in wf.nodes.values():
        if not _live(node):
            continue
        names = lora_names(node, object_info)
        if not names:
            continue
        carrier = node if node.input_by_name("model") is not None else _model_consumer(wf, node)
        model = _model_file(wf, carrier) if carrier is not None else None
        if model:
            out.extend((node.id, name, model) for name in names)
    return out
