"""Model-family knowledge: bundled floor + persistent learned overlay.

Two layers, deep-merged at read time:

1. **Floor** - curated YAML per family in ``families/``. Sampling ranges,
   native resolutions, technique blocks (face_detailer, hires_fix, ...),
   note text, and variant overrides (turbo/lightning/... matched against the
   model filename). A floor, not a ceiling: last-reviewed dates and research
   directives are part of the data.

2. **Learned** - per-user overlay written by the ``record_learning`` MCP tool
   when the calling agent researches something (a model page's recommended
   FaceDetailer denoise, a new release's guidance value...). Stored as YAML
   in the configured learned dir, merged over the floor in every future
   session, sources tracked. This is how draftsman gets smarter over time
   without shipping stale mega-guides.
"""

from __future__ import annotations

import copy
import fnmatch
import os
import re
import sys
import tempfile
from collections.abc import Callable
from datetime import date
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

# Widgets that name the DIFFUSION MODEL itself - the only reference family
# detection may trust. A LoRA/VAE/CLIP/ControlNet filename can carry any other
# family's name in its own filename (a placeholder LoRA named "LTX23_..." on an
# H3 graph, a "SDXL" merge with "Flux" in its marketing name) without saying
# anything about what the checkpoint/UNet loader actually is.
_PRIMARY_MODEL_WIDGETS = {
    "ckpt_name", "unet_name", "model_name", "model", "checkpoint", "model_path", "diffusion_model",
}
# Auxiliary widgets that can NEVER name the diffusion model - excluded from
# detection even when their value happens to end in a model extension.
_AUX_WIDGET_RE = re.compile(
    r"(^|_)(lora|vae|clip|clip_vision|control_?net|style_model|upscale_model|"
    r"ipadapter|embedding|t5|text_encoder|gligen|photomaker)",
    re.IGNORECASE,
)


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge overlay into base (overlay wins); returns base."""
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


@cache
def _load_floor() -> dict[str, dict[str, Any]]:
    families: dict[str, dict[str, Any]] = {}
    root = resources.files(__package__) / "families"
    for entry in root.iterdir():
        if entry.name.endswith(".yaml"):
            data = yaml.safe_load(entry.read_text(encoding="utf-8"))
            families[data["family"]] = data
    return families


def _learned_path(learned_dir: Path | str, family: str) -> Path:
    safe = re.sub(r"[^a-z0-9_\-]", "_", family.lower())
    return Path(learned_dir) / f"{safe}.yaml"


def _read_learned_file(path: Path) -> dict[str, Any]:
    """A learned overlay file's contents; {} (logged) if it is unreadable, so one
    broken file can't crash detection for every family."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        print(f"[draftsman] skipping unreadable learned file {path}: {e}", file=sys.stderr)
        return {}
    return data if isinstance(data, dict) else {}


def _load_learned(learned_dir: Path | str | None, family: str) -> dict[str, Any] | None:
    if learned_dir is None:
        return None
    path = _learned_path(learned_dir, family)
    if not path.is_file():
        return None
    return _read_learned_file(path) or None


# Top-level guidance keys code reads, and the type each must have. Unknown keys
# are free-form (only get_model_guidance shows them).
_TOP_SHAPES: dict[str, type | tuple[type, ...]] = {
    "display_name": str, "loader": str, "latent_node": str, "research": str,
    "multiple_of": int, "notes": dict, "sampling": dict, "techniques": dict,
    "detect": dict, "hardware": dict, "variants": dict, "loader_nodes": dict,
    "components": dict, "avoid_nodes": dict, "sources": list, "resolutions": (list, dict),
    "native_resolution": dict, "banding": dict,
}
# children of these maps must all have one type (sampling has exceptions below)
_CHILD_SHAPES: dict[str, type] = {
    "notes": str, "sampling": dict, "techniques": dict, "variants": dict,
    "loader_nodes": dict, "avoid_nodes": str,
}
_SAMPLING_LISTS = {"samplers", "schedulers"}
_SAMPLING_STRINGS = {"sampler", "scheduler", "notes"}  # no knob is named notes


def _type_name(kind: type | tuple[type, ...]) -> str:
    kinds = kind if isinstance(kind, tuple) else (kind,)
    return " or ".join({"str": "string", "dict": "mapping"}.get(k.__name__, k.__name__) for k in kinds)


def shape_errors(data: Any) -> list[tuple[str, str]]:
    """(field path, problem) for every field of a guidance block whose type the
    readers (organize notes, knob tables, port, lint) can't handle - a string
    ``notes`` or a dict ``sampler`` crashed organize_workflow outright."""
    if not isinstance(data, dict):
        return [("", "updates must be a mapping")]
    errors: list[tuple[str, str]] = []
    for key, value in data.items():
        want = _TOP_SHAPES.get(key)
        if want is None:
            continue
        if not isinstance(value, want) or isinstance(value, bool):
            child = _CHILD_SHAPES.get(key)
            example = None if child is None else '"text"' if child is str else "{...}"
            name = {"sampling": "cfg", "techniques": "face_detailer"}.get(key, "topic")
            hint = f' (e.g. {{"{key}": {{"{name}": {example}}}}})' if example else ""
            errors.append((key, f"{key} must be a {_type_name(want)}{hint}"))
            continue
        child = _CHILD_SHAPES.get(key)
        if isinstance(value, dict) and child is not None:
            for name, item in value.items():
                if key == "sampling" and name in _SAMPLING_LISTS:
                    ok, shown = isinstance(item, list) and all(isinstance(i, str) for i in item), "list of strings"
                elif key == "sampling" and name == "notes":
                    ok, shown = isinstance(item, str), "string"
                elif key == "sampling" and name in _SAMPLING_STRINGS:
                    # a list = several good choices, best first (a single value is not a lock either)
                    ok = isinstance(item, str) or (
                        isinstance(item, list) and bool(item) and all(isinstance(i, str) for i in item)
                    )
                    shown = "string or list of strings"
                else:
                    ok, shown = isinstance(item, child), _type_name(child)
                if not ok:
                    hint = (
                        f' (e.g. {{"sampling": {{"cfg": {{"default": 3}}}}}} - keys are knob names like cfg/steps/shift, not "{name}")'
                        if key == "sampling" and shown == "mapping" else ""
                    )
                    errors.append((f"{key}.{name}", f"{key}.{name} must be a {shown}{hint}"))
                elif key == "techniques" and isinstance(item, dict) and not isinstance(item.get("note", ""), str):
                    errors.append((f"{key}.{name}", f"techniques.{name}.note must be a string"))
        if key == "detect":
            for extra in sorted(set(value) - {"checkpoint_patterns", "clip_types"}):
                # per-child path: a loaded file loses only this key, not its patterns
                errors.append((f"detect.{extra}", f"detect.{extra} is never read - detect takes only "
                               "checkpoint_patterns (substrings of checkpoint AND unet filenames) and "
                               "clip_types (exact CLIP loader `type` values)"))
            for field in ("checkpoint_patterns", "clip_types"):
                patterns = value.get(field, [])
                if not (isinstance(patterns, list) and all(isinstance(p, str) for p in patterns)):
                    errors.append((key, f"detect.{field} must be a list of strings"))
        if key == "sources" and not all(
            isinstance(s, dict) and isinstance(s.get("match"), list) for s in value
        ):
            errors.append((key, "sources must be a list of {match: [filename], what, url}"))
    return errors


def list_families(learned_dir: Path | str | None = None) -> list[str]:
    names = set(_load_floor())
    if learned_dir is not None:
        directory = Path(learned_dir)
        if directory.is_dir():
            for path in directory.glob("*.yaml"):
                names.add(_read_learned_file(path).get("family", path.stem))
    return sorted(names)


def _matches(filename: str, patterns: list[str]) -> bool:
    name = filename.lower().replace("\\", "/")
    for pattern in patterns:
        p = pattern.lower()
        if ("*" in p and fnmatch.fnmatch(name, p)) or p in name:
            return True
    return False


def get_guidance(
    family: str,
    model_filename: str | None = None,
    learned_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Family guidance: floor <- learned overlay <- matching variant, merged."""
    floor = _load_floor()
    learned = _load_learned(learned_dir, family)
    if family not in floor and learned is None:
        raise KeyError(family)
    data = copy.deepcopy(floor.get(family, {"family": family}))
    if learned:
        overlay = learned.get("data", {}) or {}
        # a file written before record_learning checked shapes: drop the bad
        # fields (a whole section, or one child of it) rather than crash every
        # reader of this family
        overlay = copy.deepcopy(overlay)
        for path, _ in shape_errors(overlay):
            key, _, child = path.partition(".")
            section = overlay.get(key)
            if child and isinstance(section, dict):
                section.pop(child, None)
            else:
                overlay.pop(key, None)
        deep_merge(data, overlay)
        data["learned_sources"] = learned.get("sources", [])
        # before the variant overlay: a variant's own sampler list must still win
        _fold_singular_choices(data.get("sampling"))
    variants = data.pop("variants", {}) or {}
    data["variant"] = None
    if model_filename:
        for variant_name, variant in variants.items():
            if _matches(model_filename, variant.get("patterns", [])):
                overlay = {k: v for k, v in variant.items() if k != "patterns"}
                deep_merge(data, overlay)
                data["variant"] = variant_name
                break
    _fold_singular_choices(data.get("sampling"))
    return data


def _fold_singular_choices(sampling: Any) -> None:
    """A learned overlay says ``sampler: x`` while the floor says ``samplers: [y]``;
    shipping both contradicts itself (and port only reads the lists). Fold the
    singular winner to the front of the plural list so there is one field."""
    if not isinstance(sampling, dict):
        return
    for one, many in (("sampler", "samplers"), ("scheduler", "schedulers")):
        if one in sampling:
            value = sampling.pop(one)
            first = value if isinstance(value, list) else [value]
            rest = [v for v in sampling.get(many) or [] if v not in first]
            sampling[many] = [*first, *rest]


def replaced_leaves(
    old: Any, updates: dict[str, Any], prefix: str = ""
) -> list[tuple[str, Any]]:
    """(dotted key, old value) for every leaf ``updates`` would overwrite with a
    DIFFERENT value - what deep_merge silently discards."""
    if not isinstance(old, dict):
        return []
    found: list[tuple[str, Any]] = []
    for key, new in updates.items():
        if key not in old:
            continue
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(new, dict) and isinstance(old[key], dict):
            found.extend(replaced_leaves(old[key], new, dotted))
        elif old[key] != new:
            found.append((dotted, old[key]))
    return found


def save_learning(
    learned_dir: Path | str,
    family: str,
    updates: dict[str, Any],
    source: str,
) -> Path:
    """Merge researched findings into the persistent learned overlay for a family.

    A leaf the update overwrites is kept under the file's top-level
    ``superseded:`` list (never served by get_guidance, which reads ``data``),
    so a new note can't silently erase an older lesson."""
    path = _learned_path(learned_dir, family)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            existing = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:
            # never overwrite a broken file: it may hold lessons worth recovering
            raise ValueError(f"learned file {path} is not valid YAML ({e}); fix or remove it first") from e
    existing.setdefault("family", family)
    today = date.today().isoformat()
    data = existing.get("data") or {}  # a hand-edited file can hold an empty `data:`
    replaced = replaced_leaves(data, updates)
    if replaced:
        existing.setdefault("superseded", []).extend(
            {"date": today, "key": key, "value": value} for key, value in replaced
        )
    existing["data"] = deep_merge(data, updates)
    sources = existing.setdefault("sources", [])
    sources.append({"date": today, "source": source})
    # write-then-rename: an interrupted write must not leave a truncated file
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            yaml.safe_dump(existing, handle, sort_keys=False, allow_unicode=True)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return path


def _model_refs(wf, object_info: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(widget_name, filename, role) triples for model file references.

    role is "primary" (names the diffusion model/checkpoint itself - the only
    thing family DETECTION may trust), "aux" (LoRA/VAE/CLIP/ControlNet/... -
    can carry any other family's name in its own filename), or "other" (a
    model-shaped filename on a widget that's neither - a fallback detection
    signal, weaker than primary but still real).
    """
    from ..graph import widgets as w  # local import to avoid cycle

    found: list[tuple[str, str, str]] = []
    for node in wf.nodes.values():
        schema = object_info.get(node.type)
        if schema is None:
            continue
        try:
            named = w.widgets_to_named(node.type, node.widgets_values, object_info)
        except ValueError:
            continue
        for key, value in named.items():
            if not isinstance(value, str):
                continue
            is_model_ref = key in _PRIMARY_MODEL_WIDGETS or re.search(
                r"\.(safetensors|ckpt|sft|gguf|pt)$", value
            )
            if not is_model_ref:
                continue
            if key in _PRIMARY_MODEL_WIDGETS and not _AUX_WIDGET_RE.search(key):
                role = "primary"
            elif _AUX_WIDGET_RE.search(key):
                role = "aux"
            else:
                role = "other"
            found.append((key, value, role))
    return found


def matching_sources(guidance: dict[str, Any], filenames: list[str]) -> list[dict[str, str]]:
    """Curated download-source entries (``what``/``url``) whose ``match``
    patterns hit one of the given filenames - never invents a URL, only
    surfaces ones a family YAML or a record_learning call already curated.

    NOT the same key as ``learned_sources`` (research provenance - dates and
    a source string for what record_learning wrote, tracked separately by
    get_guidance). This is model-file download links, keyed ``sources`` on
    the family data itself, e.g.::

        sources:
          - match: ["ae.safetensors"]
            what: "FLUX VAE"
            url: "https://huggingface.co/..."
    """
    hits: list[dict[str, str]] = []
    for entry in guidance.get("sources") or []:
        patterns = entry.get("match") or []
        if any(_matches(fn, patterns) for fn in filenames):
            hits.append({"what": str(entry.get("what", "")), "url": str(entry.get("url", ""))})
    return hits


def model_filenames(wf, object_info: dict[str, Any]) -> list[str]:
    """String widget values that look like model file references (all roles -
    used for search/matching, where a LoRA name is a legitimate signal)."""
    return [filename for _, filename, _ in _model_refs(wf, object_info)]


def primary_model_filenames(wf, object_info: dict[str, Any]) -> list[str]:
    """Filenames that actually name the diffusion model - primary refs first,
    then other model-shaped refs, never aux (LoRA/VAE/CLIP/...). Use this for
    anything that should describe THE model (variant matching, guidance)."""
    primary = [f for _, f, role in _model_refs(wf, object_info) if role == "primary"]
    other = [f for _, f, role in _model_refs(wf, object_info) if role == "other"]
    return primary + other


def _detect_index(learned_dir: Path | str | None) -> dict[str, dict[str, Any]]:
    """Family -> {detect, loader} from the floor, overlaid with learned families.

    Learned overlays can carry their own ``detect``/``loader`` (written via
    record_learning with a detect block), so a model researched once becomes
    self-detecting in later sessions without editing the shipped floor.
    """
    index: dict[str, dict[str, Any]] = {
        name: copy.deepcopy(data) for name, data in _load_floor().items()
    }
    if learned_dir is not None:
        directory = Path(learned_dir)
        if directory.is_dir():
            for path in directory.glob("*.yaml"):
                raw = _read_learned_file(path)
                family = raw.get("family", path.stem)
                data = raw.get("data", {}) or {}
                if family in index:
                    deep_merge(index[family], data)
                else:
                    index[family] = {"family": family, **data}
    return index


def _detect_over_refs(
    refs: list[tuple[str, str, str]], index: dict[str, dict[str, Any]]
) -> tuple[str | None, str | None, str | None]:
    """Best (family, matched_pattern, widget) over the given refs, or all Nones."""
    best_key: tuple[int, int] = (0, 0)
    best_family: str | None = None
    best_pattern: str | None = None
    best_widget: str | None = None
    for widget_name, filename, _role in refs:
        for family, data in index.items():
            patterns = (data.get("detect") or {}).get("checkpoint_patterns", [])
            matched = [p for p in patterns if _matches(filename, [p])]
            if not matched:
                continue
            loader = data.get("loader")
            loader_score = 1
            if (widget_name == "ckpt_name" and loader == "checkpoint") or (
                widget_name in ("unet_name", "model_name") and loader == "unet_clip_vae"
            ):
                loader_score = 2
            longest = max(matched, key=len)
            key = (loader_score, len(longest))
            if key > best_key:
                best_key, best_family, best_pattern, best_widget = key, family, longest, widget_name
    return best_family, best_pattern, best_widget


def detect_family_detail(
    wf, object_info: dict[str, Any], learned_dir: Path | str | None = None
) -> dict[str, str | None]:
    """Family detection from model filenames, disambiguated by loader topology
    and pattern specificity, anchored to the DIFFUSION MODEL - never a LoRA,
    VAE, CLIP, or other auxiliary reference.

    Merge names lie ("...XLFluxPony...DMD" is an SDXL merge, not FLUX), so a
    filename pattern match alone scores 1; a match whose loader widget agrees
    with the family's loader style (ckpt_name for checkpoint families,
    unet_name for split-loader families) scores 2. Ties break on the length of
    the matched pattern, so a specific pattern ("krea2") wins over a generic
    substring of it ("krea") when two families share a loader topology.

    Two passes: primary model references (ckpt_name/unet_name/...) are tried
    first; only if none of them match anything does the weaker "other"
    fallback run (a model-shaped filename on some widget that's neither a
    named primary slot nor a known auxiliary one). Auxiliary references
    (lora_name, vae_name, clip_name, ...) are never considered - a LoRA named
    "LTX23_..." on an H3 checkpoint's graph must not detect as LTX.

    Returns {"family", "matched_on", "widget"} - "matched_on" is the specific
    pattern that won, for a caller to sanity-check a surprising guess.
    """
    # built once: _detect_index globs the learned dir and parses every YAML in
    # it, and find_workflow calls this for each of up to 400 saved workflows -
    # rebuilding it per model reference made that quadratic in disk reads for
    # no benefit (the index can't change mid-call).
    index = _detect_index(learned_dir)
    refs = _model_refs(wf, object_info)
    primary = [r for r in refs if r[2] == "primary"]
    family, pattern, widget = _detect_over_refs(primary, index)
    if family is None:
        other = [r for r in refs if r[2] == "other"]
        family, pattern, widget = _detect_over_refs(other, index)
    if family is None:
        # last resort: a CLIP loader `type` a family claims (CLIPLoader
        # type=moss_image). Opt-in per family: many types (flux2, qwen_image,
        # wan) are shared across families, so a name match alone would guess
        clip_type = _clip_loader_type(wf, object_info)
        for name, data in index.items():
            if clip_type and clip_type in ((data.get("detect") or {}).get("clip_types") or []):
                family, pattern, widget = name, clip_type, "type"
                break
    return {"family": family, "matched_on": pattern, "widget": widget}


def _clip_loader_type(wf, object_info: dict[str, Any]) -> str | None:
    """The `type` widget of the first CLIP loader node, if any."""
    from ..graph import widgets as w  # local import to avoid cycle

    for node in wf.nodes.values():
        if "CLIPLoader" not in node.type or node.type not in object_info:
            continue
        try:
            value = w.widgets_to_named(node.type, node.widgets_values, object_info).get("type")
        except ValueError:
            continue
        if isinstance(value, str):
            return value
    return None


def detect_family(
    wf, object_info: dict[str, Any], learned_dir: Path | str | None = None
) -> str | None:
    """Family detection from model filenames. See detect_family_detail for the
    full mechanics and matched-pattern provenance."""
    return detect_family_detail(wf, object_info, learned_dir=learned_dir)["family"]


# Drivers report a little under the marketing capacity (a "16GB" card reports
# 15.99GB, and some reserve a slice for display), so a floor is met when the
# device is within this much of it. Without the slack every exactly-spec'd card
# would be told it is insufficient.
_VRAM_SLACK_GB = 0.5


def bytes_to_gb(value: Any) -> float | None:
    """Bytes -> GB, rounded to one decimal. None for anything non-numeric -
    /system_stats has been seen returning nulls for a CPU-only device."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return round(float(value) / (1024**3), 1)


def _largest_device(devices: list[dict[str, Any]]) -> tuple[float, float | None] | None:
    """(total_gb, free_gb) of the device with the most VRAM, or None if no
    device reports a usable total. Largest, not first: a laptop with an iGPU at
    index 0 must not be mistaken for the card the render will actually run on."""
    best: tuple[float, float | None] | None = None
    for device in devices or []:
        total = bytes_to_gb(device.get("vram_total"))
        if total is None or total <= 0:
            continue
        if best is None or total > best[0]:
            best = (total, bytes_to_gb(device.get("vram_free")))
    return best


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def fit_verdict(
    guidance: dict[str, Any], devices: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Will this family's model actually run on this hardware? None when there
    is nothing worth saying.

    None - not "ok" - is the common answer, and deliberately so: no curated
    ``hardware`` block, no devices, or a comfortable fit all mean the caller
    emits no key at all. A block that says "everything is fine" is pure token
    cost on every call, forever.

    The comparison is against vram_TOTAL, never vram_free. A free-VRAM shortfall
    is "release the cached model first", not "this model does not fit your GPU" -
    conflating them produces a wrong verdict every time another job is resident.
    Free VRAM gets its own, separately actionable ``tight`` verdict.

    ``hardware`` deep-merges from a variant overlay like every other block, so a
    variant with a genuinely different floor must restate BOTH ``minimum`` and
    ``recommended`` - lowering only one leaves the family's other number in
    place (the same convention sdxl/turbo follows for min/max/default).
    """
    vram = ((guidance.get("hardware") or {}).get("vram_gb")) or {}
    minimum = _num(vram.get("minimum"))
    recommended = _num(vram.get("recommended"))
    if minimum is None and recommended is None:
        return None
    device = _largest_device(devices)
    if device is None:
        return None
    total, free = device
    hardware = guidance.get("hardware") or {}
    notes = str(hardware.get("notes") or "").strip()
    source = str(hardware.get("source") or "")

    def _verdict(kind: str, required: float, advice: str) -> dict[str, Any]:
        return {
            "verdict": kind,
            "vram_total_gb": total,
            "required_gb": required,
            "advice": f"{advice} {notes}".strip(),
            **({"source": source} if source else {}),
        }

    floor = minimum if minimum is not None else recommended
    if floor is None:  # unreachable - one of the two is set - but not asserted
        return None
    if total + _VRAM_SLACK_GB < floor:
        return _verdict(
            "insufficient",
            floor,
            f"{total}GB of VRAM is below the {floor}GB this family needs - expect "
            "heavy offloading to system RAM, or an out-of-memory failure.",
        )
    # Enough installed, but something else is holding it. Actionable right now,
    # so it wins over the headroom note below.
    if free is not None and free + _VRAM_SLACK_GB < floor:
        return _verdict(
            "tight",
            floor,
            f"only {free}GB of the card's {total}GB is free - free the cached model "
            "first with manage_queue(action='free', unload_models=True).",
        )
    if recommended is not None and total + _VRAM_SLACK_GB < recommended:
        return _verdict(
            "tight",
            recommended,
            f"{total}GB runs this family but is under the {recommended}GB recommended - "
            "expect offloading, and prefer the quantized weights.",
        )
    return None



def family_detector(learned_dir: Path | str | None = None) -> Callable[[str, str], str | None]:
    """A (widget name, model filename) -> family function for many files: reads the index once."""
    index = _detect_index(learned_dir)
    return lambda widget, filename: _detect_over_refs([(widget, filename, "primary")], index)[0]


def detect_family_from_filename(
    filename: str, learned_dir: Path | str | None = None
) -> tuple[str | None, str | None]:
    """(family, matched_pattern) for a bare model filename, using the same
    pattern index and specificity tie-break as graph detection."""
    family, pattern, _ = _detect_over_refs(
        [("unet_name", filename, "primary")], _detect_index(learned_dir)
    )
    return family, pattern
