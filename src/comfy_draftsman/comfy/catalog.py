"""Compact search and summaries over ComfyUI's object_info document.

object_info is multi-megabyte (combo inputs embed every model filename on the
instance), so agents must never receive it raw. Search returns lightweight
descriptors; node_summary returns one node's schema with giant combo lists
truncated.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..graph import widgets as w

MAX_COMBO_CHOICES = 24
MAX_TOOLTIP_CHARS = 600  # long enough for a tooltip that explains each combo option
MAX_TRIGGER_TAGS = 15
_MAX_CHOICE_HITS = 5

# An autogrow container can declare up to 50 synthesized slot names. The names
# are a visible arithmetic pattern ("image0".."image49"), so a few plus the
# count and the last name convey it - listing all 50 is pure repetition.
_AUTOGROW_NAMES_SHOWN = 6


def metadata_digest(meta: dict[str, Any], max_tags: int = MAX_TRIGGER_TAGS) -> dict[str, Any]:
    """Trim a safetensors __metadata__ dict to what matters for USING the model:
    base-model/architecture keys and the top training tags by frequency (a
    LoRA's trigger words live in ss_tag_frequency). Raw headers can be tens of
    KB of per-image tag counts - never return them whole."""
    out: dict[str, Any] = {}
    for key in (
        "ss_base_model_version",
        "ss_sd_model_name",
        "modelspec.architecture",
        "modelspec.title",
        "ss_network_module",
        "ss_network_dim",
        "ss_network_alpha",
        "ss_output_name",
        "ss_resolution",
    ):
        if meta.get(key):
            out[key] = meta[key]
    freq_raw = meta.get("ss_tag_frequency")
    if freq_raw:
        try:
            data = json.loads(freq_raw) if isinstance(freq_raw, str) else freq_raw
            counts: dict[str, int] = {}
            for tags in data.values():  # {dataset_name: {tag: count}}
                if isinstance(tags, dict):
                    for tag, n in tags.items():
                        counts[tag.strip()] = counts.get(tag.strip(), 0) + int(n)
            top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_tags]
            out["top_training_tags"] = [f"{tag} ({n})" for tag, n in top]
        except (ValueError, TypeError, AttributeError):
            pass
    if not out:
        out["note"] = (
            "no recognizable training metadata; raw keys: "
            + ", ".join(sorted(meta)[:20])
        )
    return out


def _aliases(schema: dict[str, Any]) -> list[str]:
    return [a for a in schema.get("search_aliases") or [] if isinstance(a, str)]


def search_nodes(
    object_info: dict[str, Any],
    query: str,
    category: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Case-insensitive substring search over class name, display name, the node's own
    search aliases ("ckpt" -> CheckpointLoaderSimple, marked ``matched_alias``),
    description, then a few nodes that offer the query as a word in a dropdown value
    ("rtx" -> ImageResizeKJv2's nvidia_rtx_vsr), marked ``matched_choice``."""
    q = query.lower().strip()
    hits: list[tuple[int, dict[str, Any]]] = []
    for class_type, schema in object_info.items():
        cat = schema.get("category", "") or ""
        if category and category.lower() not in cat.lower():
            continue
        display = schema.get("display_name", "") or ""
        description = schema.get("description", "") or ""
        haystacks = (class_type.lower(), display.lower(), description.lower())
        alias = None
        if q:
            if q in haystacks[0]:
                rank = 0
            elif q in haystacks[1]:
                rank = 1
            elif (alias := next((a for a in _aliases(schema) if q in a.lower()), None)) is not None:
                rank = 2
            elif q in haystacks[2]:
                rank = 3
            else:
                continue
        else:
            rank = 4
        if schema.get("deprecated") and q != haystacks[0]:
            rank = max(rank, 3)  # the editor's own search hides these
        hits.append(
            (
                rank,
                {
                    "class_type": class_type,
                    "display_name": display,
                    "description": description[:120],
                    "category": cat,
                    "output_node": bool(schema.get("output_node")),
                    **({"matched_alias": alias} if alias else {}),
                    **({"deprecated": True} if schema.get("deprecated") else {}),
                },
            )
        )
    words = q.split()
    if len(words) > 1:
        # after the exact phrase, nodes matching some of the words: "face crop" must
        # still reach MediaPipeFaceLandmarker and CropByBBoxes, which name one word each
        seen = {h["class_type"] for _, h in hits}
        for hit in search_nodes(object_info, "", category, limit=len(object_info)):
            schema = object_info[hit["class_type"]]
            text = " ".join(
                (hit["class_type"], hit["display_name"], schema.get("description") or "", *_aliases(schema))
            ).lower()
            if hit["class_type"] not in seen and (matched := sum(word in text for word in words)):
                hits.append((10 - matched, hit))
    if q:
        hits += _choice_hits(object_info, q, category, {h["class_type"] for _, h in hits})
    # at equal rank: current nodes ahead of deprecated ones, core ahead of packs
    hits.sort(key=lambda pair: (
        pair[0], "deprecated" in pair[1], w.is_custom_node(pair[1]["class_type"], object_info), pair[1]["class_type"],
    ))
    return [h for _, h in hits[:limit]]


def _choice_hits(
    object_info: dict[str, Any], q: str, category: str | None, seen: set[str]
) -> list[tuple[int, dict[str, Any]]]:
    word = re.compile(rf"(?<![a-z0-9]){re.escape(q)}(?![a-z0-9])")
    found: list[tuple[int, dict[str, Any]]] = []
    for hit in search_nodes(object_info, "", category, limit=len(object_info)):
        if len(found) == _MAX_CHOICE_HITS:
            break
        if hit["class_type"] in seen:
            continue
        for name, spec in w._iter_schema_inputs(object_info[hit["class_type"]]):
            choice = next(
                (c for c in w.combo_choices(spec) or [] if isinstance(c, str)
                 # file names are list_models' job: a model name would match every loader
                 and not re.search(r"[\\/]|\.[a-z0-9]{2,11}$", c.lower()) and word.search(c.lower())),
                None,
            )
            if choice is not None:
                found.append((20, {**hit, "matched_choice": f"{name}={choice[:60]}"}))
                break
    return found


def _sub_widget_descriptors(parent: str, option: dict[str, Any]) -> list[dict[str, Any]]:
    """Describe the conditional sub-widgets a dynamic-combo option reveals, with
    their dotted set_widget names (e.g. 'output.normalization')."""
    descriptors: list[dict[str, Any]] = []
    inputs = (option or {}).get("inputs", {}) or {}
    for section in ("required", "optional"):
        for name, spec in (inputs.get(section) or {}).items():
            if not w.is_widget_input(spec):
                continue
            opts = spec[1] if isinstance(spec, list | tuple) and len(spec) > 1 and isinstance(spec[1], dict) else {}
            kind = spec[0]
            desc: dict[str, Any] = {"name": f"{parent}.{name}"}
            if w.is_dynamic_combo(spec):
                desc["type"] = "COMBO"
                desc["dynamic_combo"] = True
                desc["choices"] = [o.get("key") for o in w.dynamic_options(spec)]
                desc["default"] = w.dynamic_default_key(spec)
            elif isinstance(kind, list):
                desc["type"] = "COMBO"
                desc["choices"] = kind[:MAX_COMBO_CHOICES]
            elif kind == "COMBO":
                desc["type"] = "COMBO"
                desc["choices"] = opts.get("options", [])[:MAX_COMBO_CHOICES]
            else:
                desc["type"] = str(kind)
            if "default" in opts:
                desc["default"] = opts["default"]
            descriptors.append(desc)
    return descriptors


def _apply_choices(
    entry: dict[str, Any],
    options: list[Any],
    choices_filter: str,
    max_choices: int,
) -> None:
    """Attach a combo's choices to an input entry, filtered and capped. When the
    list is cut, say how to see the rest (agents can't guess hidden entries)."""
    total = len(options)
    if choices_filter:
        needle = choices_filter.lower()
        options = [o for o in options if needle in str(o).lower()]
    cap = max_choices if max_choices > 0 else MAX_COMBO_CHOICES
    entry["choices"] = options[:cap]
    if choices_filter:
        entry["choices_matched"] = len(options)
        entry["choices_total"] = total
    if len(options) > cap:
        entry["choices_truncated"] = len(options)
        entry["choices_hint"] = (
            f"showing {cap} of {len(options)}; re-call get_node_info with "
            "choices_filter='substring' or a larger max_choices"
        )


def node_summary(
    object_info: dict[str, Any],
    class_type: str,
    choices_filter: str = "",
    max_choices: int = 0,
) -> dict[str, Any]:
    """One node's full slot schema, sized for an agent to wire it correctly.

    choices_filter / max_choices control combo-choice listing: filter is a
    case-insensitive substring over every combo input's choices, or "input:substr"
    for just that combo; max_choices raises the per-combo cap (default
    MAX_COMBO_CHOICES)."""
    schema = object_info[class_type]
    inputs = []
    # "input:substr" scopes the filter to that one combo; without a prefix that
    # names an input on this node it applies to every combo, as before
    only_input = None
    known = {
        n for sec in ("required", "optional") for n in (schema.get("input", {}).get(sec) or {})
    }
    if ":" in choices_filter and choices_filter.split(":", 1)[0] in known:
        only_input, choices_filter = choices_filter.split(":", 1)
    full_filter = choices_filter
    for section in ("required", "optional"):
        for name, spec in schema.get("input", {}).get(section, {}).items():
            choices_filter = full_filter if only_input in (None, name) else ""
            entry: dict[str, Any] = {
                "name": name,
                "required": section == "required",
                "widget": w.is_widget_input(spec),
            }
            kind = spec[0] if isinstance(spec, list | tuple) and spec else "*"
            opts = spec[1] if isinstance(spec, list | tuple) and len(spec) > 1 and isinstance(spec[1], dict) else {}
            if isinstance(kind, list):
                entry["type"] = "COMBO"
                _apply_choices(entry, kind, choices_filter, max_choices)
            elif kind == "COMBO":
                entry["type"] = "COMBO"
                _apply_choices(entry, opts.get("options", []), choices_filter, max_choices)
            elif (autogrow := w.autogrow_template(spec)) is not None:
                # A growing socket list, not a socket. `/object_info` names only
                # this container, so without expanding it here the real slot
                # names are undiscoverable and `connect` has nothing to aim at -
                # and the prefix isn't derivable from the marker ("images" ->
                # "image0"). Names are capped like every other list this server
                # returns; `max` is up to 50 and repeating it per node is cost
                # for nothing once the pattern is visible.
                item = autogrow["item_spec"]
                entry["type"] = str(
                    item[0] if isinstance(item, list | tuple) and item else "*"
                )
                names = autogrow["names"]
                entry["autogrow"] = True
                entry["connect_to"] = [
                    f"{name}.{n}" for n in names[:_AUTOGROW_NAMES_SHOWN]
                ]
                entry["slot_count"] = len(names)
                entry["min_connected"] = autogrow["min"]
                entry["hint"] = (
                    f"a growing socket list, not a socket: connect to "
                    f"'{name}.{names[0]}'..'{name}.{names[-1]}' "
                    f"({len(names)} slots, at least {autogrow['min']} required, "
                    "gaps allowed) - never to "
                    f"'{name}' itself"
                )
            elif w.is_dynamic_combo(spec):
                # a V3 dynamic combo: the main value is one of the option keys,
                # and the selected key reveals dotted sub-widgets. Surface both
                # so the agent can set_widget them (main first, then subs).
                entry["type"] = "COMBO"
                entry["dynamic_combo"] = True
                entry["choices"] = [o.get("key") for o in w.dynamic_options(spec)]
                entry["default"] = w.dynamic_default_key(spec)
                entry["options"] = {
                    o.get("key"): _sub_widget_descriptors(name, o)
                    for o in w.dynamic_options(spec)
                }
            else:
                entry["type"] = str(kind)
            for key in ("default", "min", "max", "tooltip", "control_after_generate", "step"):
                if key in opts:
                    entry[key] = opts[key]
            if isinstance(entry.get("tooltip"), str) and len(entry["tooltip"]) > MAX_TOOLTIP_CHARS:
                entry["tooltip"] = entry["tooltip"][:MAX_TOOLTIP_CHARS] + "…"
            if entry["widget"] and w.has_control_slot(name, spec):
                entry["control_slot"] = f"{name}__control_after_generate"
            inputs.append(entry)
    out_names = schema.get("output_name") or []
    outputs = [
        {"name": str(out_names[i]) if i < len(out_names) else str(t), "type": str(t)}
        for i, t in enumerate(schema.get("output") or [])
    ]
    widget_count = sum(1 for e in inputs if e.get("widget"))
    note = {}
    target = next((e for e in inputs if e["name"] == only_input), None)
    if target is not None and "choices" not in target:
        # say so: a silent no-op reads as "the filter matched, the rest is capped"
        note["choices_filter_note"] = (
            f"'{only_input}' is a {target['type']} "
            f"{'widget' if target['widget'] else 'connection'}, not a dropdown, so the "
            f"filter matched nothing; other dropdowns keep the default cap of "
            f"{max_choices if max_choices > 0 else MAX_COMBO_CHOICES} (pass max_choices "
            "or a bare substring filter to see more)"
        )
    return {
        **note,
        "class_type": class_type,
        "display_name": schema.get("display_name", class_type),
        "description": (schema.get("description") or "")[:300],
        "category": schema.get("category", ""),
        "output_node": bool(schema.get("output_node")),
        **({"deprecated": "kept for old workflows; search_nodes lists current nodes first"}
           if schema.get("deprecated") else {}),
        "input_count": len(inputs),
        "widget_count": widget_count,
        "inputs": inputs,
        "outputs": outputs,
    }
