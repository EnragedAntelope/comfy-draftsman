"""Layered auto-layout (Sugiyama-style) for workflow graphs.

Columns = longest-path rank from source nodes, so data always flows left to
right. Within a column, nodes are ordered by the barycenter of their upstream
neighbors to keep wires short and reduce crossings. Sizes are estimated from
slot and widget counts so text-heavy nodes get room to breathe.

Note/MarkdownNote nodes are not positioned here - the annotator places them
relative to the groups it creates.
"""

from __future__ import annotations

import itertools
import re
from typing import Any

from . import widgets as w
from .model import REROUTE_TYPE, VIRTUAL_TYPES, Node, Workflow

X_GUTTER = 90.0
Y_GAP = 40.0
HEADER_H = 30.0
SLOT_H = 21.0
WIDGET_H = 24.0
MIN_H = 60.0
DEFAULT_W = 250.0
TEXT_W = 400.0
NOTE_TYPES = {"Note", "MarkdownNote"}
# Dynamic nodes (text concatenators, switches...) declare dozens of optional
# widgets in their schema but render only the handful in use; counting them
# all would estimate meter-tall nodes and blow up group bounds.
MAX_WIDGET_ROWS = 16
# Wrap a stage band's node columns once they exceed this height, so a stage
# with many parallel nodes stays roughly rectangular instead of one very tall
# column next to a short pipeline row (= a group full of empty space).
WRAP_TARGET_H = 900.0
BAND_WRAP_W = 900.0  # a stage's columns wrap into rows past this width

# Nodes that render nearly empty when drafted but grow content after the
# first run (image thumbnails, generated text) - reserve room up front so the
# populated node doesn't cover its neighbors.
PREVIEW_RESERVE_H = 320.0  # image thumbnail on PreviewImage/SaveImage/...
PREVIEW_MIN_W = 340.0
TEXT_PREVIEW_RESERVE_H = 150.0  # generated text on Show Text-style nodes
_TEXT_DISPLAY_RE = re.compile(
    r"show.?text|display.?text|show.?anything|preview.?any", re.IGNORECASE
)

# widget names whose nodes want extra width for editing comfort
_TEXTY_WIDGETS = {"text", "prompt", "wildcard_text", "populated_text", "string"}


def is_text_display(class_type: str) -> bool:
    """Show Text-style display nodes (populated with generated text at run time)."""
    return _TEXT_DISPLAY_RE.search(class_type) is not None


# Widgets a pack's JS adds or sizes itself, invisible in the schema: the node's
# computeSize() height, measured in the editor 2026-12-14.
_JS_MIN_H = {
    "TriggerWord Toggle (LoraManager)": 284.0,
    "Lora Loader (LoraManager)": 366.0,
    "Lora Stacker (LoraManager)": 346.0,
    "Lora Randomizer (LoraManager)": 690.0,
    "Lora Pool (LoraManager)": 558.0,
}


def min_height(node: Node, object_info: dict[str, Any]) -> float:
    """The height the editor grows this node to on load, whatever size was saved
    (LiteGraph computeSize, checked against the live editor: 20px per slot row,
    24 per widget, 58 per multiline text box). 0 when the class is unknown."""
    schema = object_info.get(node.type)
    if schema is None or node.type in VIRTUAL_TYPES:
        return 0.0
    sockets = {s.name for s in node.inputs}
    try:
        slots = w.widget_slot_names(node.type, object_info, node.widgets_values, sockets)
        specs = w.widget_specs(node.type, object_info, node.widgets_values, sockets)
    except ValueError:
        slots, specs = [], {}
    if isinstance(node.widgets_values, list):
        slots = slots[: len(node.widgets_values)]  # dynamic nodes draw only the widgets in use
    if w.is_custom_node(node.type, object_info):
        slots = slots[:MAX_WIDGET_ROWS]  # a pack with dozens of widgets usually hides most in its JS

    def multiline(name: str) -> bool:
        spec = specs.get(name)
        return (isinstance(spec, list | tuple) and len(spec) > 1 and isinstance(spec[1], dict)
                and bool(spec[1].get("multiline")))

    rows = sum(1 for s in node.inputs if not s.widget_name)
    # a growing socket list always draws one free slot past the wired ones
    rows += sum(1 for _, spec in w._iter_schema_inputs(schema) if w.autogrow_template(spec) is not None)
    height = 10.0 + 20.0 * max(rows, len(node.outputs)) + sum(58.0 if multiline(s) else 24.0 for s in slots)
    return max(height, _JS_MIN_H.get(node.type, 0.0))


def title_width(node: Node, object_info: dict[str, Any], per_char: float = 7.0) -> float:
    """The width the editor grows this node to on load so its title fits (48px
    plus the text, 7px a character on average, measured in the live editor). 0 for a
    Reroute (no title bar) and for classes only a pack's JS knows, which draw
    themselves (an rgthree Label's title is its text)."""
    schema = object_info.get(node.type)
    if node.type == REROUTE_TYPE or (schema is None and node.type not in VIRTUAL_TYPES):
        return 0.0
    title = node.title or (schema or {}).get("display_name") or ""
    return 48.0 + per_char * len(title) if title else 0.0


def fit_size(node: Node, object_info: dict[str, Any]) -> list[float]:
    """The estimate as a MINIMUM, like the frontend's computeSize: a size the
    editor saved (a pack's tall JS widget, a node the user enlarged) is real,
    and shrinking it to the estimate makes the next node in the column overlap."""
    est = estimate_size(node.type, object_info, _node_widget_count(node))
    est = (max(est[0], title_width(node, object_info)), max(est[1], min_height(node, object_info)))
    stored = node.size if isinstance(node.size, list | tuple) and len(node.size) >= 2 else []
    return [
        max(float(e), float(stored[i]) if i < len(stored) and isinstance(stored[i], int | float) else 0.0)
        for i, e in enumerate(est[:2])
    ]


def estimate_size(
    class_type: str, object_info: dict[str, Any], widget_count: int | None = None
) -> tuple[float, float]:
    """Estimated (width, height). widget_count is the node's actual serialized
    widgets_values length when known - dynamic nodes declare dozens of optional
    widgets in their schema but render only the ones in use."""
    schema = object_info.get(class_type)
    if schema is None:
        return (DEFAULT_W, 120.0)
    try:
        slots = w.widget_slot_names(class_type, object_info)
    except ValueError:
        slots = []
    inputs = schema.get("input", {})
    connection_count = sum(
        0 if w.is_widget_input(spec) else 1
        for section in ("required", "optional")
        for spec in inputs.get(section, {}).values()
    )
    output_count = len(schema.get("output") or [])
    texty = any(s in _TEXTY_WIDGETS for s in slots)
    width = TEXT_W if texty else DEFAULT_W
    if widget_count is not None:
        rows = min(widget_count, len(slots))
    else:
        rows = min(len(slots), MAX_WIDGET_ROWS)
    height = (
        HEADER_H
        + max(connection_count, output_count) * SLOT_H
        + rows * WIDGET_H
        + (90.0 if texty else 10.0)  # multiline text area
    )
    takes_image = any(
        isinstance(spec, list | tuple) and spec and str(spec[0]).upper() == "IMAGE"
        for section in ("required", "optional")
        for spec in inputs.get(section, {}).values()
    )
    if schema.get("output_node") and takes_image:
        width = max(width, PREVIEW_MIN_W)
        height += PREVIEW_RESERVE_H
    elif is_text_display(class_type):
        width = max(width, TEXT_W)
        height += TEXT_PREVIEW_RESERVE_H
    return (width, max(height, MIN_H))


def _node_widget_count(node: Any) -> int | None:
    return len(node.widgets_values) if isinstance(node.widgets_values, list) else None


def _ranks(wf: Workflow) -> dict[int, int]:
    """Longest-path rank per linked node; unlinked non-note nodes go to rank 0.

    Kahn's algorithm, with one guard for cycles: image workflows are acyclic, but
    a feedback edge from an unusual custom node would otherwise leave every node
    in the cycle stuck at rank 0 (piled at the far-left edge, overlapping). When
    the frontier empties with nodes still unprocessed, the most-resolved leftover
    (fewest remaining in-edges, then lowest id) is released to break the cycle and
    ranking continues. An acyclic graph never hits that path, so its ranks - and
    thus its layout - are byte-for-byte unchanged.
    """
    downstream: dict[int, list[int]] = {}
    indegree: dict[int, int] = {}
    linked: set[int] = set()
    for link in wf.links.values():
        if link.origin_id not in wf.nodes or link.target_id not in wf.nodes:
            continue
        downstream.setdefault(link.origin_id, []).append(link.target_id)
        indegree[link.target_id] = indegree.get(link.target_id, 0) + 1
        linked.update((link.origin_id, link.target_id))
    rank = {nid: 0 for nid in linked}
    remaining_in = dict(indegree)
    frontier = [nid for nid in sorted(linked) if indegree.get(nid, 0) == 0]
    processed: set[int] = set()
    while len(processed) < len(linked):
        while frontier:
            nid = frontier.pop(0)
            if nid in processed:
                continue
            processed.add(nid)
            for child in downstream.get(nid, []):
                rank[child] = max(rank[child], rank[nid] + 1)
                remaining_in[child] -= 1
                if remaining_in[child] <= 0 and child not in processed:
                    frontier.append(child)
        if len(processed) < len(linked):
            # cycle: no zero-indegree node remains. Release the most-resolved
            # leftover so the loop makes progress (terminates: one new node each pass).
            victim = min(
                (nid for nid in sorted(linked) if nid not in processed),
                key=lambda n: (remaining_in.get(n, 0), n),
            )
            remaining_in[victim] = 0
            frontier.append(victim)
    for node in wf.nodes.values():
        if node.id not in rank and node.type not in NOTE_TYPES:
            rank[node.id] = 0
    return rank


def apply_layout(
    wf: Workflow, object_info: dict[str, Any], origin: tuple[float, float] = (0.0, 0.0)
) -> None:
    rank = _ranks(wf)
    if not rank:
        return
    for nid in rank:
        node = wf.nodes[nid]
        if node.type not in VIRTUAL_TYPES:
            node.size = fit_size(node, object_info)

    columns: dict[int, list[int]] = {}
    for nid, r in rank.items():
        columns.setdefault(r, []).append(nid)

    upstream: dict[int, list[int]] = {}
    for link in wf.links.values():
        upstream.setdefault(link.target_id, []).append(link.origin_id)

    # order each column by barycenter of upstream y-order (two sweeps)
    y_order: dict[int, float] = {}
    for r in sorted(columns):
        col = columns[r]
        col.sort(key=lambda nid: (y_order.get(nid, 0.0), nid))
        if r > 0:
            def bary(nid: int) -> tuple[float, int]:
                ups = [y_order[u] for u in upstream.get(nid, []) if u in y_order]
                return (sum(ups) / len(ups) if ups else 1e9, nid)

            col.sort(key=bary)
        for i, nid in enumerate(col):
            y_order[nid] = float(i)

    # x per column from max width of previous columns
    x_cursor = origin[0]
    col_x: dict[int, float] = {}
    for r in sorted(columns):
        col_x[r] = x_cursor
        widest = max(wf.nodes[nid].size[0] for nid in columns[r])
        x_cursor += widest + X_GUTTER

    # stack nodes in each column, vertically centered around the tallest column
    col_heights = {
        r: sum(wf.nodes[nid].size[1] for nid in col) + Y_GAP * (len(col) - 1)
        for r, col in columns.items()
    }
    max_height = max(col_heights.values())
    for r, col in columns.items():
        y_cursor = origin[1] + (max_height - col_heights[r]) / 2.0
        for nid in col:
            node = wf.nodes[nid]
            node.pos = [col_x[r], y_cursor]
            y_cursor += node.size[1] + Y_GAP

    # execution order metadata roughly matches visual order
    for i, nid in enumerate(sorted(rank, key=lambda n: (rank[n], y_order.get(n, 0)))):
        wf.nodes[nid].order = i

    # park note nodes in their own column left of the graph; the annotator
    # will reposition the ones it adopts next to their groups
    notes = sorted(
        (n for n in wf.nodes.values() if n.type in NOTE_TYPES), key=lambda n: n.id
    )
    if notes:
        note_x = origin[0] - max(n.size[0] for n in notes) - X_GUTTER
        y_cursor = origin[1]
        for note in notes:
            note.pos = [note_x, y_cursor]
            y_cursor += note.size[1] + Y_GAP


def visible_box(n: Node, object_info: dict[str, Any] | None = None) -> tuple[float, float, float, float]:
    """What the canvas draws: a collapsed node keeps its expanded ``size`` but
    shows only its title pill, which sits ABOVE ``pos`` (LiteGraph draws the
    title bar at pos.y - 30) and is about as wide as its title text. With
    ``object_info``, a node saved smaller than the editor draws it counts at its
    drawn size."""
    x, y = n.pos[0], n.pos[1]
    if n.flags.get("collapsed"):
        # ponytail: ~8px per title character, not a font measurement
        width = min(n.size[0], 8.0 * len(n.title or n.type) + 40.0)
        return (x, y - 30.0, x + width, y)
    if not object_info:
        return (x, y, x + n.size[0], y + n.size[1])
    # narrow estimate: a saved node often already fits its title exactly, and the
    # average would call it too wide and report an overlap that isn't there
    width = max(n.size[0], title_width(n, object_info, per_char=6.5))
    return (x, y, x + width, y + max(n.size[1], min_height(n, object_info)))


def nudge_overlaps(
    wf: Workflow, gap: float = 20.0, max_passes: int = 12, object_info: dict[str, Any] | None = None
) -> list[int]:
    """Smallest fix for a hand-made layout: of each overlapping pair, move the
    newer (higher id) node right or down - whichever is the shorter move to a
    spot clear of every other node, nodes moved earlier included. Nodes just
    added make way for the user's placed ones, so one new node can't push a
    whole hand-arranged column along. Returns the moved ids."""
    moved: set[int] = set()
    boxes = {n.id: visible_box(n, object_info) for n in wf.nodes.values()}  # refreshed on each move

    def hits(box: tuple[float, float, float, float], skip: int) -> list[tuple[int, tuple[float, float, float, float]]]:
        return [(nid, b) for nid, b in boxes.items()
                if nid != skip and box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]]

    def slide(box: tuple[float, float, float, float], skip: int, axis: int) -> float:
        """Distance along ``axis`` (0 right, 1 down) to the first clear spot: each
        step passes every box it hits, so it ends within one step per node."""
        shift = 0.0
        for _ in range(len(wf.nodes) + 1):
            d = (shift, 0.0) if axis == 0 else (0.0, shift)
            blocking = hits((box[0] + d[0], box[1] + d[1], box[2] + d[0], box[3] + d[1]), skip)
            if not blocking:
                break
            shift = max(b[2 + axis] for _, b in blocking) + gap - box[axis]
        return shift

    for _ in range(max_passes):
        changed = False
        for node in sorted(wf.nodes.values(), key=lambda n: n.id):
            box = boxes[node.id]
            # only older nodes push this one (an older node never moves for a newer one)
            if not any(nid < node.id for nid, _ in hits(box, node.id)):
                continue
            # a one-step move could land on a third node and need another pass;
            # dense graphs ran out of passes and left moved nodes overlapping
            dx, dy = slide(box, node.id, 0), slide(box, node.id, 1)
            mx, my = (dx, 0.0) if dx <= dy else (0.0, dy)
            node.pos[0] += mx
            node.pos[1] += my
            boxes[node.id] = (box[0] + mx, box[1] + my, box[2] + mx, box[3] + my)
            moved.add(node.id)
            changed = True
        if not changed:
            break
    return sorted(moved)


def resolve_overlaps(wf: Workflow, gap: float = Y_GAP, max_passes: int = 12) -> int:
    """Deterministic overlap-resolution sweep: nodes only ever move DOWN, never
    sideways, so it terminates and never undoes apply_staged_layout's column
    x-positions. Returns the count of (node, overlap-that-caused-a-move) pairs
    resolved, so a caller can tell a clean layout (0) from one it had to fix.

    A staged layout only ever overlaps because of nodes it doesn't position
    itself - most commonly a human-authored Note/MarkdownNote left at its old
    position after everything around it moved. Sorting by (x, y, id) and
    sweeping once per pass, pushing each intersecting box below the tallest
    box it collides with, converges because every move strictly increases that
    node's y while every other node's position is a fixed point once visited
    in a pass with no new collisions.
    """
    moved_total = 0
    for _ in range(max_passes):
        boxes = sorted(
            wf.nodes.values(), key=lambda n: (n.pos[0], n.pos[1], n.id)
        )
        moved_this_pass = 0
        placed: list[tuple[int, float, float, float, float]] = []
        for node in boxes:
            x0, y0, x1, y1 = visible_box(node)
            collisions = [
                box for box in placed
                if x0 < box[3] and box[1] < x1 and y0 < box[4] and box[2] < y1
            ]
            if collisions:
                shift = max(box[4] for box in collisions) + gap - y0
                node.pos[1] += shift
                y0, y1 = y0 + shift, y1 + shift
                moved_this_pass += 1
                moved_total += 1
            placed.append((node.id, x0, y0, x1, y1))
        if moved_this_pass == 0:
            break
    return moved_total


def _flow_rows(
    widths: list[float], heights: list[float], gap: float, wrap_w: float
) -> tuple[list[list[int]], float, float]:
    """Columns flowed into rows no wider than wrap_w: (rows, width, height)."""
    rows: list[list[int]] = [[]]
    row_w = 0.0
    for i, width in enumerate(widths):
        if rows[-1] and row_w + gap + width > wrap_w:
            rows.append([])
            row_w = 0.0
        row_w += width + (gap if rows[-1] else 0.0)
        rows[-1].append(i)
    total_w = max(sum(widths[i] + gap for i in r) for r in rows)
    return rows, total_w, sum(max(heights[i] for i in r) + Y_GAP for r in rows)


def apply_staged_layout(
    wf: Workflow,
    object_info: dict[str, Any],
    stage_of: dict[int, int],
    origin: tuple[float, float] = (0.0, 0.0),
    companion_of: dict[int, int] | None = None,
) -> dict[int, tuple[float, float, float, float]]:
    """Lay nodes out in left-to-right stage bands (models | prompts | sampling | ...).

    Within a band, nodes form sub-columns by their global dataflow rank, so
    chains like checkpoint -> lora -> lora stay ordered. Bands are top-aligned,
    which leaves the space above every band free for the annotator's notes.

    companion_of maps display nodes (Show Text, PreviewImage...) to the node
    they visualize; a companion is glued directly beneath its source so the
    reader never hunts for which sampler/wildcard produced which output.

    Returns {stage_index: (x, y, width, height)} bounding box per band.
    """
    companion_of = {
        nid: src
        for nid, src in (companion_of or {}).items()
        if nid in stage_of and src in stage_of and nid != src
    }
    companions: dict[int, list[int]] = {}
    for nid, src in sorted(companion_of.items()):
        companions.setdefault(src, []).append(nid)

    rank = _ranks(wf)
    for nid in stage_of:
        node = wf.nodes[nid]
        # virtual nodes are already correctly sized by construction/import and are
        # absent from object_info, so estimate_size would flatten a 75x26 Reroute
        # and a multiline primitive alike into the generic unknown-class box
        if node.type not in VIRTUAL_TYPES:
            node.size = fit_size(node, object_info)

    # bands hold cluster heads only; companions ride along with their source
    bands: dict[int, list[int]] = {}
    for nid, stage in sorted(stage_of.items()):
        if wf.nodes[nid].type not in NOTE_TYPES and nid not in companion_of:
            bands.setdefault(stage, []).append(nid)

    def cluster(head: int) -> list[int]:
        return [head, *companions.get(head, [])]

    def cluster_h(head: int) -> float:
        return sum(wf.nodes[nid].size[1] + Y_GAP for nid in cluster(head))

    boxes: dict[int, tuple[float, float, float, float]] = {}
    x_cursor = origin[0]
    for stage in sorted(bands):
        heads = bands[stage]
        # sub-columns by global rank (of the cluster head)
        sub_ranks = sorted({rank.get(nid, 0) for nid in heads})
        sub_index = {r: i for i, r in enumerate(sub_ranks)}
        sub_cols: dict[int, list[int]] = {}
        for nid in heads:
            sub_cols.setdefault(sub_index[rank.get(nid, 0)], []).append(nid)
        # wrap each rank-column into height-limited visual columns: a stage
        # with many parallel same-rank nodes should grow sideways, not into
        # one tall column beside a short pipeline row
        target_h = max(
            WRAP_TARGET_H, max(cluster_h(head) for head in heads)
        )
        columns: list[list[int]] = []
        for i in sorted(sub_cols):
            col = sorted(sub_cols[i], key=lambda nid: (rank.get(nid, 0), nid))
            chunk: list[int] = []
            chunk_h = 0.0
            for head in col:
                unit_h = cluster_h(head)
                if chunk and chunk_h + unit_h > target_h:
                    columns.append(chunk)
                    chunk, chunk_h = [], 0.0
                chunk.extend(cluster(head))
                chunk_h += unit_h
            if chunk:
                columns.append(chunk)
        col_widths = [
            max(wf.nodes[nid].size[0] for nid in col) for col in columns
        ]
        band_x = x_cursor
        # flow columns into rows no wider than BAND_WRAP_W: a 20-node stage is
        # one screenful, not a 7,000px strip
        col_gap = X_GUTTER / 2
        col_heights = [sum(wf.nodes[nid].size[1] + Y_GAP for nid in col) for col in columns]
        rows, flow_w, flow_h = _flow_rows(col_widths, col_heights, col_gap, BAND_WRAP_W)
        if flow_h > 2 * flow_w:
            # a big stage would stack 900px rows into one 10,000px-tall strip:
            # take the wrap width that makes it closest to square instead
            wraps = itertools.accumulate(w + col_gap for w in col_widths)
            flows = (_flow_rows(col_widths, col_heights, col_gap, wrap) for wrap in wraps)
            rows = min(flows, key=lambda f: max(f[1], f[2]))[0]
        row_y = origin[1]
        band_w = 0.0
        band_bottom = row_y
        for row in rows:
            col_x = band_x
            row_bottom = row_y
            for i in row:
                y_cursor = row_y
                for nid in columns[i]:
                    node = wf.nodes[nid]
                    node.pos = [col_x, y_cursor]
                    y_cursor += node.size[1] + Y_GAP
                row_bottom = max(row_bottom, y_cursor - Y_GAP)
                col_x += col_widths[i] + col_gap
            band_w = max(band_w, col_x - col_gap - band_x)
            band_bottom = row_bottom
            row_y = row_bottom + Y_GAP * 2
        band_h = band_bottom - origin[1]
        boxes[stage] = (band_x, origin[1], band_w, band_h)
        x_cursor = band_x + band_w + X_GUTTER
    # execution order roughly left-to-right, top-to-bottom
    ordered = sorted(
        (nid for nid in stage_of if wf.nodes[nid].type not in NOTE_TYPES),
        key=lambda nid: (rank.get(nid, 0), wf.nodes[nid].pos[0], wf.nodes[nid].pos[1]),
    )
    for i, nid in enumerate(ordered):
        wf.nodes[nid].order = i
    return boxes
