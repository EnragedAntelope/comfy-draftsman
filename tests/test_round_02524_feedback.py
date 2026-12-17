"""0.25.24: nudge lands every moved node clear of the others (dense graphs ran out
of passes and left moved nodes overlapping), and sweeps name samplers that call
the model more than once per step."""

from __future__ import annotations

import random

from comfy_draftsman import server
from comfy_draftsman.graph.layout import nudge_overlaps, visible_box
from comfy_draftsman.graph.model import Workflow


def _overlapping(wf: Workflow) -> list[tuple[int, int]]:
    boxes = [(n.id, visible_box(n)) for n in wf.nodes.values()]
    return [
        (ia, ib)
        for i, (ia, a) in enumerate(boxes)
        for ib, b in boxes[i + 1:]
        if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    ]


def test_nudge_clears_dense_stacks_in_one_call():
    # seeds 2, 20, 84, 106 and 125 left 1-6 pairs overlapping before the fix
    for seed in range(130):
        rnd = random.Random(seed)
        wf = Workflow.new()
        for _ in range(rnd.randint(3, 60)):
            n = wf.add_node("Note", raw_widgets=["x"])
            n.pos = [rnd.choice([rnd.uniform(0, 600), 100.0]), rnd.choice([rnd.uniform(0, 400), 100.0])]
            n.size = [rnd.uniform(100, 500), rnd.uniform(60, 400)]
            if rnd.random() < 0.1:
                n.flags["collapsed"] = True
        before = {n.id: list(n.pos) for n in wf.nodes.values()}
        moved = nudge_overlaps(wf)
        assert not _overlapping(wf), seed
        assert min(before) not in moved  # the oldest node never makes way
        assert nudge_overlaps(wf) == []


def test_multi_pass_samplers_are_named_only_when_they_ran():
    api = {
        "1": {"class_type": "KSampler", "inputs": {"sampler_name": "seeds_2"}},
        "2": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "3": {"class_type": "FaceDetailer", "inputs": {"sampler_name": "dpmpp_sde"}},
        "4": {"class_type": "KSampler", "inputs": {"sampler_name": ["9", 0]}},  # linked
    }
    assert server._multi_pass_samplers(api, {"1", "2", "4"}) == {"seeds_2": 2}
    assert server._multi_pass_samplers(api, {"1", "3"}) == {"seeds_2": 2, "dpmpp_sde": 2}
    assert server._multi_pass_samplers(api, {"2"}) == {}
