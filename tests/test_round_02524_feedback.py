"""0.25.24: nudge lands every moved node clear of the others (dense graphs ran out
of passes and left moved nodes overlapping), and sweeps name samplers that call
the model more than once per step."""

from __future__ import annotations

import random

from comfy_draftsman import server
from comfy_draftsman.graph.layout import nudge_overlaps, visible_box
from comfy_draftsman.graph.model import Workflow
from test_round27_qwen21 import SweepClient, server_state  # noqa: F401 - fixture

SAMP_OI = {
    "Samp": {
        "input": {"required": {"sampler_name": [["euler", "seeds_2"], {}]}},
        "output": ["IMAGE"], "output_name": ["IMAGE"], "output_node": True,
    }
}


class _TimedClient(SweepClient):
    async def get_object_info(self, refresh=False):
        return SAMP_OI

    async def run_and_wait(self, api, timeout=600.0, extra_data=None, front=False, on_queued=None):
        res = await super().run_and_wait(api, timeout, extra_data, front)
        res.update(sampling_s=10.0, ran_nodes=["1"])
        return res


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


def test_widget_is_an_alias_for_input_on_widget_ops_only():
    for kind in ("set_widget", "replace_in_widget", "set_widget_in_definition"):
        assert server._alias_keys({"op": kind, "widget": "steps"}) == {"op": kind, "input": "steps"}
    # disconnect's input is a socket; and an explicit input wins over the alias
    assert server._alias_keys({"op": "disconnect", "widget": "x"}) == {"op": "disconnect", "widget": "x"}
    op = {"op": "set_widget", "input": "a", "widget": "b"}
    assert server._alias_keys(op) == op


async def test_run_and_sweep_name_a_two_pass_sampler(server_state):  # noqa: F811
    server_state._State.client = _TimedClient()
    try:
        wf = Workflow.new()
        node = wf.add_node("Samp", object_info=SAMP_OI)
        node.widgets_values = ["seeds_2"]
        wf_id = server_state._session().create(wf, title="t")
        body = await server.run_workflow(wf_id, allow_invalid=True, return_preview=False)
        body = body[0] if isinstance(body, list) else body
        assert body["passes_per_step"] == {"seeds_2": 2} and "not slowness" in body["passes_note"]
        sweep = await server.run_workflow(
            wf_id, allow_invalid=True, return_preview=False,
            sweep={"variants": [{"label": label, "ops": [
                {"op": "set_widget", "node_id": node.id, "widget": "sampler_name", "value": value}]}
                for label, value in (("s", "seeds_2"), ("e", "euler"))]},
        )
        sweep = sweep[0] if isinstance(sweep, list) else sweep
        runs = {r["label"]: r for r in sweep["runs"]}
        assert runs["s"]["passes_per_step"] == {"seeds_2": 2} and "passes_per_step" not in runs["e"]
        assert "not slowness" in sweep["timing_note"]
    finally:
        server_state._State.client = None
