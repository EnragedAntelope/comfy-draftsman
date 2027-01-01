"""0.25.28: a subgraph instance's own values are what runs. Files saved by frontend
1.46.3 and later keep each exposed setting on the instance, one value per boundary
input that feeds an inner widget; older files list them in properties.proxyWidgets."""

from __future__ import annotations

import copy
import json

import pytest

from comfy_draftsman import server
from comfy_draftsman.graph.model import Workflow
from comfy_draftsman.graph.subgraph import fill_holes, host_widgets
from comfy_draftsman.graph.validate import validate

OUTER, INNER = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee", "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff"


@pytest.fixture(scope="module")
def oi():
    with open("tests/fixtures/object_info_trimmed.json", encoding="utf-8") as fh:
        return json.load(fh)


def _widget(name, kind, link=None):
    return {"name": name, "type": kind, "widget": {"name": name}, "link": link}


def _link(lid, origin, oslot, target, tslot, kind="INT"):
    return {"id": lid, "origin_id": origin, "origin_slot": oslot, "target_id": target, "target_slot": tslot, "type": kind}


def _definition():
    """seed, steps -> KSampler #3; latent (no widget) sits between them."""
    return {
        "id": OUTER, "name": "Mini",
        "inputs": [
            {"name": "seed", "type": "INT", "linkIds": [31]},
            {"name": "latent", "type": "LATENT", "linkIds": [30]},
            {"name": "steps", "label": "quality", "type": "INT", "linkIds": [32]},
        ],
        "outputs": [{"name": "LATENT", "type": "LATENT", "linkIds": [16]}],
        "nodes": [{
            "id": 3, "type": "KSampler", "widgets_values": [42, "randomize", 20, 8.0, "euler", "normal", 1.0],
            "inputs": [
                {"name": "model", "type": "MODEL", "link": None}, {"name": "positive", "type": "CONDITIONING", "link": None},
                {"name": "negative", "type": "CONDITIONING", "link": None}, {"name": "latent_image", "type": "LATENT", "link": 30},
                _widget("seed", "INT", 31), _widget("steps", "INT", 32),
            ],
            "outputs": [{"name": "LATENT", "type": "LATENT", "links": [16]}],
        }],
        "links": [_link(16, 3, 0, -20, 0, "LATENT"), _link(30, -10, 1, 3, 3, "LATENT"), _link(31, -10, 0, 3, 4), _link(32, -10, 2, 3, 5)],
    }


def _instance(nid=1, values=(777, 9), **extra):
    return {
        "id": nid, "type": OUTER, "pos": [0, 0], "size": [200, 100], "properties": {},
        # the editor omits inputs it did not draw as sockets
        "inputs": [{"name": "latent", "type": "LATENT", "link": None}],
        "outputs": [{"name": "LATENT", "type": "LATENT", "links": []}], "widgets_values": list(values), **extra,
    }


def _wf(*instances, definitions=None, nodes=(), links=()):
    return Workflow.from_ui(copy.deepcopy({
        "nodes": [*(instances or [_instance()]), *nodes], "links": list(links), "version": 0.4,
        "definitions": {"subgraphs": definitions or [_definition()]},
    }))


def _sampler(wf, oi, n=0):
    return [e["inputs"] for e in wf.to_api(oi).values() if e["class_type"] == "KSampler"][n]


def _edit(wf, oi, *ops):
    applied: list[str] = []
    server._apply_ops(wf, list(ops), oi, applied, set())
    return applied


# --- what runs ---------------------------------------------------------------


def test_instance_values_run_not_the_inner_ones(oi):
    ks = _sampler(_wf(), oi)
    assert (ks["seed"], ks["steps"]) == (777, 9)
    assert ks["cfg"] == 8.0  # not exposed: the inner value holds


def test_two_instances_keep_their_own_values(oi):
    wf = _wf(_instance(1, (1, 5)), _instance(2, (2, 6)))
    assert [(k["seed"], k["steps"]) for k in (_sampler(wf, oi, 0), _sampler(wf, oi, 1))] == [(1, 5), (2, 6)]


@pytest.mark.parametrize("values, seed, steps", [((), 42, 20), ((777,), 777, 20), ((None, 9), 42, 9)])
def test_a_missing_or_null_value_falls_back_to_the_inner_one(oi, values, seed, steps):
    ks = _sampler(_wf(_instance(values=values)), oi)
    assert (ks["seed"], ks["steps"]) == (seed, steps)


def test_a_linked_input_beats_the_instance_value(oi):
    source = {"id": 5, "type": "PrimitiveInt", "outputs": [{"name": "INT", "type": "INT", "links": [40]}], "widgets_values": [3, "fixed"]}
    inst = _instance(inputs=[_widget("steps", "INT", 40)])
    schema = {"input": {"required": {"value": ["INT", {}]}}, "input_order": {"required": ["value"]},
              "output": ["INT"], "output_name": ["INT"], "python_module": "comfy_extras.nodes_primitive"}
    ks = _sampler(_wf(inst, nodes=[source], links=[[40, 5, 0, 1, 0, "INT"]]), {**oi, "PrimitiveInt": schema})
    assert ks["steps"] == ["5", 0] and ks["seed"] == 777


def test_one_input_feeding_two_widgets_sets_both(oi):
    sg = _definition()
    second = copy.deepcopy(sg["nodes"][0]) | {"id": 4}
    second["inputs"] = [dict(i, link=33 if i["name"] == "steps" else None) for i in second["inputs"]]
    sg["nodes"].append(second)
    sg["links"].append(_link(33, -10, 2, 4, 5))
    sg["inputs"][2]["linkIds"].append(33)
    wf = _wf(definitions=[sg])
    assert [_sampler(wf, oi, n)["steps"] for n in (0, 1)] == [9, 9]


def test_values_pass_into_a_nested_instance(oi):
    outer = _definition()
    nested = outer | {"id": INNER, "name": "Deep"}
    inner_instance = _instance(7, (1, 2), type=INNER, inputs=[_widget("seed", "INT", 51), _widget("steps", "INT", None)])
    wrap = {
        "id": OUTER, "name": "Wrap", "inputs": [{"name": "noise", "type": "INT", "linkIds": [51]}],
        "outputs": [], "nodes": [inner_instance], "links": [_link(51, -10, 0, 7, 0)],
    }
    wf = _wf(_instance(values=(999,)), definitions=[wrap, nested])
    ks = _sampler(wf, oi)
    assert (ks["seed"], ks["steps"]) == (999, 2)  # from outside; from the nested instance


def test_a_leftover_link_does_not_feed_an_input(oi):
    """image_qwen_Image_2512 as shipped: a step count still linked into the seed slot."""
    sg = _definition()
    sg["nodes"].append({"id": 6, "type": "KSampler", "outputs": [{"name": "LATENT", "type": "LATENT", "links": [15]}],
                        "inputs": [], "widgets_values": [1, "fixed", 4, 1.0, "euler", "simple", 1.0]})
    sg["links"].insert(0, _link(15, 6, 0, 3, 4))  # the seed input itself names link 31
    ks = next(e["inputs"] for e in _wf(definitions=[sg]).to_api(oi).values() if e["inputs"].get("cfg") == 8.0)
    assert ks["seed"] == 777


def test_old_and_new_files_describe_the_same_widgets():
    sg = _definition()
    new = host_widgets(sg, {OUTER: sg})
    old = host_widgets(sg, {OUTER: sg}, {"proxyWidgets": [["3", "seed"], ["3", "steps"], ["99", "gone"]]})
    assert [h.name for h in new] == ["seed", "steps"]
    assert old[:2] == new and old[2] is None  # a removed inner node keeps its position


@pytest.mark.parametrize("proxies, values, seed, steps", [
    ([["-1", "steps"], ["3", "seed"]], [9, 777], 777, 9),  # -1 names the input, not a node
    ([["3", "steps"]], [9], 42, 9),
    ([["99", "gone"], ["-1", "steps"], ["3", "control_after_generate"]], [1, 9, "fixed"], 42, 9),
])
def test_old_files_list_what_each_value_sets(oi, proxies, values, seed, steps):
    ks = _sampler(_wf(_instance(values=values, properties={"proxyWidgets": proxies})), oi)
    assert (ks["seed"], ks["steps"]) == (seed, steps)


def test_an_old_value_reaches_every_widget_its_input_feeds(oi):
    sg = _definition()
    second = copy.deepcopy(sg["nodes"][0]) | {"id": 4}
    second["inputs"] = [dict(i, link=33 if i["name"] == "steps" else None) for i in second["inputs"]]
    sg["nodes"].append(second)
    sg["links"].append(_link(33, -10, 2, 4, 5))
    wf = _wf(_instance(values=(9,), properties={"proxyWidgets": [["3", "steps"]]}), definitions=[sg])
    assert [_sampler(wf, oi, n)["steps"] for n in (0, 1)] == [9, 9]


def test_an_old_value_on_an_inner_primitive_is_used(oi):
    sg = _definition()
    sg["nodes"].append({"id": 8, "type": "PrimitiveNode", "widgets_values": [20, "fixed"], "inputs": [],
                        "outputs": [{"name": "INT", "type": "INT", "links": [34]}]})
    sg["nodes"][0]["inputs"][5]["link"] = 34
    sg["links"] = [ln for ln in sg["links"] if ln["id"] != 32] + [_link(34, 8, 0, 3, 5)]
    wf = _wf(_instance(values=(9,), properties={"proxyWidgets": [["8", "value"]]}), definitions=[sg])
    assert _sampler(wf, oi)["steps"] == 9


def _set_aside(**extra):
    """What the editor leaves on an instance after converting an old file."""
    return {"proxyWidgetErrorQuarantine": [
        {"originalEntry": ["-1", "steps"], "reason": "missingSourceNode", "hostValue": 11, "attemptedAtVersion": 1},
        {"originalEntry": ["3", "control_after_generate"], "reason": "missingSubgraphInput", "attemptedAtVersion": 1},
    ], **extra}


def test_a_value_the_editor_set_aside_wins_once_and_never_undoes_an_edit(oi):
    """video_ltx2_i2v_lora: the editor restores hostValue over widgets_values at every
    load, so an edited prompt opened with the old text."""
    wf = _wf(_instance(properties=_set_aside()))
    assert _sampler(wf, oi)["steps"] == 11
    _edit(wf, oi, {"op": "set_widget", "node_id": 1, "input": "steps", "value": 12})
    saved = wf.to_ui()["nodes"][0]
    assert "hostValue" not in json.dumps(saved["properties"]) and len(saved["properties"]["proxyWidgetErrorQuarantine"]) == 2
    assert _sampler(Workflow.from_ui(wf.to_ui()), oi)["steps"] == 12


def test_named_values_already_hold_what_was_set_aside(oi):
    wf = _wf(_instance(properties=_set_aside(), widgets_values_named={"seed": 777, "steps": 9}))
    assert _sampler(wf, oi)["steps"] == 9
    assert "hostValue" not in json.dumps(wf.to_ui()["nodes"][0]["properties"])


def test_values_set_aside_on_a_nested_instance_are_used(oi):
    nested = _definition() | {"id": INNER, "name": "Deep"}
    inner = _instance(7, (), type=INNER, properties=_set_aside())
    wrap = {"id": OUTER, "name": "Wrap", "inputs": [], "outputs": [], "nodes": [inner], "links": []}
    ks = _sampler(_wf(_instance(values=()), definitions=[wrap, nested]), oi)
    assert (ks["seed"], ks["steps"]) == (42, 11)


def test_a_definition_that_contains_itself_does_not_hang():
    sg = _definition()
    sg["nodes"][0] = _instance(3, (), inputs=[_widget("seed", "INT", 31)])
    sg["links"] = [_link(31, -10, 0, 3, 0)]
    assert host_widgets(sg, {OUTER: sg}) == []


# --- edits -------------------------------------------------------------------


@pytest.mark.parametrize("op", [{"input": "steps"}, {"input": "quality"}, {"index": 1}])
def test_set_widget_on_the_instance_reaches_the_run(oi, op):
    wf = _wf()
    applied = _edit(wf, oi, {"op": "set_widget", "node_id": 1, "value": 12, **op})
    assert wf.nodes[1].widgets_values == [777, 12] and "steps" in applied[0]
    assert _sampler(wf, oi)["steps"] == 12


def test_instance_writes_are_checked_like_the_inner_widget(oi):
    wf = _wf()
    with pytest.raises(ValueError, match=r"KSampler #3 inside the subgraph.*steps"):
        _edit(wf, oi, {"op": "set_widget", "node_id": 1, "input": "steps", "value": 0})
    with pytest.raises(ValueError, match="itself holds"):
        _edit(wf, oi, {"op": "set_widget", "node_id": 1, "input": "cfg", "value": 3.0})


def test_replace_in_widget_edits_the_instance_text(oi):
    sg = _definition()
    sg["nodes"] = [{"id": 3, "type": "CLIPTextEncode", "widgets_values": ["inner"], "outputs": [],
                    "inputs": [{"name": "clip", "type": "CLIP", "link": None}, _widget("text", "STRING", 31)]}]
    sg["inputs"], sg["links"] = [{"name": "prompt", "type": "STRING", "linkIds": [31]}], [_link(31, -10, 0, 3, 1, "STRING")]
    wf = _wf(_instance(values=["a red car"]), definitions=[sg])
    _edit(wf, oi, {"op": "replace_in_widget", "node_id": 1, "input": "prompt", "old": "red", "new": "blue"})
    assert wf.nodes[1].widgets_values == ["a blue car"]


def test_a_definition_write_no_run_would_see_is_refused(oi):
    wf = _wf()
    op = {"op": "set_widget_in_definition", "definition_id": OUTER, "node_id": 3, "input": "steps", "value": 30}
    with pytest.raises(ValueError, match=r"set_widget with node_id=1 input='steps'"):
        _edit(wf, oi, op)
    assert "NOTE" in _edit(wf, oi, {**op, "force": True})[0]
    assert "NOTE" not in _edit(wf, oi, {**op, "input": "cfg", "value": 3.0})[0]  # not exposed: this is what runs
    assert _sampler(wf, oi)["cfg"] == 3.0


def test_a_definition_write_some_instances_use_says_which_do_not(oi):
    wf = _wf(_instance(1), _instance(2, ()))
    note = _edit(wf, oi, {"op": "set_widget_in_definition", "definition_id": OUTER, "node_id": 3, "input": "steps", "value": 30})[0]
    assert "node_id=1 input='steps'" in note and "node_id=2" not in note
    assert [_sampler(wf, oi, n)["steps"] for n in (0, 1)] == [9, 30]


def test_removing_an_inner_node_keeps_the_other_values_in_place(oi):
    sg = _definition()
    sg["nodes"].append({"id": 4, "type": "EmptyLatentImage", "widgets_values": [512, 512, 1], "outputs": [],
                        "inputs": [_widget("width", "INT", 33)]})
    sg["inputs"].insert(0, {"name": "width", "type": "INT", "linkIds": [33]})
    sg["links"] = [_link(16, 3, 0, -20, 0, "LATENT"), _link(33, -10, 0, 4, 0), _link(31, -10, 1, 3, 4), _link(32, -10, 3, 3, 5)]
    wf = _wf(_instance(values=(1024, 777, 9)), definitions=[sg])
    _edit(wf, oi, {"op": "remove_node_from_definition", "definition_id": OUTER, "node_id": 4})
    assert wf.nodes[1].widgets_values == [777, 9]
    assert _sampler(wf, oi)["steps"] == 9


def _encoder(nid, link, out):
    return {"id": nid, "type": "CLIPTextEncode", "widgets_values": [f"inner {nid}"],
            "inputs": [{"name": "clip", "type": "CLIP", "link": None}, _widget("text", "STRING", link)],
            "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": [out]}]}


@pytest.mark.parametrize("names, slot, want", [
    (("text", "text_1"), 0, ["OUTER", "nested B"]),
    (("text", "text_1"), 1, ["nested A", "OUTER"]),
    (("prompt", "text"), 1, ["nested A", "OUTER"]),
])
def test_an_outer_value_reaches_only_the_nested_input_it_feeds(oi, names, slot, want):
    """Both inner widgets are called text, as in most image workflows: a positive and a
    negative prompt. Matching on that name gave both the outer one's value."""
    deep = {"id": INNER, "name": "Two", "outputs": [],
            "inputs": [{"name": n, "type": "STRING", "linkIds": [i + 1]} for i, n in enumerate(names)],
            "nodes": [_encoder(1, 1, 3), _encoder(2, 2, 4)],
            "links": [_link(1, -10, 0, 1, 1, "STRING"), _link(2, -10, 1, 2, 1, "STRING")]}
    nested = _instance(7, ("nested A", "nested B"), type=INNER,
                       inputs=[_widget(n, "STRING", 1 if i == slot else None) for i, n in enumerate(names)])
    wrap = {"id": OUTER, "name": "Out", "inputs": [{"name": "text", "type": "STRING", "linkIds": [1]}], "outputs": [],
            "nodes": [nested], "links": [_link(1, -10, 0, 7, slot, "STRING")]}
    api = _wf(_instance(values=("OUTER",)), definitions=[wrap, deep]).to_api(oi)
    assert [e["inputs"]["text"] for e in api.values()] == want


def test_deep_nesting_reads_each_layout_once():
    """Read once per input instead, six levels of 20 inputs are 64 million reads."""
    ids = [f"{i:08d}-bbbb-4ccc-8ddd-eeeeeeeeeeee" for i in range(7)]
    links = [_link(n + 1, -10, n, 1, n, "STRING") for n in range(20)]
    defs = {
        sg_id: {"id": sg_id, "inputs": [{"name": f"t{n}", "linkIds": [n + 1]} for n in range(20)], "links": links,
                "nodes": [{"id": 1, "type": inner, "inputs": [_widget(f"t{n}", "STRING", n + 1) for n in range(20)]}]}
        for sg_id, inner in zip(ids, [*ids[1:], "AnyNode"], strict=True)
    }
    layout = host_widgets(defs[ids[0]], defs)
    assert [h.name for h in layout if h] == [f"t{n}" for n in range(20)]
    assert layout[0] and layout[0].node["type"] == "AnyNode"


# --- seeds, import, reporting ------------------------------------------------


def test_the_instance_seed_rolls_by_the_inner_control(oi):
    wf = _wf()
    changes: list[str] = []
    assert wf.apply_seed_control(oi, changes)
    seed, steps = wf.nodes[1].widgets_values
    assert seed != 777 and steps == 9 and changes[0].startswith("#1 seed: 777 -> ")
    linked = _wf(_instance(inputs=[_widget("seed", "INT", 40)]), nodes=[{"id": 5, "type": "Reroute", "outputs": [
        {"name": "", "type": "*", "links": [40]}]}], links=[[40, 5, 0, 1, 0, "INT"]])
    linked.apply_seed_control(oi)
    assert linked.nodes[1].widgets_values[0] == 777  # fed by a link, so the browser leaves it


def _counting(**extra):
    """The definition with its seed on increment, so a roll is exactly +1."""
    sg = _definition() | extra
    sg["nodes"][0]["widgets_values"][1] = "increment"
    return sg


def _hidden_seed():
    """... and the seed not exposed: it has a value only inside the definition."""
    sg = _counting()
    sg["inputs"], sg["links"] = sg["inputs"][1:], [
        _link(16, 3, 0, -20, 0, "LATENT"), _link(30, -10, 0, 3, 3, "LATENT"), _link(32, -10, 1, 3, 5)]
    sg["nodes"][0]["inputs"][4]["link"] = None
    return sg


def test_a_seed_inside_a_subgraph_rolls_once_for_all_its_instances(oi):
    sg = _hidden_seed()
    sg["nodes"][0]["widgets_values_named"] = {"seed": 42}  # the editor would restore it from here
    wf = _wf(_instance(1, (9,)), _instance(2, (8,)), definitions=[sg])
    changes: list[str] = []
    for want in (43, 44):
        assert wf.apply_seed_control(oi, changes)
        assert [_sampler(wf, oi, n)["seed"] for n in (0, 1)] == [want, want]
    assert changes == ["#1:3 seed: 42 -> 43", "#1:3 seed: 43 -> 44"]
    saved = wf.to_ui()["definitions"]["subgraphs"][0]["nodes"][0]
    assert saved["widgets_values"][0] == 44 and "widgets_values_named" not in saved


def test_an_exposed_seed_rolls_where_its_value_is_held(oi):
    held, bare = _wf(definitions=[_counting()]), _wf(_instance(values=()), definitions=[_counting()])
    for wf in (held, bare):
        assert wf.apply_seed_control(oi)
    inner = lambda wf: wf.subgraph_defs()[OUTER]["nodes"][0]["widgets_values"][0]  # noqa: E731
    assert (held.nodes[1].widgets_values[0], inner(held)) == (778, 42)
    assert (bare.nodes[1].widgets_values, inner(bare)) == ([], 43)
    # one instance has its own seed, the other runs the inner one: both advance
    both = _wf(_instance(1), _instance(2, ()), definitions=[_counting()])
    both.apply_seed_control(oi)
    assert [_sampler(both, oi, n)["seed"] for n in (0, 1)] == [778, 43]


def test_seeds_that_do_not_run_or_are_fed_by_a_link_stay(oi):
    source = {"id": 5, "type": "Reroute", "outputs": [{"name": "", "type": "*", "links": [40]}]}
    fed = _wf(_instance(values=(), inputs=[_widget("seed", "INT", 40)]), nodes=[source],
              links=[[40, 5, 0, 1, 0, "INT"]], definitions=[_counting()])
    assert not fed.apply_seed_control(oi)
    inside = _hidden_seed()
    inside["nodes"].append({"id": 8, "type": "Reroute", "inputs": [], "outputs": [{"name": "", "type": "*", "links": [34]}]})
    inside["nodes"][0]["inputs"][4]["link"] = 34
    inside["links"].append(_link(34, 8, 0, 3, 4))
    assert not _wf(_instance(values=(9,)), definitions=[inside]).apply_seed_control(oi)
    assert not _wf(_instance(mode=2), definitions=[_hidden_seed()]).apply_seed_control(oi)


def test_a_primitive_inside_a_subgraph_rolls(oi):
    sg = _hidden_seed()
    sg["nodes"].append({"id": 8, "type": "PrimitiveNode", "widgets_values": [500, "increment"], "inputs": [],
                        "outputs": [{"name": "INT", "type": "INT", "links": [34]}]})
    sg["nodes"][0]["inputs"][4]["link"] = 34
    sg["links"].append(_link(34, 8, 0, 3, 4))
    wf = _wf(_instance(values=(9,)), definitions=[sg])
    changes: list[str] = []
    assert wf.apply_seed_control(oi, changes) and changes == ["#1:8 value: 500 -> 501"]
    assert _sampler(wf, oi)["seed"] == 501


@pytest.mark.parametrize("values, seed", [((777, 9), 778), ((), 43)])
def test_seeds_of_a_nested_instance_roll(oi, values, seed):
    wrap = {"id": OUTER, "name": "Wrap", "inputs": [], "outputs": [], "links": [],
            "nodes": [_instance(7, values, type=INNER)]}
    wf = _wf(_instance(values=()), definitions=[wrap, _counting(id=INNER)])
    changes: list[str] = []
    assert wf.apply_seed_control(oi, changes)
    assert changes[0].startswith("#1:7 seed" if values else "#1:7:3 seed")
    assert _sampler(Workflow.from_ui(wf.to_ui()), oi)["seed"] == seed


def test_a_null_is_saved_as_the_value_that_runs(oi):
    """The editor opens a null setting empty, though draftsman ran the inner value."""
    wf = _wf(_instance(values=(None, 9)))
    assert fill_holes(wf, oi) == ["#1 seed: '42'"]
    assert wf.nodes[1].widgets_values == [42, 9]
    assert fill_holes(wf, oi) == []


def test_a_definition_edit_never_leaves_a_null_on_an_instance(oi):
    wf = _wf(_instance(properties=_set_aside(), values=()))  # steps set aside, no seed saved
    assert wf.nodes[1].widgets_values == [None, 11]
    _edit(wf, oi, {"op": "set_widget_in_definition", "definition_id": OUTER, "node_id": 3, "input": "cfg", "value": 3.0})
    assert wf.nodes[1].widgets_values == [42, 11]


def test_import_settles_instance_values_by_name(oi):
    data = {"nodes": [_instance(widgets_values_named={"seed": 777, "steps": 11})], "links": [],
            "definitions": {"subgraphs": [_definition()]}}
    realigned, conflicts = server._settle_named_values(data, Workflow.from_ui(data), oi)
    assert not realigned and "steps 9 here, 11 in the browser" in conflicts[0]
    data["nodes"][0] = _instance(values=(9, 777), widgets_values_named={"steps": 9, "seed": 777})
    wf = Workflow.from_ui(data)
    assert server._settle_named_values(data, wf, oi)[0]
    assert wf.nodes[1].widgets_values == [777, 9]


def test_a_parameter_added_mid_list_realigns_by_name():
    """CreateVideo gained chroma_subsampling before codec; no saved value differs, the
    new name is just absent, so 'none' was read as the chroma setting."""
    combo = lambda *o: ["COMBO", {"options": list(o), "default": o[0]}]  # noqa: E731
    oi = {"CreateVideo": {"input": {"required": {"fps": ["FLOAT", {"default": 30.0}], "chroma": combo("auto", "444"),
                                                 "codec": combo("none", "h264")}},
                          "input_order": {"required": ["fps", "chroma", "codec"]}, "output": ["VIDEO"],
                          "output_name": ["VIDEO"], "python_module": "nodes"}}
    raw = {"id": 1, "type": "CreateVideo", "widgets_values": [30, "none"], "widgets_values_named": {"fps": 30, "codec": "none"}}
    wf = Workflow.from_ui({"nodes": [raw], "links": []})
    assert server._settle_named_values({"nodes": [raw]}, wf, oi)[0]
    assert wf.nodes[1].widgets_values == [30, "auto", "none"]


def test_validate_reads_the_value_that_runs_and_names_where_it_is_set(oi):
    assert not any(f.get("input") == "steps" for f in validate(_wf(), oi))
    bad = [f for f in validate(_wf(_instance(values=(777, "many"))), oi) if f.get("input") == "steps"]
    assert [f["level"] for f in bad] == ["error"]
    # set_widget_in_definition would be refused, so the finding must not point there
    assert "set_widget node_id=1, input='steps'" in bad[0]["message"] and "definition_id" not in bad[0]
    # the same widget without a value on the instance is fixed in the definition
    sg = _definition()
    sg["nodes"][0]["widgets_values"][2] = "many"
    inner = [f for f in validate(_wf(_instance(values=(777,)), definitions=[sg]), oi) if f.get("input") == "steps"]
    assert inner[0]["definition_id"] == OUTER and "editable in place" in inner[0]["message"]


def test_a_definition_write_no_run_would_see_is_refused_for_every_widget_fed(oi):
    sg = _definition()
    second = copy.deepcopy(sg["nodes"][0]) | {"id": 4}
    second["inputs"] = [dict(i, link=33 if i["name"] == "steps" else None) for i in second["inputs"]]
    sg["nodes"].append(second)
    sg["links"].append(_link(33, -10, 2, 4, 5))
    write = {"op": "set_widget_in_definition", "definition_id": OUTER, "node_id": 4, "input": "steps", "value": 33}
    with pytest.raises(ValueError, match=r"would not change the run.*node_id=1 input='steps'"):
        _edit(_wf(definitions=[sg]), oi, write)
    # one of two instances runs the definition's value: written, with a note
    both = _wf(_instance(1), _instance(2, (5,)), definitions=[sg])
    assert "NOTE" in _edit(both, oi, write)[0]


async def test_inspect_names_the_instance_values(oi, monkeypatch):
    async def info(*_a, **_k):
        return oi

    monkeypatch.setattr(server, "_object_info", info)
    monkeypatch.setattr(server, "_wf", lambda _id: _wf())
    monkeypatch.setattr(server, "_session", lambda: type("S", (), {"title": staticmethod(lambda _i: "t")})())
    out = await server.inspect_workflow("x")
    assert out["nodes"][0]["widget_names"] == ["seed", "steps"]
