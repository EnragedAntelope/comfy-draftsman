"""0.25.17: the TriggerWord Toggle's JS trigger_words socket is known, and
file refs under a pack's own key stay out of data_outputs."""

from __future__ import annotations

from typing import Any

from comfy_draftsman import server
from comfy_draftsman.comfy.client import ComfyClient
from comfy_draftsman.graph.model import Workflow

OI: dict[str, Any] = {
    "TriggerWord Toggle (LoraManager)": {
        "input": {"required": {"group_mode": ["BOOLEAN", {"default": True}],
                               "default_active": ["BOOLEAN", {"default": True}],
                               "allow_strength_adjustment": ["BOOLEAN", {"default": False}]},
                  "optional": {}, "hidden": {"id": "UNIQUE_ID"}},
        "output": ["STRING"],
    },
    "PrimitiveStringMultiline": {"input": {"required": {"value": ["STRING", {"multiline": True}]}}, "output": ["STRING"]},
}
TOGGLE = "TriggerWord Toggle (LoraManager)"


def test_toggle_trigger_words_is_a_known_socket():
    api = {
        "1": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "a, b"}},
        "2": {"class_type": TOGGLE, "inputs": {"group_mode": True, "default_active": True,
                                               "allow_strength_adjustment": False, "trigger_words": ["1", 0]}},
    }
    assert server._unknown_api_inputs(api, OI) == []
    wf = Workflow.from_api(api, OI)
    slot = wf.nodes[2].input_by_name("trigger_words")
    assert slot is not None and slot.link is not None and slot.type == "string"
    assert wf.to_api(OI)["2"]["inputs"]["trigger_words"] == ["1", 0]


def test_add_node_gives_the_toggle_its_socket():
    wf = Workflow.new()
    src = wf.add_node("PrimitiveStringMultiline", object_info=OI)
    tog = wf.add_node(TOGGLE, object_info=OI)
    wf.connect(src.id, "STRING", tog.id, "trigger_words", OI)
    assert [s.name for s in tog.inputs].count("trigger_words") == 1


def test_file_refs_under_a_pack_key_are_not_data():
    history = {"outputs": {
        "48": {"a_images": [{"filename": "a.png", "subfolder": "", "type": "temp"}],
               "b_images": [{"filename": "b.png", "subfolder": "", "type": "temp"}]},
        "22": {"text": ["the prompt"]},
        "9": {"filenames": ["out/x.png"]},
    }}
    assert ComfyClient._collect_data_outputs(history) == {"22": {"text": "the prompt"}, "9": {"filenames": ["out/x.png"]}}
