# Plan: 0.25.16

Working plan for the next round. Deleted when the round lands; the CHANGELOG keeps the record.

## Bugs from the v4 MOSS session (checked against origin/main 7b91e81)

1. **Sweep `freeze` re-runs frozen-stage outputs.** `_freeze_stage` (server.py) rewires the cells to the frozen image, but output nodes that only show the frozen stage (an LLM PreviewAny, an EA_LMStudio marked `output_node`) stay in every cell's API prompt and re-run each time. Fix: after rewiring, drop output nodes that no longer reach a cell output through anything but the frozen stage. Test: a freeze cell prompt has no PreviewAny fed only by the frozen branch.
2. **`no-prompt-preview` names the wrong prompt.** lint.py says "writes the positive prompt" for any LLM node, including one that writes a face-pass phrase or a negative. Fix: "writes a prompt". Test: update the message assertion.
3. **`organize_workflow(layout="nudge")` cascades.** `nudge_overlaps` moves the right/lower node of each overlapping pair; on a hand-arranged graph that moved 23 user nodes to make room for 3 new ones. Fix: move the newer (higher id) node of each pair, so placed user nodes stay put, and report overlaps that existed before the edit separately. Test: a graph with one new node overlapping an old one moves only the new node.
4. **A fresh LoRA Manager Randomizer or Pool has no config.** `lm_fresh_widgets` gives `add_node` no `randomizer_config` / `pool_config` dicts, so the JS side shows an empty widget and headless runs fall back to backend `.get()` defaults that the UI never shows. Fix: write the pack's own defaults (lora_randomizer.py `roll_mode: always`, `count_mode: range`, 3-7, strengths 0-1, recommended scale 0.5-1; lora_pool.py `_default_config`). Test: add_node of each yields the dict.
5. **Sweeps drop text outputs.** `run_workflow` returns `data_outputs` (LLM text, Show Text), a sweep run does not, so judging a prompt-writer sweep needed `/history`. Fix: carry per-run `data_outputs` (clipped like run_workflow's). Test: a sweep result with a text node has them.
6. **(optional) `lora-base-mismatch` from the filename.** When neither `ss_base_model_version` nor `base_model` names a variant, a filename word (`MOSS-base`, `_sft`) is the only evidence. Only add if it stays precise: a variant word bounded by separators, never a substring.

Not bugs (checked): `inspect_workflow` keeps full note text under `notes`; the `get_node_info` positional error was a caller script.

## Reference-identity workflow (new)

Character LoRAs give weak likeness on MOSS. Goal: a t2i workflow that takes a source photo and keeps the face and body while following the prompt. Engines installed: Qwen-Image-Edit-2511, Krea 2 Edit, FIBO 2 Edit Turbo, H3-Image edit, Qwen Image 2.1 edit. Method: an original, distinctive reference person; a bake-off with angled, full-body and expression prompts; ArcFace likeness plus visual review for photographic texture; then an optional refine stage. Findings go into the family floors and this round's notes.

New bugs or ideas found during that work are added below as they turn up.

## Found during the identity work

(filled in as found)
