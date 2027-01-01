# Changelog

## 0.25.28 - audit against ComfyUI 0.50.0

### Added

- `blocked_nodes` in `run_workflow`, `get_run_status` and sweep results: nodes skipped
  because one before them blocked its branch on purpose, with its message.
- `search_nodes` reads the search words nodes declare ("ckpt" finds
  CheckpointLoaderSimple) and marks them `matched_alias`. Deprecated nodes are marked and
  come last, here and in `get_node_info`.
- `get_instance_info` adds a `version_note` when ComfyUI is older than 0.3.50, the oldest
  version draftsman is tested with. Nothing is blocked.
- Step progress for nodes written against ComfyUI's V3 API.
- `set_widget` and `replace_in_widget` work on the settings a subgraph node holds, by
  name, label or `index`, and `inspect_workflow` names them.
- `port_workflow` swaps a model, text encoder and VAE that are loaded separately: for the
  new family's files, or for one checkpoint and back. Before, it only replaced a
  checkpoint. A detector's model, a prompt writer's language model, the sound VAE and a
  helper pipeline of its own stay as they are.
- Loader details for 26 more model families, from Comfy-Org's official templates.
  Ideogram 4 (two models) and MiniMax H3 (a picture and a sound VAE) need more than a
  model, a text encoder and a VAE, and LTX's text encoder differs per release: there the
  port names the loaders to set by hand.

### Changed

- Every call to ComfyUI goes out under `/api`. 0.50.0 deprecates the routes without it.
- One job is stopped through ComfyUI's Jobs API where it exists (0.26.0), otherwise as
  before. `manage_queue(action="interrupt")` says when the job had already finished, and
  asks only about the jobs it was told to stop.
- `set_widget_in_definition` refuses a value that every instance of the subgraph
  overrides, and names the edit that works; `force` writes it anyway.
- A validation finding about a value the subgraph node holds names the `set_widget` call
  that fixes it, instead of the definition.
- `port_workflow` flags what it can't port instead of skipping it or reporting a change
  that does nothing: a setting wired from another node, a loader it does not know, LoRAs
  and ControlNets made for the old model, and two models that became the same one.
- `port_workflow` uses the settings of the file it picked (8 steps and CFG 1 for Z-Image
  Turbo, not the base model's 30 and 4) and names it as `variant`. A model that is the
  target family already is kept.
- `get_model_guidance` leaves out `loader_nodes` where `components` says the same.

### Fixed

- A subgraph node saved by a current ComfyUI (0.29.0 or later) runs with the values set
  on it. Draftsman read only the older file form and ran the values stored inside the
  subgraph, so prompts, seeds and steps could differ from the browser's. Seeds on the
  node now advance between runs too.
- Two older forms of subgraph values are read as well: entries that name an input of the
  subgraph instead of a node, and values the editor set aside while converting an old file
  (`proxyWidgetErrorQuarantine`). The editor put the latter back at every load, which would
  have undone an edit made here.
- `port_workflow` ports what is inside subgraphs, nested ones included. It changed
  nothing there and did not say so. An exposed checkpoint setting becomes the new model's.
- `port_workflow` leaves the checkpoint of a helper model (SAM3, pose) alone.
- `port_workflow` picked wrong files: for FLUX.1 a FLUX.2 model, and any VAE whose name
  ends in "ae.safetensors", such as KolorsVAE. Files are now told apart by the family
  their name belongs to, and an edit model is replaced by an edit model where there is one.
- `port_workflow` set values a node refuses, such as 30 steps on SDTurboScheduler, which
  takes 10. It now leaves the value and names it. A port that fails changes nothing.
- ACE-Step 1.5 sound models were taken for Stable Diffusion 1.5.
- A new node takes no id that a leftover link still names. It was wired to that link, so a
  loader could end up as a sampler's negative prompt.
- A file with null in place of a node's widget values can be imported. It raised an error.
- A setting that a subgraph loses is dropped from every subgraph node that showed it,
  nested ones included. The values after it used to move onto the wrong settings.
- A seed inside a subgraph that its node does not expose, or holds no value for, advances
  between runs as in the browser. It never changed, so repeated runs gave the same image.
- A subgraph setting saved as null is replaced with the value that runs, on import
  (`empty_values_filled`) and after an edit. The editor would show it empty.
- A missing model is reported when nothing of its kind is installed. An empty list passed
  validation, and ComfyUI then refused the run.
- A run is known to be draftsman's from the moment it is sent. Until it finished, or if
  the caller gave up on it, `manage_queue` listed it as somebody else's.
- A node that blocks its own branch on purpose no longer ends the run as an error.
- An edit with a null, a list or a number where an id, a title or widgets belong is
  reported by operation. 65 such cases raised a Python error. So did an edit inside a
  nested subgraph, which is still not supported.
- Values of a node that gained a parameter in the middle of its list are matched by name
  on import even when no value differs, on subgraph nodes as well.
- A leftover link into a subgraph's inner node no longer replaces the value of an input
  that is wired elsewhere.
- Node definitions are read again after ComfyUI restarts (0.47.0 or later).
- The first background run of a session no longer loses its early progress events.
- After an edit inside a subgraph, `changed` no longer lists an unrelated node that has
  the same id outside it.
- Sweep frame sheets older than 30 days are removed like the other sheets.

## 0.25.27 - sweep and saver feedback

### Added

- `get_instance_info` returns `output_dir`, ComfyUI's output folder on its own machine,
  when the launch arguments say where it is.
- `import_workflow` lists `value_conflicts`: widgets a file stores two different values
  for, by position and by name. The editor restores the named one, so a file changed by
  another tool could show one value there while draftsman ran the other.

### Fixed

- `import_workflow` matches values by their saved names when a node gained or moved a
  parameter since the file was saved, as the browser does, and lists the nodes in
  `widgets_realigned`. Every later value was read as its neighbour's. Nodes where this
  can't be done safely keep their values and are reported as before.
- `%date%` tokens expand only in a `filename_prefix` widget, as in the browser. Any
  other text holding one was changed too, so a run did not test the node's own date
  handling. A saver whose prefix arrives over a link now gets the token as typed.
- `set_pos` raises a `size` smaller than the editor draws and says so. The next node
  could end up overlapped.
- Sweep contact, crop and frame sheets have larger labels on two lines, numbered `#1`,
  `#2`, ...; each run carries the same number as `cell`. The label, seed and timing ran
  together in tiny text.
- Krea2's 16 px VAE grain is reported as `banding_grain`, not as visible stripes.
- `view_output(max_dim=None)` re-encodes a large image at higher quality, and any
  re-encoded view says so in `note`. `save_output` still copies the exact file.
- A finding on a node inside a subgraph names it `#<instance>:<inner>`. It used an
  internal id that is in no file and changed when a node was added.

## 0.25.26 - workflow sharing feedback

### Fixed

- The "closest installed option" for a missing model file never comes from another
  model family: a missing MiniMax H3 image model got the H3 video model.
- `import_workflow` points a bare model file name at the one installed file of that
  name in a subfolder, as templates already did, and lists it in
  `model_paths_resolved`. Such files were reported as missing.
- `organize_workflow` leaves room for long node titles. The editor widens a node to
  fit its title on load, so a loader titled with its file name grew over the next
  node. The `overlap` lint and `layout="nudge"` count title width too, so a saved
  workflow can report overlaps it did not before.
- A loader title shortens a long file name at the end of a word.
- Knob tables list 6 options of a long dropdown, not 24.
- Generated notes use plain keyboard characters: no long dashes, curly quotes or
  ellipsis characters, whether from the shipped guidance or a recorded learning.
- `import_workflow(file_path=...)` names the workflow after its file, not "imported".

## 0.25.25 - repo audit

### Fixed

- Editing a widget inside a subgraph definition (`set_widget_in_definition` and the
  other definition ops) no longer breaks the saved file: the definition's links were
  written in the root graph's array form, which the browser can't read there, so the
  subgraph opened with nothing wired inside. Importing a file an older version saved
  this way repairs it; save it again to keep the repair.
- Renamed inputs and outputs (`label`), slot shapes, and a node's shape, box color
  and "show advanced" state survive import and save. They were dropped.
- An input fed by a muted node is left out of the prompt, as the browser does. An
  optional one now runs with a warning instead of refusing the run; a widget input
  keeps its own value; a required one is still an error.
- `get_run_status` reports an interrupted run as an error (it said `success`), keeps
  the error status after ComfyUI's closing event, gives the queue position in run
  order, and no longer says `unknown` for a run that finishes while it looks.
- `manage_queue(interrupt)` stops only the prompt it checked, never one that started
  in the meantime, and honours `prompt_ids`. `delete` counts what was really pending
  and lists the rest as `not_pending`.
- A sweep keeps its finished cells and contact sheet when ComfyUI goes away. A run
  whose event stream closes returns `disconnected` with its `prompt_id`, and a stopped
  ComfyUI gives the usual "can't reach ComfyUI" message for a run too.
- 3D files (`SaveGLB`) are listed as outputs and can be saved with `save_output`.
- A failed preview fetch, or a video listed first, no longer costs the run's result
  or its preview image.
- `run_workflow(wait=False, save_dir=...)` is refused before the seed is advanced.
- `connect` rejects an output number the node doesn't have.
- PrimitiveNode values get `%date%` filled in and list values wrapped like typed ones;
  API import unwraps list values; a subgraph input wired straight to an output works.
- A user and password in `COMFYUI_URL` are kept out of messages and tool results, and
  a URL without `http://` works.
- A Comfy Registry outage or non-JSON answer no longer fails `diagnose_workflow`; an
  empty `data:` in a learned file no longer fails `record_learning`; a truncated image
  is reported as not decodable.

### Changed

- `list_models`, `list_templates` and `list_workflows` match all words of `search` in
  any order ("flux inpaint"), and `list_workflows` caps the names it returns.

## 0.25.24 - nudge and sweep timing feedback

### Fixed

- `organize_workflow(layout="nudge")` moves each node to a spot clear of every
  other node, nodes it moved earlier included. A move one step past its blockers
  could land on a third node, and dense graphs ran out of passes with moved nodes
  still overlapping; a second call was needed to clear them.

### Added

- `run_workflow` results and sweep runs whose sampler calls the model 2-3 times
  per step (`seeds_2`, `heun`, `dpmpp_sde`, `dpm_2`, ...) carry `passes_per_step`,
  with a note that their `sampling_s` is that multiple of a one-pass sampler's,
  not slowness.
- `set_widget`, `replace_in_widget` and `set_widget_in_definition` take `widget`
  as another name for `input` (an explicit `input` wins). Before, a sweep variant
  written with `widget` came back `invalid`.

## 0.25.23 - subgraph widget and dropdown feedback

### Fixed

- `set_widget` by `index` checks the value like a by-name write whenever the
  position maps to a named widget, including a subgraph instance's proxied
  widget (checked against its inner node). A bad ResolutionSelector
  `aspect_ratio` or LoadImage file now fails at edit time, not at run time.
  `"force": true` still overrides; a position no widget name covers stays raw.
- `create_workflow` from a template points a bare model file name at the one
  installed file of that name in a subfolder (`krea2_turbo_fp8_scaled.safetensors`
  kept as `krea2/...`) and lists the changes as `model_paths_resolved`.
  `set_widget` resolves a bare file name the same way.

### Added

- `inspect_workflow` lists `widget_names` (in widgets order) for every node whose
  class is installed, inner subgraph nodes included, so `set_widget_in_definition`
  needs no guessing (a text primitive's widget is `value`).

## 0.25.22 - video sweep and stale cache feedback

### Fixed

- `run_workflow` and sweeps send the workflow with the prompt (`extra_pnginfo`),
  as the browser does: saved files drag back into ComfyUI, and nodes that read it
  stop logging errors. A sweep cell embeds its own variant and seed; a seed
  inside a subgraph keeps its saved value there.
- `edit_workflow` and `import_workflow` look a class missing from the cached
  schema up on the instance before calling it "not installed", so a pack added
  by a ComfyUI restart works at once. `search_nodes` re-reads the schema when
  nothing matches by name and the cache is over a minute old.
- `organize_workflow` files a loader that a pack lists in its own menu (Image
  Saver's "UNet loader with Name") under Models & LoRAs, not Post-Processing.
- Layout uses the height the editor really draws: wired growing inputs (H3
  reference images), every multiline box, and LoRA Manager's JS widgets.
  `edit_workflow` gives a new node that size, and the `overlap` lint and
  `layout="nudge"` count a node saved shorter at its drawn height.
- The `minimax_h3` floor no longer says Comfy Kitchen attention can't run
  int8_convrot.
- A sweep uses a run's still image even when a video is listed before it.

### Added

- Sweeps of video workflows return `frame_strips`: one row per video, 6 frames
  from start to end. Needs `ffmpeg` on the server's PATH; the result says so
  when a strip could not be made.
- `search_nodes` also finds nodes by a word in a dropdown value
  (`matched_choice`), model file names excluded.
- `search_node_packs` adds packs whose node class names contain the query: the
  registry's text search for "RTX" left out NVIDIA's own pack.
- A model file ComfyUI doesn't list is reported as an unfinished download, or
  as absent from a folder that exists (local instances only).

### Changed

- Sweep text: a text repeated in another node, or inside a longer one such as a
  log, is shown once and named after that. A node's later texts are clipped at
  300 characters (`get_run_status(full_output=)` has the whole text).

## 0.25.21 - import control and find_workflow feedback

### Fixed

- `import_workflow` of an API prompt keeps a seed's `control_after_generate`
  (bare or `<widget>__control_after_generate`) in the node's control slot. It
  was silently replaced by `fixed` and listed in `unknown_inputs` as dropped.
  A bare key on a node with two seed controls is still reported: it is
  ambiguous.
- `find_workflow` no longer matches a 1-2 letter intent word ("to") inside a
  longer word ("photo"), and drops more filler words.
- `find_workflow` ranking weights each intent word by where it hits: workflow
  name, family or base model 3, text encoder, LoRA or feature tag 2, prompt
  text 1. A common prompt word ("portrait") no longer ties a workflow of
  another model with one that matches the requested model.
- `find_workflow` profiles the most recently changed workflows first (it
  took the first 400 in name order, so a library past that never saw its
  newest files) and caches each profile by modified time and size: a repeat
  search reads only changed files (about 30 s cold, 0.15 s warm on a
  300-file library). The scan cap is now 1000; `record_learning` clears the
  cache, since family guidance feeds the profile.
- `list_workflows` and `find_workflow` skip non-JSON files in the workflows
  folder (a `.md` notes file was listed and then fetched as `.md.json`).

### Added

- `find_workflow` indexes text encoder files (`clip_name*` and
  `text_encoder*` widgets, CLIP vision loaders excluded, returned as
  `text_encoders`), LoRAs in LoRA Manager and rgthree Power Lora Loader nodes,
  and prompts in a `prompt` widget (Qwen, Krea2 and other encoders).
- `find_workflow` reads a prompt that reaches its encoder over a link: it
  walks text inputs upstream (concat, regex, reroutes, KJNodes Get/Set
  pairs), prefers a Show Text node's displayed text (an LLM's generated
  prompt over its instruction), and takes a source's longest prose. It also
  profiles subgraph contents (prompts and models) through the expanded
  graph. On a 306-workflow library, prompts were found for 257, up from 145.
- `find_workflow` leaves out negative prompts (followed through conditioning
  pass-throughs, NAG inputs included), muted or bypassed encoders, and
  unwired ones, so an intent never matches a "no cartoon" negative and the
  `prompt_hint` is a positive prompt.
- A LoRA Manager LoRA name (stored without extension) is shown as the
  installed file when the instance has one with that name.
- The `video` feature tag covers Wan, LTX-V, Hunyuan Video and core video
  nodes (`...ToVideo`, latent-video, SaveVideo, CreateVideo). A bare "video"
  match is avoided because SeedVR2VideoUpscaler is a common image upscaler.

## 0.25.20 - stall and fast-path feedback

### Fixed

- `validate_workflow`, `diagnose_workflow`, `run_workflow`, `save_workflow`
  and a template `create_workflow` no longer re-read the full `/object_info`
  on every call, only when validation against the cache finds an error.
  ComfyUI answers nothing else while it builds that document (20 MB, 2.5-4 s
  here, longer on a busy install), so every refresh stalled every other call.
  A clean validate went from about 3 s to 0.01 s.

### Added

- `import_workflow(workflow_json=...)` takes a JSON object as well as its
  text, so an agent need not escape a whole graph or write a temp file.
- `organize_workflow` names the green knobs (`applied.knobs`, `#id title`),
  not just their count.
- The server instructions name the fastest build path: one API-format
  `import_workflow`, then organize/validate/run/save.
- README troubleshooting: why calls can wait on ComfyUI, and that a scripted
  client must await long calls.

### Not changed

- `check_setup` holds no state; a slow call after it was not reproducible
  (0.00 s `tools/list` after it). The server already answers requests
  concurrently; the stalls came from ComfyUI's object_info builds.
- No tool-wide timeout: HTTP calls already stop at `DRAFTSMAN_TIMEOUT`, and
  a cap on whole tools would cut off legitimate renders and sweeps.
- No per-class refresh: ComfyUI's `/object_info/<class>` rescans the model
  folder too (LoraLoader 2 s), so it is not cheaper for loader-heavy graphs.

## 0.25.19 - 0.25.18 follow-ups

### Fixed

- A missing model file's suggested "closest installed option" must share the
  file name's first word: a missing `ideogram_4.6_int8_convrot` UNet was
  offered `krea2_raw_int8_convrot`, and `flux1-dev` was offered a FIBO model.
  With no such match the message points at `list_models`.
- A PrimitiveNode value and a `force: true` write take the combo's listed path
  separator (`ideogram/x.safetensors` becomes `ideogram\x.safetensors` on
  Windows), as plain `set_widget` has since 0.25.18.
- The write-time hint for a missing LoRA no longer calls every LoRA optional:
  a clip-only LoRA a downstream node needs should be downloaded, not bypassed.

### Not changed

- `connect` still clears only short stale text (40 chars, no path or newline);
  the cleared value is named in the edit result.

## 0.25.18 - Ideogram 4.6 and sweep feedback

### Added

- `ideogram46` family floor: one UNet with BasicGuider, 12 steps, euler, no
  CFG, the clip-only magic-prompt LoRA, and the one-time first-run compile.
  `ideogram_4.6` files no longer detect as Ideogram 4 (cfg 7, 20 steps, two
  UNets).
- `diffusers-format-model` lint: a loader that selects a diffusers shard
  (`diffusion_pytorch_model-00001-of-00003.safetensors`) is told it needs a
  single-file ComfyUI checkpoint.
- `run_workflow` and sweeps add `first_run_note` when one node took over 2
  minutes (usually a one-time model load or kernel compile).

### Fixed

- Sweep seeds drive a seed linked from a value node (PrimitiveInt, a seed
  picker): its one int input is set. A node that computes the seed from a
  link (Int Add) is left alone. `seeded` names it; when no seed runs the
  message now warns that same-variant cells render identically.
- Sweep files carry their cell label: every `filename_prefix` ends with
  `_<label>-s<seed>`; a linked prefix gets a core StringConcatenate spliced in.
- Sweep `data_outputs` clips text at 1200 chars (as a plain run does) instead
  of 300, dropping back to 300 once the sweep has shown 12000 chars; a repeat of an earlier cell's text says `same as <cell>`, and
  `text_hint` names `get_run_status(full_output=)` for the whole text.
- `always_rerun` lists only nodes ComfyUI reported running, so a dead-end or
  unselected node is no longer reported on every sweep.
- A missing clip-only LoRA (strength_model 0, like Ideogram 4.6's magic-prompt
  LoRA) is no longer called optional to bypass; the knob table no longer calls
  its strengths a stylistic pull.
- `record_learning` accepts a list for `sampling.sampler` / `scheduler` (best
  first).
- Every tool rejects an argument it does not take (`list_templates(query=)`
  was silently ignored and listed everything).
- `set_widget` and `add_node` accept a model path with the other separator
  (`ideogram/x.safetensors` where Windows lists `ideogram\x.safetensors`).
- `connect` onto a text widget clears a short leftover value under the link
  (a copied node's `simple`) and names it. Schema defaults, text over 40
  chars, and anything with a newline, `/` or `%` are kept for a later
  disconnect.
- A missing image on a pack loader with an upload combo (LoadImageExtended)
  is an error, as on LoadImage, and points to `upload_image`. A pack image
  combo without an upload flag (Impact's ImageReceiver) stays advisory.
- LoRA Manager TriggerWord Toggle no longer reports `widget-count-drift` for
  its own saved state past the schema; a shortfall is still reported.
- `get_node_info` tooltips are clipped at 600 chars instead of 160, so a
  tooltip that explains each option (Krea2EditModelPatch, ColorTransfer) is
  readable.
- `ideogram4` floor names both encoder builds (`fp8_scaled` and
  `int8_convrot`).

### Not changed

- The `%model%` filename-preview lint report did not reproduce: lint is clean
  on the saved Ideogram 4.6 workflow with a filename preview inserted. The
  metadata saver recording a clip-only LoRA as a model LoRA is the save node's
  behavior.
- `record_learning` still replaces a note it overwrites (the old one is kept
  under `superseded:`), as its hint says.

## 0.25.17 - trigger-word socket and data outputs

### Fixed

- `import_workflow` of an API prompt no longer reports the LoRA Manager
  TriggerWord Toggle's `trigger_words` as an unknown input. The pack's JS draws
  that socket and its Python side accepts it, so the link was always kept and
  run. `add_node` now gives the toggle the socket, typed as the JS types it.
- `data_outputs` from `run_workflow` and sweeps skips lists of image refs under
  a pack's own key, such as the rgthree Image Comparer's `a_images` /
  `b_images` temp previews. They are files, not generated text.

## 0.25.16 - reference-identity session feedback

### Fixed

- `import_workflow` of an API prompt keeps each node's `_meta` title and maps
  LoRA Manager nodes to their saved layout (`{"__value__": [...]}` lists
  unwrapped, `loras` filled from the `text` tags when empty). Before, titles
  were lost and the LM loader was rejected.
- `export_workflow_json(format="api")` returns `{"error", "hint"}` instead of
  raising when a node can't be exported.
- rgthree display-only nodes (Label, Bookmark, Fast Groups Bypasser/Muter) are
  skipped by export and validate, as the frontend skips them; any other unknown
  type still blocks.
- A fresh LoRA Manager Randomizer or Pool from `add_node` gets the pack's own
  default config, so it shows and runs like one added in the browser.
- `organize_workflow(layout="nudge")` moves the newer (higher id) node of each
  overlapping pair, so one added node no longer pushes a hand-arranged column.
- Sweep `freeze` drops output nodes that only showed the frozen stage (an LLM
  preview), which re-ran in every cell. Frozen loaders a cell still reads stay.
- The `no-prompt-preview` lint says "writes a prompt", not "the positive
  prompt".

### Added

- Sweep cells carry `data_outputs` (generated text, clipped), so a
  prompt-writer sweep can be judged without `/history`.
- The `minimax_h3_image` floor's `edit_identity` note gives the tested
  reference-identity recipe: H3 edit for the scene, then a FIBO 2.0 Edit Turbo
  FaceDetailer with the source photo as `image_1`.

### Not changed

- `lora-base-mismatch` still ignores filenames; a variant word in a filename
  was not precise enough evidence.
- Nudge does not yet report overlaps that existed before an edit separately.

## 0.25.15 - MOSS face pass floor correction

### Fixed

- The `moss_image` floor's `character_loras` note recommended FaceDetailer passes
  at dpmpp_2m_sde + beta with a face-only prompt. On a frame with a tiara, that
  painted a red smear and white crackle on the face on every seed. The note now
  gives the settings that came out clean in local testing: euler + simple, 28
  steps, a SAM mask (face skin only), and a face prompt that names the
  expression and anything on the face, never facial features.

## 0.25.14 - MOSS v3 session feedback

### Added

- LoRA Manager Randomizer and Pool nodes run headless. Neither saves
  `__lm_widget_ids`, so their saved values are mapped by a known layout
  (Randomizer: `randomizer_config`, `loras`; Pool: `pool_config`) when the value
  types match. `set_widget(..., "loras", [...])` picks a character for a test
  render. With `roll_mode` "fixed" the randomizer runs its `loras` list, the same
  as the browser.
- `inspect_workflow` shows each node's `pos`, `size` and `collapsed` flag, plus
  `group_boxes`, so a hand-made layout can be checked before you place nodes.
- Show Text style nodes with a linked input are marked
  `widgets_from: "last browser run, not this graph"`, because their saved text is
  a stale preview.
- A frozen sweep notes that a `%seed%` filename token comes out empty.
- A `record_learning` shape error shows an example, such as
  `{"notes": {"topic": "text"}}`.

### Fixed

- A headless-only error (a JS-widget input) on a node that no output reaches is
  info, not a block. A Pool feeding a bypassed Randomizer no longer stops a run.
- `lora-base-mismatch` reads the training base from `ss_sd_model_name`,
  `base_model` and `base` when `ss_base_model_version` names no variant. Kohya
  often writes only "moss_image" there. Precision words (bf16, int8, convrot) do
  not count as variants. The finding names the training file, not its urn.
- LoRA Manager `author_text` starts at a sentence boundary with a leading "...",
  and short text is shown whole. Before, it could start mid-sentence.

## 0.25.13 - MOSS character-LoRA session feedback

### Added

- `validate_workflow` warns `lora-base-mismatch` when a LoRA's training base
  (`ss_base_model_version`) names another variant of the model it loads on, such as
  a Base-trained character LoRA on MOSS SFT (the cause of soft, cartoony faces in
  the session). It follows LoRA Manager loaders, stackers and randomizer picks to
  the model file. No metadata, or no variant word on either side, says nothing.
- `list_models(metadata_for=)` on a LoRA adds a `lora_manager` block when LoRA
  Manager is installed: Civitai base model, trigger words, usage tips and the
  author's description (as `author_text`, labelled third-party data), led by any "recommended" settings.
- `organize_workflow(layout="nudge")` moves only overlapping nodes, each by the
  shorter of a move right or down that lands clear, and leaves the rest of a
  hand-made layout alone. The overlap lint points at it.
- Lints: `detailer-cycles` (an Impact detailer with cycle > 1 repeats the whole
  pass and smooths the result), `forecast-never-runs` (a Spectrum-style patch whose
  warmup + tail steps cover all the sampler's steps), `title-model-mismatch` (a
  title names a precision, int8 or bf16, that the loaded file does not).
- Sweeps with `seeds` report `seeded`: each node.widget a seed reached in a node
  that runs, or why none did (after a `freeze`, a filename's `%seed%` saves empty).
- `moss_image` floor notes: character LoRAs are Base-trained (run character and
  face passes on Base at CFG 3), and turbo LoRAs at CFG 1 wash a character out;
  the SFT 4-step distill settings for the scene pass.

### Fixed

- `set_widget` on a LoRA Manager `text` notes LoRAs the text names whose `loras`
  entry is `active: false`. LoRA Manager loads from that list only, so they
  silently did not load.
- The overlap resolver reads a collapsed node's title pill, as the overlap lint
  does, instead of its expanded size.

## 0.25.12 - repo audit fixes

### Fixed

- `import_workflow(file_path=)`, `set_widget`'s `file_path` and `upload_image(image_path=)`
  refuse a relative path with a clear error. It resolved against the server's working
  directory (often a system folder), not the caller's, and failed as "not found".
- `import_workflow(file_path=)` on a file that is not UTF-8 returns an error instead
  of raising.
- A `/prompt` 400 answer that is not JSON (a proxy, an old build) is reported as a
  validation error instead of crashing the run.
- `get_run_status` URL-quotes the prompt id it puts in the `/history` path.

## 0.25.11 - photo-angles session feedback

### Fixed

- A LoadImage value with a subfolder (`abtest/x.jpg`, what `upload_image(subfolder=)`
  tells you to use) was rejected by `edit_workflow`, `validate_workflow` and every
  sweep cell as "not an available option". ComfyUI runs it: LoadImage's own
  validation skips the combo list. Subfolder paths are now accepted on any upload
  combo; `..` and absolute paths are still rejected.
- `search_nodes` with several words also returns nodes that match only some of them,
  after the exact-phrase hits, and lists core nodes ahead of pack nodes at equal
  rank. "face crop" now reaches the core MediaPipeFaceLandmarker and CropByBBoxes.

### Added

- `run_workflow(sweep={axes: {name: [{label, ops}]}})` runs every combination of
  the axes' levels, so a 3-subject x 3-shot sweep no longer repeats each subject's
  ops three times. The 24-run cap applies to the product.
- `dead-end-node` lint: a node with wired inputs whose outputs go nowhere (an unwired
  LoRA) never runs.
- `import_workflow` on an API document lists input keys the node schema lacks as
  `unknown_inputs`. ComfyUI ignores them silently.
- `sensenova_u16` family floor (SenseNova U1.6, promoted from a learned overlay).
- A technique note for the core face-crop chain (the landmarker loader is empty
  until a model is in models/detection; CropByBBoxes padding is fixed pixels).

### Changed

- `minimax_h3_image`: text-to-image starts at 20 MP (16 MP showed artifacts that
  20 MP did not) and the native ceiling rises from 20 to 40 MP. New notes size edits
  separately (the conditioning node is tuned for a 2048x2048 area) and record that
  edits drift identity (ArcFace likeness 0.57-0.63 vs FIBO 2.0 0.80).
- `fibo2`: Edit Turbo notes for reference-identity shots (4 MP + ScaleROPE 0.5 beats
  ~1 MP, a size that keeps the reference aspect with core nodes, sampler results, the
  optional face-crop reference, framing).

### Not changed

- The FIBO 2.0 turbo sampling block already exists as the `turbo` variant, matched on
  the UNet filename; the report read the base block.
- `organize_workflow`'s Inputs note keeps its generic knob text.
- Face-likeness scoring, sweeps above 24 runs and background sweeps are written up
  under docs/ARCHITECTURE.md -> "Remaining TODOs".

## 0.25.10 - repo audit fixes

### Fixed

- `export_workflow_json(path=...)` was annotated read-only (and listed in
  docs/PERMISSIONS.md as safe to auto-approve) yet wrote to any path and replaced
  an existing file. It is now annotated as a local write, refuses a relative path
  (the server's working directory is not the agent's), and replaces an existing
  file only with the new `overwrite=True`. Remove it from any allowlist you copied.
- One unreadable learned-overlay YAML file (an interrupted `record_learning`
  write, a bad hand edit) crashed family detection, so lint, organize, run and save
  failed for every workflow. Unreadable files are now skipped with a stderr line,
  `record_learning` writes atomically (temp file + rename), and it refuses to
  overwrite a broken file for that family instead of discarding its contents.
- `save_workflow(name="x.json")` on a taken name saved as `x.json (draftsman).json`;
  the `.json` suffix is stripped first. An empty name is refused with an error.
- Output relocation never overwrites after 9999 numbered collisions (a random
  suffix is used instead of the original name).

### Changed

- Sweep contact/crop sheets in the default `sessions/sweeps` folder older than 30
  days are deleted when the next sweep starts. A caller's `save_dir` is never pruned.
- The progress websocket logs one line per outage instead of one every 2 seconds
  while ComfyUI is down.
- Output relocation helpers moved from `server.py` to `outputs.py`;
  `ComfyClient.save_userdata_workflow` uses the same path check as reads.
- Removed the unused `Session.list`, `Session.set_title` and `Session._peek_title`.

## 0.25.9 - MOSS session feedback

### Fixed

- Saved TextGenerate nodes (and any dynamic-combo child named `seed`) carried an
  extra control_after_generate value after `sampling_mode.seed`, so the browser
  read every later widget one place off (`thinking` got the control value, `mtp`
  got True). The frontend gives a nested seed no control widget, as its bundled
  blueprints show; the name heuristic now applies to top-level inputs only. Runs
  were unaffected (the API path used the same wrong map consistently). A file saved
  by 0.25.8 or earlier with this shape needs the extra value removed by hand.
- A file saved before a node gained a REQUIRED widget (MoGeInference
  `refine_steps`, CurveEditor `curve`) ran in the browser but was rejected by
  ComfyUI (`required_input_missing`) when draftsman submitted it: the browser fills
  the missing widget's default and draftsman sent nothing. Draftsman now fills it
  too. Optional widgets stay omitted.
- CustomCombo's INDEX output was always 0 in draftsman runs: the browser sends a
  hidden `index` widget (the choice's position among the options) that draftsman
  never sent. A Bernini-R blueprint picking option 7 got 0.
- A bypassed node feeding an OPTIONAL input (a bypassed LoadImage on TextGenerate's
  `images.image1`) raised a blocking `dead-input-source` error, so run and save
  needed `allow_invalid`. The input is just left empty and the run succeeds; it is
  a warning now. Required inputs keep the error.
- Family detection ignored the CLIP loader: a MOSS graph whose UNet filename matches
  no pattern now detects from `CLIPLoader type=moss_image` (last resort, after
  filenames), so organize writes the family's notes. Opt-in per family through the
  new `detect.clip_types` list, since many CLIP types (flux2, qwen_image, wan) are
  shared across families; only `moss_image` declares one.
- `get_node_info` listed model files from a cached object_info: files added or
  deleted since the first call were missing or still shown. It now re-fetches just
  the requested classes (`/object_info/<class>`) and patches the cache.

### Tests

- Integration test against the instance's bundled blueprints (`/global_subgraphs`):
  every control_after_generate slot draftsman maps must hold a control word in the
  frontend-saved file. It catches saved-layout drift that API runs cannot.

### Added

- `set_widget` (and `set_widget_in_definition`) take `file_path` in place of
  `value`: the widget gets that local text file's contents (a long system prompt),
  no export/script/re-import round trip.
- `text-only-encoder-generate` lint: a TextGenerate node fed by a file whose name
  marks it encoder-only (`_te_`, `text_encoder`, `encoder_only`, not `full`) is
  flagged, since it fails only at run time. Filename-based: the server cannot read
  tensor names.

## 0.25.8 - Pipeline staging

### Fixed

- `organize_workflow` (pipeline layout) put an LLM prompt node, its switch and the
  prompt string nodes in Output when the final prompt also fed a metadata node: a
  PreviewAny passing the prompt on to the encoder was skipped as a consumer. A
  display node that passes its text on counts now.
- An unwired aspect-ratio or resolution selector (INT/FLOAT outputs only) landed in
  Conditioning beside the node it feeds; it goes in Inputs with the primitives.

## 0.25.7 - H3-Image session feedback

### Fixed

- Sweeps marked runs `sampling_cached` (and labelled them "cached" on the contact
  sheet) when they rendered: a cached KSamplerSelect or SamplerLCM, which only build
  a sampler object, counted as cached sampling. Only nodes that sample count now.
- `run_workflow(sweep=..., allow_invalid=True)` still refused variants with
  validation errors.
- `layout="panel"` put model loaders, LLM nodes (their seed) and a locked scheduler
  in Controls, and core primitives (prompt, float, boolean), the resolution selector
  and RandomNoise in Pipeline.
- Knob tables listed steps, scheduler and denoise on a family that pins them
  (H3-Image: 6 steps, simple) and left out primitive values, `aspect_ratio`,
  `megapixels` and `noise_seed`. Pinned knobs are now named as fixed in the note.
- The LCM/Lightning note ("burnt output if copied from non-distilled workflows") is
  skipped when the family itself only runs at CFG 1.
- `list_models(metadata_for=...)` said "file not found" for a bare filename that
  lives in a subfolder; it resolves the name (and lists the matches if several).
- The muted-source error said "missing input"; it now says the input points at a
  node dropped from the prompt (a dangling link, ComfyUI KeyError).
- `edit_workflow` reported only the first malformed op; every malformed op is now in
  one error, and `name`/`from_slot` are accepted for `input`/`from_output`.

### Added

- Family `banding: {grain_period_px, grain_max}` calibration: a sweep reports a
  stripe on the family's VAE grain period as `banding_grain`, not banding.
  `minimax_h3_image` sets 16 px.
- The sweep crop guide comes back on every sweep, with the requested crops drawn on
  it as numbered red boxes.
- `empty-group` and `group-overlap` lint; `add_group`/`set_group` batches return
  them as `group_warnings`.
- `metadata-prompt-uncaptured` lint: SaveImageWithMetaDataUniversal with no
  CLIPTextEncode-style encoder and nothing on `extra_metadata` suggests a
  CreateExtraMetaDataUniversal node with the prompt.
- `minimax_h3_image` floor: locally tested settings (SamplerLCM 1.1 -> 0.9 first,
  euler_ancestral s_noise 0.9 second, plain euler blotchy), 20 MP notes and the
  16 MP ResolutionSelector workaround, and LoRA guidance.

### Not changed

- EA_LMStudio still runs on every changed prompt even when a switch skips it: it is
  an output node, and bypass or mute leave a hole. The fix belongs in that pack.

## 0.25.6 - session feedback, Comfy-Org families

### Fixed

- `set_widget` and `replace_in_widget` on a subgraph instance fail and name the
  `set_widget_in_definition` call that works (definition id, inner node, input).
  Before, a by-name write raised "unknown node class", replace_in_widget said
  "holds NoneType" (also inside sweeps), and a raw `index` write that lined up with
  no proxied widget reported success while flatten ignored it. A raw index write
  onto a live `proxyWidgets` entry still lands.
- A missing LoRA no longer gets a "closest installed option": a name-alike can
  change style or content entirely (a style LoRA was offered an NSFW one). validate
  suggests bypassing the loader or picking one from `list_models`, and the edit-time
  error says the same.
- MiniMax H3 Image files detected as the H3 video family, and FLUX.2 Dev/Klein
  files as FLUX.1, so both got the wrong encoders, VAEs and settings.

### Added

- Family floors for Comfy-Org repackaged models: `minimax_h3_image`, `flux2` (Dev,
  Klein, Klein Base), `z_image` (Base, Turbo), `ideogram4`, `mage_flow`,
  `boogu_image`, `hidream` (I1 Full/Dev/Fast, E1, E1.1), `hidream_o1`, `lens`,
  `longcat_image`, `ernie_image`, `pixeldit`, `ovis_image`, `newbie_image`,
  `omnigen2`, `ming_image`, `joyai_image`, `hunyuan_video` (v1, 1.5) and
  `bernini_r`. Each carries components, loader wiring and Comfy's template
  defaults (H3 Image and Z-Image also the upstream card's recommendations); none
  were rendered locally.

### Not changed

- Audio, 3D, depth, segmentation, upscaler and text-encoder repos got no floor:
  family guidance targets image and video samplers.
- Hunyuan Image 2.1, Cosmos Predict2 and UltraTex got none: no Comfy template to
  take defaults from.

## 0.25.5 - session feedback

### Fixed

- A sweep's `always_rerun` no longer blames a node when the cell ran after other
  jobs (`shared_queue`); those are listed apart as `rerun_after_other_jobs`, since
  another job evicting the cache is the likely cause.
- `edit_workflow` is all or nothing: a failing op changes nothing, so resending the
  fixed batch no longer duplicates the ops before it or loses their refs.
- `sampling_s` counts FaceDetailer and other detailer passes; a step counter that
  restarts starts a new pass.
- Seed rolls stay at or under 2**50, the browser's randomize cap; larger seeds
  rounded when the workflow was opened in ComfyUI.
- organize moves filename and detailer-prompt string nodes out of Prompt Building
  to the stage they feed, and wraps a tall band into a near-square block (a
  28-node band was one 11,700 px column).
- Knob tables name each row's node when several nodes contribute, and skip a
  glossary name holding a non-number (an IdentityForge `height` set to Random).
- `foreign_notes_parked` comes with `parked_notes`, naming each note and where it
  went.
- Each `run_and_wait` uses its own websocket client id, so a socket closing as the
  next run starts can no longer drop that run's progress events.

### Added

- `sweep.freeze=<node id>` renders up to that node once and feeds its image to every
  cell, so a random or LLM prompt stage stays fixed; a `reference` with
  `always_rerun` nodes and no freeze gets `reference_warning`.
- Each sweep run reports `node_s`, its slowest nodes from websocket timings.
- `copy_nodes` edit op: clone nodes from another session workflow with the links
  among them; inputs fed from outside the copy are listed as unwired.
- organize puts nodes no output depends on in an "Unconnected" band, and
  `layout="panel"` groups the knobs into one Controls band apart from the pipeline.
- Headless errors for a pack node (Lora Randomizer/Pool) whose output only feeds
  optional inputs suggest bypassing it with `set_mode` 4.

### Not changed

- Re-importing a workflow still makes a new `workflow_id`; editing the session copy
  and saving with `overwrite=True` keeps one id.

## 0.25.4 - session feedback

### Fixed

- `add_node` accepts `text` and `loras` on a LoRA Manager Lora Loader or Stacker
  (it rejected them with "no widget 'text'" though `set_widget` worked after).
- A new LoRA Manager Lora Loader gets its `clip` and `lora_stack` sockets, and a
  Stacker its `lora_stack`, the ones LM's JS adds on creation; `connect` restores
  them on an older save that lacks them, so no `force` or "frontend-created" note.
- `add_group` and imported groups without an id take the highest id + 1, so a new
  group no longer reuses an imported group's id.
- `get_node_info` with `input:substr` naming a connection (`bbox_detector`) or a
  non-dropdown widget says the filter matched nothing and that other dropdowns
  keep the default cap, instead of falling back silently.
- `inspect_workflow` returns full note text under `notes` (16000 chars total); the
  per-edit summary still clips it.
- Sweep crop sheets include the reference image, cropped at render scale.

### Added

- `run_workflow(roll_seeds=True)` lists each value it changed under `rolled`
  ("#12 unet_name: 'a' -> 'b'"), so a dropdown left on increment is visible.
- A sweep reports `always_rerun`: nodes that ran again with unchanged inputs while
  everything feeding them was cached (LLM, API, random pickers), with how to freeze
  their output.

## 0.25.3 - session feedback

### Fixed

- `add_node` accepts the bare `control_after_generate` (the PrimitiveNode name) for a
  node with one seed control, as `set_widget` already did, instead of failing the batch.
- `get_node_info` with an `input:substr` filter no longer blanks the dropdowns of a
  batched node that lacks that input; they show their normal capped list.
- `organize_workflow` no longer counts an unchanged prompt title as retitled, so a
  second run reports `nodes_retitled: 0`.
- Integration tests skip when the test instance has no checkpoint, and fall back to
  any checkpoint when none is SDXL (the MCP flow test still needs SDXL and skips).

### Added

- A run that fails with an `AttributeError` on a model object returns a hint to check
  the node pack's supported models and record an `avoid_nodes` entry.

### Not changed

- The `mcp>=2.3,<3` floor is already the newest release, which is past every
  published advisory for the Python SDK.

## 0.25.2 - dependency updates

### Changed

- Locked dependency versions updated: Pillow 13.0.0, cryptography 50.0.2, PyJWT
  2.15.1, certifi 2026.10.23 (replaces Dependabot PR #12, which was based on 0.25.0).
  No code changes; the `pillow>=10.0` requirement is unchanged.

## 0.25.1 - widget drift and resolution sweeps

### Fixed

- validate flags `widget-type-mismatch` when a saved value is the wrong type for its
  widget (an integer in a boolean, text in a float, a number in a combo), naming a
  likely position shift when the node's widget count also changed. Castable values
  warn; values ComfyUI can't cast block a headless run, not a save.
- A core-typed socket (MODEL, LATENT, ...) that a pack added after the workflow was
  saved is reported as unconnected instead of being read as a JS widget, which shifted
  every value after it by one.
- `model-sampling-size-mismatch` covers every size-tuned model patch (JigsawHiRes,
  Krea2ModelSampling, not only ModelSamplingFlux), compares each patch with the latent
  its own sampler renders (a hi-res pass no longer compares against the first canvas),
  and names a size typed in latent units.

### Added

- `import_workflow` returns `widget_drift`: nodes whose saved values no longer line up
  with the installed schema.
- `set_resolution` edit op (also usable in sweep variants): sets width/height on every
  latent and size-tuned model patch at once, setting a feeding primitive or
  disconnecting a computed size.

## 0.25.0 - FIBO sweep feedback, new model families

### Fixed

- A freshly added LoRA Manager loader runs headlessly: `add_node` writes the pack's
  saved widget layout, and setting `text` rebuilds the `loras` list it executes from
  (setting `loras` adds the missing `<lora:...>` tags back to the text). Stale
  `lastAccepted` autocomplete state is dropped.
- Off-step values (ScaleROPE 0.85, denoise 0.999) are accepted at edit time, as
  ComfyUI's `/prompt` only checks min/max; `step-misaligned` is now info, not a warning.
- Show Text style outputs come back as a string, and a JSON answer as JSON with its
  key order kept, instead of a one-item list of escaped text.
- `record_learning` with no `updates` (or no `source`) returns the expected shape and
  an example instead of saving an empty entry. Unknown `detect` keys are named and
  dropped without losing the patterns; sampling-shape errors give a full example.
- Display-only widgets the frontend never saves (ResolutionSelector's `preview`,
  ImageCompare's `compare_view`) no longer count as widget slots, which raised a
  false `widget-count-drift` warning on every saved ResolutionSelector.
- ImageCompare now runs headlessly: its `compare_view` value is sent to `/prompt`
  the way the frontend sends it. ComfyUI rejected the prompt without it.

### Added

- `fibo2` (FIBO 2.0), `flux3_klein` (FLUX 3 Image Klein, Base as a variant),
  `minimax_h3` (MiniMax H3) and `anima` (Anima, Turbo as a variant; the 512-1536 px
  range as its native size) floor families. The `moss_image` floor explains SFT's
  color banding, the sizes it shows at, and the DeBand LoRA fix.
- `above-native-resolution` lint: a family can declare its trained size and a fix
  node (FIBO 2.0: ScaleROPE above ~1 MP, with the scale to use). A fix node left at
  its schema defaults (ScaleROPE at scale 1.0 does nothing) does not count.
- `hidden-troubleshooting` lint: an LLM node writing the positive prompt whose
  `troubleshooting`/`status` output is not shown anywhere.
- Runs and sweep cells report `sampling_s`: step time from websocket progress, without
  model loads. Sweeps flag cells that shared the queue with other jobs (model swaps).
- Sweep cells get a `banding` score: the strongest evenly spaced 10-64 px stripe, in
  color or brightness, against its spectral neighbours. Checked on real renders: plain
  MOSS-Image SFT at 768x1024 scores 12-16 (its vertical color bands), while Base,
  DeBand, LoRA'd SFT and FIBO renders score 1-7. At 8 and up the cell also names the stripe
  (`banding_stripe`, e.g. `vertical 16px`). A sweep without crops returns a
  `crop_guide` image with a 0.1 grid for aiming fractional crops.

### Not changed

- `banding` ignores stripes 8 px apart and closer (every VAE's normal texture peaks
  there), and stripes that wander: MOSS SFT's wide wavy bands at 1536 px and wider
  are judged by eye in a crop.
- FLUX 3 Klein gets no native-resolution lint: its sources state no trained size.
- LLM structured-output key sorting comes from LM Studio, not draftsman; the FIBO
  floor note says to use free JSON with the order given in the system prompt.

## 0.24.0 - MOSS-Image session feedback

### Fixed

- `record_learning` refuses an update whose shape the readers can't handle (a string
  `notes`, a dict `sampler`) and saves nothing; a bad field already in a learned
  file is dropped by `get_guidance` instead of crashing `organize_workflow`.
- Imported LoRA Manager nodes: `set_widget` writes `text`/`loras` by the names in
  `properties.__lm_widget_ids`, validate no longer reports positional drift for them,
  and `run_workflow` sends their values (lists wrapped as `{"__value__": ...}`).
- `no-prompt-preview` accepts core `PreviewAny` as a text display.
- `edit_workflow` refreshes object_info when an op names a model file no cached combo
  lists, so a file downloaded mid-session is not rejected as missing.
- A run or sweep cell whose sampler came from ComfyUI's cache says so
  (`elapsed_note`, `sampling_cached`, label "- cached") instead of a misleading time.

### Added

- `moss_image` floor family, with `avoid_nodes` and a `family-avoid-node` lint:
  ModelSamplingSD3 on MOSS-Image renders noise.
- `set_widget` accepts `control_after_generate` as an alias for the node's single
  `*__control_after_generate` slot; the error lists the control slots it has.
- Sweep crops take 0-1 fractions as well as pixels, and each crop box gets its own
  square-ish sheet (`crop_sheets`, a list, replaces `crop_sheet`).

### Changed

- Organize titles and notes are plain text (no emoji). Older emoji titles are still
  recognized as generated and refreshed.
- The inputs note names the node that sets the image size when the canvas's width or
  height is wired.

### Not changed

- No banding metric: a new image-analysis feature, out of scope for a fix round.
- A freshly added LoRA Manager node still stops loudly; use LoRA Text Loader fed by a
  String node.
- `validate_workflow` already refreshed object_info; the stale list came from
  `edit_workflow`'s cache.

## 0.23.0 - Qwen 2.1 poster session feedback

### Fixed

- `upload_image` refreshes object_info so edit-time LoadImage validation sees new
  files. File-combo errors name `validate_workflow` as the refresh for external additions.
- Partial `edit_workflow` failures say which earlier ops landed and were kept,
  instead of claiming the graph was unchanged.
- `create_workflow(template=...)` reports validation errors (model files or node classes
  the instance lacks), with installed-alternative and subgraph-edit guidance; it does not
  repair templates.

### Added

- Sweeps relocate each successful run's outputs into an explicit `save_dir`,
  returning per-run `saved_paths` and any `save_errors`.
- Sweep and run responses explain that LoadImage accepts `name.png [output]`
  directly to reuse a render without uploading it.
- Advisory `model-sampling-size-mismatch` lint for active ModelSamplingFlux nodes
  whose literal resolution differs from an unambiguous latent canvas.

### Not changed

- Sweeps already refresh object_info before variant edits; a regression test guards it.
- Unset `COMFYUI_MOUNT_DIR` is user configuration, correctly reported by `check_setup`.
- No `upload_image(from_output=...)`: LoadImage already accepts output refs directly.
- Optional references already use `set_mode` with mode 4 or `disconnect`.
- No OCR/legibility lint: it needs a heavy new dependency and is model-specific.
- Qwen 2.1 poster guidance stays in the local learned overlay, not the floor YAML.

## 0.22.0 - LoRA Manager build feedback

From two live sessions on a hand-arranged Krea2 workflow with LoRA Manager nodes.

### Fixed

- `add_node` gives an input whose custom type no installed node outputs (a pack JS
  widget such as LoRA Manager's `LORAS` / `AUTOCOMPLETE_TEXT_LORAS`) the widget-backed
  slot the editor saves, instead of a bare socket. Such nodes no longer need
  `allow_invalid` to save.
- `lint` no longer repeats validate's `js-widget-input` as `unconnected-input`.
- `import_workflow` re-points a link whose `target_slot` disagrees with the input that
  claims it (left behind when a hand edit removes an input), and lists each repair
  under `link_repairs`. Before, the link was kept but every reader skipped it.
- The overlap lint measures a collapsed node by its title pill, not its expanded size.

### Added

- `edit_workflow` ops: `disconnect {node_id, input}`, `set_color {node_id, color,
  bgcolor?}`, and `bounding` on `set_group`.
- A STRING -> COMBO type mismatch names the instance's string-to-combo bridge nodes.
- `organize_workflow` reports the user's own groups it replaced (`groups_replaced`).
- `validate_workflow` says when its only errors are headless (save needs no
  `allow_invalid`).

### Changed

- Server instructions and the `save_workflow` / `organize_workflow` descriptions: organize
  graphs you built; keep a user's hand-arranged layout.

### Not changed

- No "keep my groups" mode in `organize_workflow`: the relayout moves every node, so old
  group boxes can't survive it. On a hand-arranged graph, skip organize instead.
- The report that a force-created `lora_stack` socket saved without a type did not
  reproduce: the saved file has `"type": "LORA_STACK"` (connect types it from the
  origin output).

## 0.21.0 - MCP 2.x

The server now runs on the MCP Python SDK 2.x. The 1.x line is maintenance-only, and
clients are moving to the 2026-07-28 protocol, which only 2.x speaks.

### Changed

- Requires `mcp>=2.3,<3` (was `<2`). `MCPServer` replaces `FastMCP`; the tool
  surface, tool names, arguments and results are unchanged.
- The server reports its own version in the MCP handshake.

### Behavior changes

- **Minimum pydantic is now 2.12** (mcp 2.x requires it).
- **Confirmation dialogs on the 2026-07-28 protocol** (paid API nodes, clearing
  someone else's queued job, overwriting a saved workflow) fall back to the existing
  ask-in-chat path: the tool returns `*_confirmation_required` and the explicit
  confirm flag proceeds. On that protocol the SDK has no back-channel for a
  mid-call dialog. Clients on the older handshake still get the dialog.

### Not changed

- The native 2026 elicitation flow (resolver-based `InputRequiredResult`) is not
  adopted yet; see `docs/ARCHITECTURE.md` → Remaining TODOs.

## 0.20.0 - widget mapping, organize and learning fixes

From a live Krea2 build session that logged ten problems. Each was reproduced on the
real deliverable and surveyed across the user's saved workflows; seven were bugs.

### Fixed

- **Packs whose JS adds or reorders widgets were read wrong, silently.** Widget values
  map to names by schema position, so a header widget's null hole (Identity Forge) or a
  reordered widget (older LoRA Manager toggles, easy promptLine, ...) shifted every
  name onto the wrong value: `validate` reported nulls and bad combos that were not
  there, and `to_api` emitted them. When a node saved more values than its schema has
  slots AND a real slot then holds an impossible value (a null on a custom node, a
  value outside a non-file combo, a wrong primitive type), `validate` now reports ONE
  `widget-layout-unmapped` error for the node and skips its per-widget checks.
- **A by-name `set_widget` dropped a pack's saved state.** The rebuild kept only the
  schema's slots, so values past them (pack frontend state, button placeholders) were
  lost. They are now carried over, and a by-name set on an unmapped node is refused
  with the index form to use instead.
- **rgthree Seed and kin raised a false `null-widget-value`** on the synthetic
  control slot that their buttons' nulls landed in. Synthetic slots are skipped.
- **`organize_workflow` staged pack nodes wrong.** Prompt builders filed under a
  `conditioning/` category but outputting only STRING (Identity Forge) now go to
  Prompt Building; a node outputting CONDITIONING goes to Conditioning; a node the
  schema says nothing about (LoRA pool/randomizer/combiner configs, SAM and detector
  loaders, resolution pickers) takes the stage of the nodes it feeds instead of
  defaulting to Sampling.
- **Organize overlapped tall pack nodes.** Layout replaced each node's saved size with
  an estimate (a LoRA Manager loader: 124 px estimated, 760 px rendered). The estimate
  is now a minimum, as in the editor.
- **Green "knob" highlights.** No longer painted: nodes that feed nothing (including a
  text box flagged `output_node` for its preview), a canvas node whose size is wired,
  and a negative prompt whose samplers all run at a hand-set CFG <= 1 (now titled
  "🚫 Negative (no effect at CFG 1)"). Now painted: model and LoRA pickers (not
  MODEL->MODEL tuning patches without a model file) and prompt builders with an
  unwired choice or prompt-text widget.
- **The sampling note warned "outside the base reference" using the refiner's steps.**
  The base pass (denoise 1, or none) now supplies steps/cfg.
- **`record_learning` silently replaced an earlier lesson** when a new note reused the
  key. Overwritten values are now kept under `superseded:` in the learned file (never
  served as guidance), and the result lists `replaced` keys with a hint to merge.

### Changed

- `edit_workflow` `set_widget` takes `index` (raw `widgets_values` position) in place
  of `input`, for pack JS widgets the name mapping cannot see (LoRA Manager `loras`).
  It is written as given: no value check, no rebuild.
- `save_workflow` saves despite errors marked `headless: true`
  (`js-widget-input`, `widget-layout-unmapped`): those break only a raw-API run, and
  the saved file works in the editor. Its note says `run_workflow` will refuse the
  graph; `run_workflow` still blocks on them.
- `widget-count-drift` for MORE saved values than schema slots, when they map
  plausibly, is `info` instead of a "parameters changed" warning, which fired on most
  healthy display and pack nodes.
- krea2 floor: one generic line on A/B-testing third-party VAE fine-tunes at 1:1.

### Behavior changes

- `save_workflow` no longer refuses a graph whose only errors are headless ones.
- New finding code `widget-layout-unmapped` (error, `headless: true`).
- `set_widget` by name on an unmapped node now raises instead of writing a
  misplaced value.
- Surplus-value `widget-count-drift` is `info`.

### Not changed

- Sweep face/region crops located automatically: needs a detector, a new dependency.
  `crops` takes explicit boxes. The 24-run cap stays; split larger grids. Swapping the
  UNet or VAE per variant already works with `set_widget` ops.
- No lint for long output filenames: the cap is pack-specific and the name is token
  expansion done at run time.
- No realignment of misaligned packs: a survey found no hole-skipping rule that
  recovers the reordered ones, so draftsman reports the node instead of guessing.

## 0.19.0 - live-use feedback fixes

From an identity A/B session that logged three bugs and five token/usability problems.

### Fixed

- **`create_workflow` published `required: ["title"]` with no `title` property.** The
  schema-title stripper deleted every key named `title`, including a parameter of that
  name (`import_workflow` lost its `title` too). It now only drops schema annotations;
  a test asserts no tool requires a property it does not publish.
- **`run_workflow(sweep, return_preview=False)` still inlined the sheets.** It now
  returns the paths only.
- **Workflows were lost when the server restarted** (a resumed conversation reported
  "no workflow with id"). They were written to disk only on a seed roll or save. Create,
  import, edit (including the ops that landed before a failure), organize and port now
  write through, best-effort (a read-only session dir never fails the edit).
- **A learned sampler/scheduler contradicted the floor's** in `get_model_guidance`
  (`sampler: er_sde` next to `samplers: [euler]`). The learned pick is now folded to
  the front of the plural list, so there is one field. `port_workflow` reads that list,
  so it now honors the learned pick, falling back to the first one the instance offers.

### Changed

- Sweep contact sheet: cells fit each image's real shape (no square padding), a
  single-seed sweep wraps into a square-ish grid instead of one tall column, and the
  thumbnail size is chosen to fit the inline cap. New `sweep.reference` (`"file
  [input]"`, the form LoadImage accepts) becomes the first cell; a bad one is
  reported as `reference_error` and the sweep still runs.
- Each sweep run lists its `files` (`"sub/name.png [output]"`, usable as a LoadImage
  value), so no `get_run_status` per run.
- `edit_workflow`: a `connect` no longer echoes both endpoints in `changed` (the
  `applied` line already names the link). `add_node` takes an optional `ref` that later
  ops in the same batch can use as a node id (also in sweep variants).
- `get_model_guidance` reports only the newest `learned_sources` entry (source clipped
  to 200 chars) plus `learned_sources_total`; the full history stays in the learned YAML.
- Tool docstrings trimmed to pay for the above; the surface ceiling is unchanged.

### Not changed

- Old session files are not pruned. Add it if the session dir becomes a problem.
- `remove_node` on a missing id still reports success (pre-existing, found while testing).

## 0.18.0 — sweep mode

### Added

- **`run_workflow(sweep={variants, seeds, crops})`** replaces the external A/B scripts.
  Each variant is `{label, ops}` (the same ops as `edit_workflow`, applied to a *copy*;
  the session workflow is never touched) and each is run for every seed, one after
  another. The result is a per-run table (`label`, `seed`, `status`, `elapsed_s`,
  `prompt_id`), a labelled **contact sheet** (rows = variants, columns = seeds), and,
  when `crops=[[x0,y0,x1,y1], ...]` is given, a **crop sheet** cut from the full-res
  output at 1:1 (never scaled) — whole-frame thumbnails are what let shiny turbo faces
  through. Both sheets are also written to `save_dir` (or `<session dir>/sweeps/`); the
  crop sheet is returned inline only when it fits 1568 px, otherwise a `crop_hint`.
  Limits: at most 24 runs, 4 crops of at most 512 px per side, `wait=True`, one fixed
  one-hour wall-clock budget (later runs report `skipped`), and a timeout stops the
  sweep rather than queuing behind a job that is still running. A variant whose ops or
  validation fail is reported `invalid` and not queued. The partner-node spend gate
  runs once, states the run count, and `confirm_spend` covers the whole sweep.

### Changed

- `edit_workflow`'s op loop is now `_apply_ops`, shared with the sweep (behavior
  unchanged).

## 0.17.0 — Round 27: Qwen Image 2.1, frontend-exact bypass, honest organize

From a live Qwen Image 2.1 build (~150 A/B renders through draftsman).

### Fixed

- **Qwen Image 2.1 is its own family** (`qwen_image21` in the floor). It was detected
  as Qwen-Image 1.x and got confidently wrong notes (native res, encoder, "tuned for
  … leave these alone"). Carries the verified download sources, the CFG-free official
  path, the resolution-dependent shift, and the reference-edit topology. The turbo
  LoRA entry is recorded as tested and *not recommended*.
- **`to_api` bypass routing now mirrors the frontend exactly**
  (`ExecutableNodeDTO._getBypassSlotIndex`): the same-index input first, then the
  first input whose type equals what the consumer wants, then the first compatible
  one; and if the chosen input is unlinked the consumer's input is dropped — it never
  falls through to another linked input. Draftsman's own run and the browser's queue
  used to differ for the same saved graph.
- **`organize_workflow` on a non-trivial graph.** Core primitives go to Inputs;
  MODEL→MODEL patches (ModelSamplingFlux, FreSca, APG) go to Models with the loaders
  they continue; `ComfySwitchNode` follows its leftmost consumer; an IMAGE→IMAGE node
  upstream of the sampler (an i2i reference scaler) joins its source's stage instead
  of Post-Processing; stages wrap into rows at 900 px, so a 35-node graph is no
  longer a 7,000 px strip.
- **Sampling notes no longer contradict the graph.** The "Tuned for X: <current
  values> — leave these alone" line is gone; the family numbers are labelled
  "Family reference", and are omitted (with a note) when the graph's steps/CFG sit
  outside the family range, e.g. behind an acceleration LoRA.
- **`no-prompt-preview` false positive.** Only nodes that output CONDITIONING are
  checked, so an LLM node with a `prompt` input is no longer mistaken for an encoder.
  `save_workflow` recommends `organize_workflow` only for `no-groups` / `no-notes` /
  `overlap` lint, and says it re-lays out the whole canvas.
- **LoadImage annotated paths** (`sub/file.png [output]`, also `[input]`/`[temp]`)
  are accepted on upload combos instead of failing as `invalid-combo-value`.
- `_confirm` (overwrite / spend / queue-clear gates) no longer calls `elicit` when the
  client did not advertise the capability, and a dismissed dialog is reported as
  `*_not_confirmed` (ask in chat), not as a user decline. `DRAFTSMAN_ELICITATION=off`
  forces the ask-in-chat path.

### Added

- Lint `output-behind-lazy-input`: an output node wired straight into a lazy input
  (a switch branch) runs on every queue regardless of the switch.
- `get_model_guidance(model_filename=…)` alone detects the family.
- `elapsed_s` on `run_workflow` / `get_run_status` results.
- `get_run_status(prompt_id, full_output=<node_id>)`: one node's text unclipped
  (≤ 50,000 chars).
- `edit_workflow` op `replace_in_widget {node_id, input, old, new}` — `old` must match
  exactly once.
- `get_node_info(choices_filter="input:substr")` filters one combo.

### Behavior change

- `record_learning` returns `{saved, updated}` (dotted keys, ≤ 20) instead of the whole
  merged guidance.
- `edit_workflow`'s `applied` echo clips long `set_widget` values at 120 chars.
- Sampling-note wording (above) and `no-prompt-preview` scope (above).

### Not changed

- **Acceleration variants are still matched on the UNet filename only**, not on
  `lora_name`. The out-of-range guard covers the misleading-numbers failure without
  reopening the LoRA-hijacks-family bug.
- **No per-family APG/FreSca scaling field** in the knowledge schema; it lives in the
  Qwen 2.1 note text until a second family needs it.
- Bypass routing uses the *stored* socket order; draftsman-materialized sockets were
  not reordered to schema position.
- Out of scope (not draftsman): an LLM node returning repeated special tokens while
  reporting success; ComfyUI core's `ComfySoftSwitchNode` is commented out of 0.37.0.

## 0.16.0 — Round 26: validation fixes, local file import/export

Triaged 11 reported items against the real code; 8 were confirmed and fixed,
3 deferred as open TODOs in `docs/ARCHITECTURE.md` (`refresh_node` schema
invalidation, `diff_workflow`, the MCP 2.x port).

### Fixed

- **A string-serialized UI dict (`properties`/`flags`/`extra`/`config` saved
  as `"{}"` instead of `{}`) crashed `organize_workflow`** with `'str' object
  has no attribute 'get'`. `Workflow.from_ui` now coerces these fields through
  a new `_as_dict` helper: parses a JSON string back to a dict, falls back to
  `{}` on anything else. A bare `value or {}` wasn't enough — a non-empty
  string is truthy, so the stray `str` sailed through untouched.
- `run_and_wait` raised `TimeoutError` on a `wait=True` timeout, losing the
  `prompt_id` of a job that was still running on the ComfyUI side. Now caught
  and returned as `{status: "timeout", prompt_id, hint}` pointing at
  `get_run_status`.
- `combo-value-unlisted` demoted `warning` → `info`: a value a custom node's
  own client populates outside the schema's static choice list is normal, not
  a caller mistake.

### Added

- `export_workflow_json(path=...)` writes the graph to a local file and
  returns `saved_to` instead of embedding it inline — for large graphs where
  round-tripping the JSON through the response is wasteful.
- `import_workflow(file_path=...)` reads a local `.json` file, alongside the
  existing `workflow_json` (pasted) and `name` (ComfyUI workflow browser)
  sources.
- `node_summary` exposes `input_count`/`widget_count` so a caller can tell a
  dynamic node's declared-vs-visible widget count apart without counting
  `inputs` by hand.

### Behavior change

- **`run_workflow(wait=False, save_dir=...)` now refuses to queue** with
  `{status: "invalid"}` instead of queuing the job and silently ignoring
  `save_dir` (relocation only ever happened after a *finished* render, which a
  background call returns before). Callers relying on the old silent no-op
  must drop `save_dir` from a background call and relocate afterward with
  `save_output(prompt_id=..., dest_dir=...)` once `get_run_status` reports
  success.

## 0.15.1 — fix an unstartable fresh install

0.15.0 could not start when installed from an index. `mcp` 2.0.0 removed
`mcp.server.fastmcp`, which `server.py` imports at module scope, and the
declared pin was `mcp>=1.10` with no ceiling — so a fresh `pip install` /
`uvx` resolved 2.x and raised `ModuleNotFoundError` before the server came up.

Nothing local could see it. Dev and every CI test job install from `uv.lock`,
which pins mcp 1.28.1, so all 729 tests passed on six interpreter/OS legs
against a version the constraint no longer guaranteed.

### Fixed

- **`mcp>=1.10,<2`.** Verified against the index: 1.29.0 imports, 2.0.0 raises.
- **Both wheel checks now import `comfy_draftsman.server`,** not just
  `comfy_draftsman.knowledge`. These two jobs resolve dependencies against the
  *index* rather than the lockfile, making them the only place a bad pin is
  visible — and importing a dependency-free subpackage walked straight past it.
  This is the check that would have caught 0.15.0.
- `test_runtime_dependencies_are_upper_bounded` requires a ceiling on the pins
  whose major version would break a fresh install at module scope, and
  `test_the_wheel_check_imports_the_server_module` keeps the server import wired
  into both workflows.

**Gotcha worth keeping:** a green lockfile-based test suite says nothing about
what a new user resolves. Only an install from the index does.

## 0.15.0 — PyPI pipeline, VRAM fit verdict, partner-node spend gate

Three gaps closed against what a local ComfyUI MCP server is expected to do:
be installable from an index, refuse to let a user sink a render into a GPU
that cannot hold the model, and refuse to spend credits without consent. All
three added while what every request pays for went **down**: the tool surface
is 18,579 chars across 29 tools on every supported Python, against 21,724
before this round (-14.5%, ceiling now 18,800), and the handshake block is unchanged at 885 chars. Two new
parameters between all four features (`run_workflow.confirm_spend`,
`manage_queue.confirm`), both optional.

### Added

- **PyPI release pipeline.** `.github/workflows/release.yml` builds on a `v*`
  tag (or a manual TestPyPI/PyPI dispatch) and publishes over **Trusted
  Publishing** — no API token is stored in the repo. It refuses to publish when
  the tag disagrees with `comfy_draftsman.__version__`, and re-runs CI's
  wheel-data assertion before uploading. `pyproject` moves to Beta and gains
  Documentation/Changelog project URLs. The README keeps the working `git+https`
  install as the documented default and marks the published commands as pending
  the first tag; the one-time account/environment setup is a runbook there.
- **VRAM fit verdict.** `knowledge.fit_verdict()` compares a family's curated
  VRAM floor against the instance's largest GPU. `get_model_guidance` attaches
  a `fit` block and `run_workflow` an advisory `capacity` block — **only when
  the verdict is actionable**. Two verdicts: `insufficient` (installed VRAM
  below the floor) and `tight` (VRAM held by a resident job — with a pointer at
  `manage_queue(action="free")` — or under the recommended figure). Comparison
  is against `vram_total`, never `vram_free`: conflating them produced a wrong
  verdict every time another job was resident. Neither block ever blocks a run.
- **`hardware:` blocks in the family knowledge floor**, for flux, sdxl and wan,
  each with a `source` URL. A 0.5GB slack absorbs drivers reporting 15.99GB for
  a 16GB card. Variant-level overrides work through the existing deep merge.
- **Partner/API spend gate.** `graph/spend.py` detects billable nodes from
  `/object_info`'s `api_node` flag (with a `category` fallback for older
  instances). `run_workflow` gains `confirm_spend` and gates through MCP
  elicitation, degrading to a structured refusal that explains how to proceed
  on clients that cannot elicit. Detection reads the **API prompt**, not the
  editing graph, so it sees exactly what `POST /prompt` will run: subgraphs are
  already flattened (a partner node packaged inside one is caught, not billed
  silently) and muted/bypassed nodes are already gone. The gate runs before
  seeds are rolled, so a refused run never advances the stored workflow.
- **Precise queue-destruction confirmation.** `manage_queue`'s
  interrupt/clear/delete now confirm **only** when the affected prompts were not
  queued by this session, using the attribution draftsman already tracks.
  Cleaning up after itself stays silent, which is what keeps the prompt
  meaningful. `confirm=True` is the escape hatch for clients that cannot elicit
  — without it such a client could never clear a queue holding a foreign job
  again, which would be worse than the behavior the gate replaced.
- **`save_workflow(overwrite=True)` confirmation**, on clients that support it —
  and only once the name proves to be taken, since overwriting a free name
  destroys nothing.
- **`get_instance_info` reports normalized `vram_total_gb` / `vram_free_gb`**
  alongside the raw byte fields.
- **`tests/test_mcp_offline.py`** — the full tool surface driven through the
  real MCP protocol against a respx-mocked ComfyUI. Previously the only
  protocol-level test needed a live instance, so it never ran in CI. It asserts
  the *silences* as well as the outputs, and covers all three elicitation
  branches for both gated tools.
- **A GitHub Release per tag**, with that version's `CHANGELOG.md` section as
  its notes and the built artifacts attached. A tag alone is not a Release, so
  without this "Watch → Releases" would have notified nobody — it is the only
  out-of-band way a user learns a new version exists.
- **`check_setup` reports the running `comfy-draftsman` version** as its first
  line (and `draftsman://capabilities` carries it too). `__version__` previously
  reached no tool response at all, so "which version is this?" was unanswerable
  from inside a session — including in the bug report where it matters most.
  It reports on the unhappy path as well; the version line never fails.
- **README "Updating" section** covering the uvx staleness trap: uv keys a
  `git+https://` dependency on the resolved commit hash and reuses the cached
  environment, so a git-URL config silently runs its first-installed commit
  forever. `uvx comfy-draftsman@latest` re-resolves per start;
  `uv tool install` + `uv tool upgrade` is the offline-friendly shape.
- **A tool-surface budget guard** in `tests/test_round18_tokens.py`: total
  description + input-schema payload ≤ 22,200 chars, handshake ≤ 900, tool count
  exactly 29, and proof the FastMCP-injected `ctx` parameter never reaches the
  wire.

### Changed

- **`get_model_guidance` is now annotated open-world** (`_READ_INSTANCE`): it
  still only reads, but it reaches the network to produce the fit verdict.
  Clients keying auto-approval off `openWorldHint` may re-prompt for it once —
  noted in `docs/PERMISSIONS.md`.
- **`get_model_guidance` no longer returns the raw `hardware` block.** Both
  numbers, the prose and the URL would otherwise ride along on every call while
  being useful only when the verdict is bad; what matters is folded into `fit`.
- **A partner-node graph with no `COMFY_API_KEY` now fails early by name**
  (`missing_api_key`) instead of as an opaque queue-time `Unauthorized`.
- `run_workflow`'s docstring was trimmed to pay for the `confirm_spend` clause,
  keeping the per-tool budget.
- **Docstring indentation no longer ships in tool descriptions.** FastMCP
  publishes `fn.__doc__` raw, and only Python 3.13+ strips a docstring's common
  leading whitespace at compile time — so on 3.11/3.12 (3.11 is this package's
  floor) every description carried its own source indentation, ~650 chars across
  the surface, on every request forever. `inspect.cleandoc` removes it, and as a
  side effect the surface is now byte-identical on every supported interpreter.
  Caught by CI: the ceiling passed on 3.13 and failed on 3.12.
- **Every published input schema is stripped of its auto-generated `title`.**
  Pydantic titles each property with a Title-Cased echo of its own name
  (`workflow_id` -> "Workflow Id") and each argument model with
  "<tool>Arguments" — pure annotation, sitting next to the key it repeats. That
  redundancy was 2,736 chars of the tool surface, re-sent on every request for
  the life of every session whether or not a tool is ever called. Removing it
  cost no capability: `Tool.parameters` is publish-only, and argument validation
  runs off a separate schema (`fn_metadata.arg_model`) that is untouched — a
  test now proves a bad argument is still rejected. The ceiling in
  `test_round18_tokens.py` drops from 22,200 to 18,800 to hold the gain.
- **`release.yml` declares least-privilege permissions at the workflow level**
  (`contents: read`); only `publish` (`id-token: write`) and `github-release`
  (`contents: write`) widen it, each to exactly one scope. Without a top-level
  block, jobs inherit the repository default — read/write on every scope on an
  older repo, handed to third-party actions.
- **`AGENTS.md` no longer tells contributors to run `scripts/check-agents-md.ps1`.**
  The repo has never had a `scripts/` directory and `pwsh` is not on the Linux
  runner; the checker is a machine-local maintainer tool. An instruction naming
  an operation the reader cannot perform costs more than no instruction. Closes
  the open TODO rather than carrying it.
- `tests/fixtures/object_info_trimmed.json` is back to its original one-space
  indent. Re-serializing it at indent 2 to add one node had rewritten all 4,500
  lines, hiding a one-node change inside a 9,000-line diff.

### Not changed (deliberately out of scope)

- **Instance lifecycle** — installing, launching, updating or configuring
  ComfyUI. Needs a `comfy-cli` dependency and is the official server's moat.
- **Node-pack installation.** `resolve_missing_nodes` naming the pack and
  handing the decision to the human stays the right behavior: custom node packs
  execute arbitrary code.
- **Model downloading.** Same reason, plus draftsman never synthesizes a
  download URL — curated `sources` entries only.
- **No capacity or spend text was added to the handshake `instructions`
  block.** Every gate in this round fires before anything irreversible, so each
  teaches reactively through its own response — paid for only by the caller that
  hit it, rather than by every session including the ones that never queue a
  paid render.
- **No new tools.** 29 in, 29 out. A tool costs its full description on every
  request, forever, whether or not anyone calls it.
- **sd15 got no `hardware` block.** No citable floor was found, and it runs
  comfortably on anything ComfyUI itself supports, so the verdict would never
  fire. A guessed number is worse than none.

### Known gaps

- `api_node` detection is unverified against a live instance; the fixture entry
  was written from the documented shape. A real elicitation round-trip in a real
  client, and the TestPyPI dry run, are likewise pending. All three are recorded
  in `docs/ARCHITECTURE.md` → Remaining TODOs.
- `AGENTS.md` instructs contributors to run `scripts/check-agents-md.ps1`, which
  is not in the repo. Flagged rather than silently removed.

## 0.14.1 — Long-render pattern documentation

Docs-only round from rtome's 2026-08-07 report on long-render sessions.

### Documentation

- `run_workflow` docstring now spells out the long-render / paid-partner
  pattern with a poll-loop snippet (`wait=False` + `get_run_status`).
- `get_run_status` docstring notes itself as the polling tool for `wait=False`.
- ARCHITECTURE.md gotchas block gains an entry on what `asyncio.timeout`
  cancels and why there is no auto-convert.
- README "Run & watch" bullet points at the long-render pattern.
## 0.14.0 — Family detection, honest layout, reader-priority organization, knob cards

From a live bug report building a MiniMax H3 R2V+Voice workflow (two real
bugs, two capability gaps; three checks the report doubted turned out to be
correct and are unchanged) plus a separate design review of
`organize_workflow`'s default output.

### Fixed

- **`organize_workflow` inferred the model family from a LoRA's filename.** A
  placeholder LoRA named `LTX23_The_Cook_….safetensors` on a MiniMax H3 graph
  outscored the real diffusion-model reference, so the tool stamped LTX
  Video's CFG guidance onto a graph with no CFG node at all — a prior session
  hit the identical bug with an SDXL LoRA, explaining an old "the notes talk
  about SDXL checkpoints" complaint. `knowledge._model_refs` now tags every
  model-shaped reference `primary` (`ckpt_name`/`unet_name`/…), `aux`
  (LoRA/VAE/CLIP/ControlNet/… — can never name the diffusion model), or
  `other`; detection scores `primary` first and never considers `aux`.
  Variant matching (turbo/lightning/…) uses the same primary-only filenames.
- **`organize_workflow` shipped layouts it had already diagnosed as
  broken.** `apply_staged_layout` never positioned human-authored
  Note/MarkdownNote nodes, so when everything around them moved, they landed
  on top of the new layout — 7 hand-written `MarkdownNote`s in the reported
  session produced 49 overlapping pairs, which the tool's own returned `lint`
  block then reported. `annotate()` is now four explicit phases (layout →
  place notes → resolve overlaps → group bounds from final positions), with
  a new deterministic `layout.resolve_overlaps` sweep and a park-only-if-
  colliding pass for foreign notes. A surviving overlap now produces a loud
  `warning` instead of shipping silently.
- **A note's "Safe ranges" line could render the literal string `None`.**
  The line rendered unconditionally from a family's guidance regardless of
  whether the graph had the knob being described — a learned overlay whose
  `cfg` block is prose-only (no numeric bounds, e.g. H3: "No CFG - guidance-
  distilled") produced `Safe ranges: CFG None-None, steps None-None.`, and
  the same code would assert a CFG range on any guidance-distilled chain
  (`BasicGuider`) that has no `cfg` widget at all. Each range clause now
  requires both a real numeric bound AND the knob's actual presence on the
  graph (`annotate._graph_knobs`); a prose-only note is shown as prose.
- **`force: true` on `connect` could not wire a frontend-only input.** Some
  packs (rgthree's "Any Switch") build inputs in frontend JS, so `/object_info`
  declares none — `connect` raised "has no input" before the `force` check
  ever ran. `force: true` now creates the socket, typed as the origin
  output's own type.
- **A pure text-producing node marked `output_node: true` landed in the
  Output band instead of Prompt Building.** Caught live re-running
  `organize_workflow` on the exact reported MiniMax H3 workflow: EA Nodes'
  `EA_LMStudio` (a vision-LLM prompt enhancer, three STRING outputs)
  declares `output_node: true`, and `classify` trusted that flag
  unconditionally — burying the very prompt-enhancement step this release's
  reader-priority reorganization exists to surface. The `output_node` check
  now also requires the outputs NOT be STRING-only; a genuine terminal
  writer (no output slots, or a non-STRING one) is unaffected.

### Added

- **Layout/group edit ops**: `set_pos`, `add_group`, `set_group`,
  `remove_group` on `edit_workflow`. The reported session's #1 pain point —
  no way to fix layout without `export_workflow_json` → hand-edit in Python
  → re-`import_workflow` — was also, by a wide margin, that session's largest
  single token cost. Groups are addressed by member `node_ids`; bounding is
  computed from their own extents via `Workflow.group_from_nodes`/
  `group_bounding_for`, the same helper `organize_workflow`'s own group
  computation now calls.
- **Reader-priority default organization**: six pipeline-order bands became
  seven ordered by how often a reader actually touches something — Inputs,
  Prompt Building, Models & LoRAs, Conditioning, Sampling, Post-Processing,
  Output. An unwired encoder prompt box (the classic hand-typed box) now
  lands in the leftmost Inputs band instead of a middle "Conditioning" band;
  a multi-step prompt-building pipeline (wildcard bank → concatenator → LLM
  step) stays together in its own band even when its root producer is itself
  unwired, so splitting the pipeline across bands never happens.
- **Knob cards**: every note now renders a markdown table of that band's
  editable knobs — current value, legal range/choices straight from the live
  schema (never invented, capped the same way `get_node_info` caps combo
  lists), and a one-line tradeoff sourced from a small glossary
  (`graph/knobs.py`) or a family's own per-knob guidance when it exists. A
  new `knowledge/techniques.yaml` adds tradeoff notes for well-known
  techniques a per-widget glossary can't explain (EasyCache/TeaCache/
  MagCache step-caching, SageAttention's kernel swap, TorchCompile's
  recompile cost, FreeU, LCM/Lightning/Hyper distillation requirements). A
  knob wired from upstream is shown as `(wired)` with nothing claimed.
- **Curated model-file sources**: `knowledge.matching_sources` surfaces a
  family's curated `{match, what, url}` entries into the Models note's
  "Where to get these files" list — never synthesizes a URL. `flux.yaml`
  (CLIP-L/T5-XXL text encoders, VAE) and `chroma.yaml` (Chroma1-HD checkpoint,
  shared FLUX VAE) seeded with URLs verified reachable before commit.
  `record_learning`'s docstring documents the `sources` key for future
  research to extend.
- **Resolution alignment**: family YAML gained an optional `multiple_of`
  field (the VAE/patchify structural requirement) and a new
  `resolution-not-aligned` lint finding naming the nearest legal value —
  never auto-rewritten, never forced via an injected math node. Seeded only
  where confirmed against a live `/object_info` schema step or a vendor's
  own docs: 8 for sd15/sdxl, 16 for sd35/flux (also confirmed against BFL's
  reference `sampling.py`), 32 for ltx (Lightricks' own docs); chroma got 16
  by strong architectural inference, flagged as such. `lint()`'s new
  `learned_dir` parameter defaults to `None`, which is a deliberate opt-out —
  every existing caller that doesn't thread config through is unaffected
  regardless of what family YAMLs declare.
- The Inputs band note now renders a family's `resolutions` field (list or
  the richer learned-overlay dict form) next to the canvas node — this data
  already existed but was never rendered into any note.

### Not changed (session findings that were already correct, or out of scope)

- **`muted-input-source`** — the reporting session doubted this check, then
  tested it and confirmed draftsman was right: ComfyUI raises a raw
  `KeyError` and fails the entire prompt when a muted node feeds a connected
  input, even an optional one. Left untouched.
- **`null-widget-value`** — correctly caught `LoadAudio.audio = null` /
  `VHS_LoadVideo.video = null` before they crashed the editor. Left
  untouched.
- **`get_model_guidance` returning the research directive for an unknown
  family** — behaved exactly as designed; the reporting session researched
  MiniMax H3 and wrote it back via `record_learning`. Left untouched.
- **`MarkdownNote` via `add_node`** — works fine. An earlier session's claim
  that it fails, and its fallback to the virtual `Note` class, was wrong and
  cost link rendering and table formatting in its notes. Not a regression to
  fix; noted here so it isn't "fixed" again.
- **Dimension alignment is a lint warning, not an auto-rewrite or an injected
  math node.** A workflow may deliberately use an odd size; forcing alignment
  would silently change the user's graph and add a dependency the workflow
  didn't ask for. The lint names the nearest legal value and stops there.

## 0.13.0 — Optional-input muted-source check, queue attribution

From a live session's Chroma-HD-Flash troubleshooting log (real bug found and
fixed, four smaller UX findings addressed; two other findings turned out to be
inherent ComfyUI/host behavior, not draftsman defects — see "Not changed"
below).

### Fixed

- **A muted producer feeding another node's OPTIONAL input validated clean,
  then crashed ComfyUI's own `/prompt` validation with a raw `KeyError`.**
  Round 21 added the `muted-input-source`/`dead-input-source` checks, but they
  only ever walked a node's schema-*required* inputs — an input's required-ness
  gates whether it must be wired, not whether a wired source is real, and
  `to_api` drops a muted node's own entry from the API document either way,
  leaving the same dangling `[node_id, slot]` reference regardless of which
  section declared the input. Confirmed against the live instance: RES4LYF's
  `ClownsharKSampler_Beta.options_group` (the DetailBoost hookup) is declared
  `required: false`, so muting its producer sailed through `validate()` and
  only failed inside ComfyUI's own executor. Autogrow markers got the same gap
  closed for the same reason — the marker name is never a real socket, so the
  fix needed a dedicated per-synthesized-slot walk (`_autogrow_source_findings`)
  on top of the existing undercount check, applied to both required and
  optional autogrow inputs. See `graph/validate.py`'s `_connected_source_finding`.

### Improved

- `get_node_info`'s "not installed" error now names installed lookalikes
  (difflib over class names) — the live report hit `SigmasRescale` (not
  installed) vs. the real `Sigmas Rescale` (RES4LYF, with a space), a gap a
  plain substring search doesn't bridge either since neither name contains the
  other.
- `manage_queue(status)` and `get_run_status` now attribute prompt_ids this
  MCP process itself queued via `run_workflow` (`draftsman_submitted` /
  `workflow_id`, bounded to the last 200). The live session's queue-etiquette
  problem — a `run_workflow` timeout was ambiguous between "queued behind the
  user's own jobs" and "actually hung" — is exactly what this closes; a job
  with no attribution is still legitimately someone else's (the user's own
  queue, another agent, or queued before this server started).
- `list_models` names the loader-specific escape hatch when a search comes up
  empty: a loader node (e.g. `ClownModelLoader`) can scan folders beyond the
  standard type-to-folder mapping, so an empty result here does not mean the
  file is missing from the instance.
- `run_workflow`'s docstring names the text-only-caller path explicitly
  (`return_preview=False` + `save_dir`) instead of leaving it to be discovered
  from a failed inline-image render.

### Not changed (session findings that were host/ComfyUI behavior, not bugs)

- The inline preview thumbnail failing for a text-only orchestrating model is
  the calling host's limitation, not something a return value can detect or
  route around — MCP does not expose caller modality to the server.
  `return_preview=False` + `save_dir` already existed as the correct escape
  hatch (now documented, see above); no new inference behavior was added.
- `list_models(folder="checkpoints")` genuinely not listing a file a
  custom loader's own combo shows is standard ComfyUI folder-scanning
  behavior (different node types scan different extra-model-path folders) —
  documented with a pointer to `get_node_info`, not "fixed", since there is
  nothing incorrect to change.

## 0.12.0 — Widget flags, autogrow authoring

Closes four of 0.11.0's five open TODOs. Two of them rested on a premise that
turned out to be false, so the "fix" was smaller and much more valuable than the
TODO predicted — worth re-checking a TODO's claim before implementing around it.

Measured over 60 real saved workflows on a live instance: **15 blocking false
errors removed** (`unconnected-input` 24→10, `js-widget-input` 16→15, lint
`unconnected-input` 30→24) with every other finding count unchanged, and every
surviving error verified genuine.

### Fixed

- **ComfyUI's own `socketless` / `widgetType` flags are now believed.** V3's
  `WidgetInput` serializes both, and draftsman ignored them — so on a stock
  instance **26 classes had a ComfyUI-declared widget treated as a required
  connection socket.** `ColorToRGBInt`, whose only parameter is a socketless
  `COLOR`, got a phantom socket, no widget value at all, and a *blocking*
  `unconnected-input` error for a graph that was perfectly fine; `TextOverlay`
  silently dropped its `color` value and shifted every later widget up a slot.
  `forceInput` still wins where a node declares both (7 inputs do), and
  `socketless: false` is honoured as the real value it is. Widget value checks
  now use `widgetType` as the effective kind, since a union like `"FLOAT,INT"`
  names no single checkable type.
- **Autogrow inputs are authorable.** `COMFY_AUTOGROW_V3` (66 inputs on a stock
  instance) declares only a *marker* plus a template; the real sockets are
  synthesized from `prefix`+index or an explicit `names` list. Three consequences,
  all previously wrong:
  - The marker was reported as an unconnected required input — a blocking error
    on 56 required markers. `validate` now checks what the backend actually
    requires (at least `min` synthesized slots connected,
    `autogrow-underfilled`), and `lint` mirrors the exemption so the two tools
    stop contradicting each other.
  - The slot names were undiscoverable, so `connect` had nothing to aim at.
    `get_node_info` now expands them (capped) with a hint, and `add_node`
    materializes the mandatory ones.
  - **The prompt key is dotted — `images.image0`, not `image0`.** Confirmed from
    ComfyUI's `parse_class_inputs`/`finalize_prefix` and independently from the
    frontend bundle. This one is silent when wrong: the backend does not error on
    an unrecognized key, it just runs the node with that input missing. `to_api`
    normalizes, `connect` accepts either spelling, and an imported socket is
    never renamed — canonicalizing one would rewrite the user's file. Gaps are
    legal, so `image0`+`image2` runs as written with no renumbering.

### Closed without code

- **Nested primitive chains (`primitive → Reroute → primitive`)** were carried as
  unhandled. They are *unrepresentable*: a `PrimitiveNode` is a pure source with
  no inputs, so `connect` refuses by name with the available list. That is a
  better outcome than resolving the chain would have been.
- **`roll_primitive_control`'s index-uniform randomize** is correct, not a
  shortfall: it mirrors the frontend's `addValueControlWidget`, and a combo with
  uneven option counts per category has no defensible notion of "fair".
- **The `js-widget-input` block is now evidence-backed rather than assumed.** The
  genuinely-unemittable types (`AUTOCOMPLETE_TEXT_LORAS`, `RANDOMIZER_CONFIG`,
  `LORA_POOL_CONFIG`, `LORAS`) carry **no schema flags at all**, while
  LoraManager's ordinary prompt widget declares `widgetType` — so the new rule
  picks up the latter and leaves the former blocked, exactly as intended.
  Verified across the same 60 workflows: every surviving block is an unflagged
  bespoke type.

## 0.11.0 — V3 meta types, honest subgraph remedies

From a live session that built a Krea-2 + LM Studio workflow and logged every
snag as it went (report kept locally, not in the repo). Three of the seven
reported snags were real draftsman defects; two more surfaced while verifying
them. The rest belonged to other tools or were misreadings — see *Not changed*.

### Fixed

- **`COMFY_MATCHTYPE_V3` is a wildcard, not a concrete type.** ComfyUI's own
  executor short-circuits `validate_node_input` to `True` whenever either end of
  a wire is a MatchType ("validation for this is handled by the frontend"), and
  core nodes rely on it — `ComfySwitchNode` (If/Else Switch) is MatchType in and
  MatchType out. `types_compatible` treated the marker as an ordinary type, so
  every wire into or out of a switch raised a `link-type-mismatch` **error**.
  Because that check gates both `run_workflow` and `save_workflow`, any workflow
  containing a switch — including every bundled Krea-2 template — was neither
  runnable nor savable through draftsman, with the finding confidently blaming
  the template. A live session hand-rebuilt a 14-node graph rather than use one.
- **V3 meta types are no longer counted as custom JS widgets.** Round 17's
  per-instance heuristic reads "a custom-typed input the node did not serialize
  as a socket" as a pack-rendered widget. ComfyUI's five own `COMFY_*_V3` meta
  types (`MATCHTYPE`, `AUTOGROW`, `DYNAMICSLOT`, `DYNAMICCOMBO`, `MULTITYPED`)
  fit that shape exactly while being no widget at all — an autogrow node emits
  `value0..valueN` in place of its `values` marker, and an unconnected MatchType
  slot is simply absent. Each one invented a widget slot, which shifted every
  later `widgets_values` entry up a position on read and on rebuild.
- **Findings inside a subgraph now name the op that fixes them.** Every inner
  finding ended with "edit_workflow can't reach inside; rebuild flat to change
  it" — false since the `*_in_definition` ops shipped. It is the single line
  that caused the rebuild above. Inner findings now carry `definition_id` and
  `inner_node_id` as structured fields (the exact arguments those ops take), and
  the results that return findings carry one `subgraph_edit` sentence explaining
  how to use them. Only a genuinely unreachable node — nested deeper than
  `subgraph_as_workflow` can parse — still says "rebuild flat", and
  `flatten`'s provenance computes that honestly rather than assuming.
- **`inspect_workflow` distinguishes exposed from internal subgraph inputs.** A
  definition's boundary inputs are not all reachable from the parent graph: the
  instance node exposes only some as real sockets, and `connect` addresses
  instance sockets. Listing all of them unqualified read as "these are
  connectable" and sent a session chasing a `value` socket that did not exist
  (the bundled Z-Image template declares six boundary inputs and exposes one).
  Unexposed inputs now report as `name (internal)`, and the subgraph note says
  what to do instead.
- **`no-prompt-preview` no longer fires on a previewed workflow.** The rule
  walked only the encoder's upstream chain, so it missed the more common
  hand-wired shape — a Show Text *tapped off* the generator's output, in
  parallel with the encoder rather than in series. That displays the identical
  string, and arguably better (the display isn't in the path it reports on). A
  lint that fires on correct work teaches callers to ignore the rule.

### Changed

- **`list_templates` returns a bounded object instead of a silently truncated
  list.** The bundled catalog is ~450 templates; the tool returned a bare
  `list[:60]` with no indication that ~390 were dropped, so a caller who found
  no match reasonably concluded none existed — the one failure mode the
  repo's own bounded-list rule exists to prevent. It now returns
  `{count, templates, hint}` with the true match count and a `search=` hint
  whenever the list is cut. Cap tightened to 40 and the description clip to 110
  chars now that the response is honest about what it omits (~18KB → ~7KB on the
  common no-search call); `search` still matches against the **full** template
  record, so a model name or a detail past the clip stays findable.

### Not changed (reported, but not defects)

- *Bundled templates reference model files by flat filename while the user's
  models live in subfolders.* ComfyUI fails on this identically — the template
  isn't wrong about anything draftsman can fix. `validate` already reports the
  installed path as a closest-match `suggestion`; what was missing was any way
  to apply it, which is the subgraph-remedy fix above.
- *`StringConcatenate` delimiter double-escaping.* Nothing in the write path
  escapes string widget values — `set_widget` stores exactly what it is given
  and `json.dump` writes it — and a real newline **is** `\n` in a JSON file.
  Auto-unescaping was considered and rejected: it would corrupt Windows paths
  and any prompt containing a literal backslash.
- *`look_at` timeouts and Playwright sidebar behavior.* Different MCP servers.

## 0.10.0 — PrimitiveNode authoring, socket typing, data outputs

From a live session building a character-cycling workflow (report kept in
project memory, not the repo) that hit three walls, plus one more found in the
repo audit that followed. All four are behavior changes, hence minor.

### Fixed

- **`connect` no longer treats `COMBO` as a wildcard.** A STRING output wired
  into a converted combo widget used to pass `validate_workflow` clean and then
  get rejected by ComfyUI's own executor at queue time
  (`return_type_mismatch`) — which queues the prompt anyway and runs only the
  rest of the graph, so the failure was silent. `connect` now checks every
  wire with `model.types_compatible` (shared with the new `validate` check
  below) and refuses a mismatch unless `"force": true`. `validate_workflow`
  gained the matching `link-type-mismatch` (error) check, so the same mistake
  arriving via `import_workflow` is no longer invisible until the failed run.
- **`PrimitiveNode` and `Reroute` are now authorable.** Both were already
  recognized as virtual nodes (`to_api` inlined a primitive's value and traced
  through reroutes), but `add_node`'s installed-class gate only special-cased
  `Note`/`MarkdownNote`, so adding either failed with "not installed on this
  instance." This blocked the correct ComfyUI idiom for "a value that adapts
  to and can cycle whatever it's wired to" — a dropdown, a checkpoint, a LoRA
  — forcing a strictly worse same-type-only workaround. A primitive is
  typeless until `connect`ed, then mirrors its target's type (COMBO included)
  the way the frontend does on first connection; `set_widget` addresses it by
  the mirrored widget's name or the alias `"value"`, plus
  `"control_after_generate"`; `apply_seed_control` (used by
  `run_workflow(roll_seeds=True)`) now rolls a primitive's control mode too —
  this is the only way a headless caller can cycle a COMBO across runs, since
  `control_after_generate` is browser JS the raw `/prompt` API never applies.
  `validate` checks a primitive's value against every widget it drives (the
  one place anything does, since its consumer's own widget check is skipped
  because that slot is connected); `organize_workflow` places it as a green
  Inputs-band knob and keeps a Reroute glued to its source as a layout
  companion.
- **`run_workflow`/`get_run_status` surface non-file output values.** Only the
  four FILE keys (`images`/`gifs`/`videos`/`audio`) were ever harvested from a
  finished job's history, so a custom node's other return values — a save
  node's `filenames`/`path`/`saved_count`, a ShowText-style node's `text` —
  were silently dropped. Both tools now include `data_outputs` (per node id,
  clipped and budgeted, omitted entirely when empty) alongside the unchanged
  file `outputs`.
- **`OutputSlot` no longer drops a primitive's widget marker on save.** A real
  `PrimitiveNode` output serializes as `{"widget": {"name": "steps"}, ...}`
  (confirmed against the bundled `sdxl_simple_example.json` fixture, which
  itself uses primitives); `OutputSlot` had no field for it, so every
  save/load round-trip of a workflow using primitives silently lost what each
  one mirrored — including that bundled template.

### Also

- `edit_workflow`'s docstring collapsed five near-duplicate
  `*_in_definition` op lines into one rule (`_check_op` already names an op's
  required keys on error, so the schema doesn't need repeating six times).
  Net tool-schema cost across all 29 tools went down (~19.6k vs ~20.0k chars)
  despite the new capability.

## 0.9.0 — Token efficiency

A second audit, asking specifically whether the server is token-efficient to
use. The architecture already had good instincts — the `edit_workflow` compact
delta, combo capping in `get_node_info`, digested safetensors metadata — but
five paths bypassed that discipline, the worst able to return ~30k tokens from a
single call. Every number below was measured by running the code.

Minor rather than patch: several tool outputs change shape (capped lists, one
collapsed finding instead of many, a corrected `ok`).

### Fixed — token leaks

- **`lint` no longer reports overlap pairwise.** The check is O(n²) and emitted
  one finding *per overlapping pair*. Because `add_node` leaves every node at the
  default position until `organize_workflow` runs, anything built through
  `edit_workflow` is N-way self-overlapping — so the report was quadratic in the
  node count while saying one thing: "not laid out yet". Now a single finding
  naming the nodes, with the full id list in `node_ids`.

  | graph | before | after |
  |---|---|---|
  | 20-node mid-build | 292 findings, 27,108 chars (~6,777 tok) | 103 findings, ~2,884 tok (capped: ~1,120) |
  | 52-node messy | 1,428 findings, 122,754 chars (~30,688 tok) | 103 findings, ~2,832 tok |

- **`save_workflow`, `organize_workflow` and `port_workflow` now cap their
  findings.** `_cap_findings` existed for exactly this and was applied by
  `validate_workflow`/`diagnose_workflow` only; the other three returned
  everything. `save_workflow` measured **~35,000 tok → ~5,400 tok** on a messy
  graph. Advisory lint gets its own `_cap_lint` (lint findings carry no severity
  and never block, so a straight cap is right).
- **`list_models` is capped at 60 files** with the true `count`, a `truncated`
  count and a `search=` hint. It served the same filenames an `object_info` combo
  does — and those are capped at 24 — so an instance with 400 LoRAs returned
  ~5,283 tok per call, against the repo's own documented rule.
- **`search_nodes(detail=True)` folds a schema into the top 8 hits only**, and
  says so. At the default `limit=25` it measured ~13,068 chars (~3,267 tok) on
  the *trimmed* test fixture; a real instance is larger.
- **A disabled branch is one finding, not one per node.** The `node-disabled`
  note added in 0.8.0 repeated ~174 chars per node — the per-item repetition this
  project explicitly forbids. Now one note listing the ids (~64 tok flat,
  whatever the count), with every id in `node_ids`.

### Fixed — bugs

- **`_cap_findings` could return MORE than it was given, and lie about it.** When
  errors alone filled the cap, nothing was dropped but the truncation marker was
  appended anyway: 88 findings in → 89 out, ending with *"…0 more finding(s)
  omitted"*. The marker is now only added when something was actually trimmed.
- **`diagnose_workflow`'s `ok` flipped on an informational note.** It used
  `not findings`, so *any* finding — including a purely informational one —
  reported the workflow as broken. A clean, fully-wired graph with one muted
  PreviewImage returned `ok: false` while `validate_workflow` correctly returned
  `ok: true`. Now both use the same errors-only predicate. Pre-existing (the
  `subgraph-instance` info could already trigger it), but 0.8.0's `node-disabled`
  made it fire on any graph with a disabled node.
- **`lint` no longer contradicts `validate` about disabled nodes.** 0.8.0 taught
  `validate` to skip muted/bypassed nodes but left `lint` reporting
  `unconnected-input`/`orphan-node` on them, so the two tools disagreed about the
  same graph and `save_workflow`'s *"lint is not clean"* nag fired over a
  deliberately muted branch.

### Audited, not changed

- **Tool descriptions stay as they are.** The 29 tool schemas cost ~5,673 tokens
  of fixed context per session (plus ~221 for the server instructions).
  `edit_workflow` (1,813 chars) and `run_workflow` (1,676) dominate, but
  `edit_workflow`'s bulk *is* the op-schema list an agent needs to call it
  correctly at all — a misused tool costs far more than the prose saves. Measured
  and left alone deliberately.
- **`add_node` still places every node at `[0, 0]`.** This is the root cause of
  the overlap noise above, but `organize_workflow` overwrites positions anyway,
  so fixing the *reporting* was the right-sized change. Noted so it is not
  rediscovered as a bug.
- **Errors are still never dropped by the cap**, by design — a graph with 88
  missing node classes returns 88 errors. Hiding actionable errors to save tokens
  would be the wrong trade.

### Dev

- New `tests/test_round18_tokens.py` (13 tests) asserting measured *ceilings* on
  the payloads most likely to blow up, so an unbounded list fails in CI rather
  than in someone's conversation. Ceilings are ~2x current size: regression
  guards, not golden masters.

## 0.8.0 — Full repo audit remediation

A second full-repo audit, this time reproducing each defect by running the code
before fixing it. Two of these were silent: one corrupted a saved workflow, the
other refused to run a perfectly good one. Minor rather than patch because
validation behavior changes and relocation gains a capability.

### Fixed

- **`set_widget` no longer destroys values on pack nodes with custom JS-widget
  inputs.** `socket_names` — the per-instance signal that tells a pack's
  JS-rendered widget (LoraManager's `AUTOCOMPLETE_TEXT_LORAS`,
  StyleStringInjector2's `ZIPN_STYLE_GALLERY_BUTTON`) apart from a connection
  socket — was threaded into `to_api`, `apply_seed_control` and `validate`, but
  **not** into the write path. So the slot walk missed the custom widget and
  `named_to_widgets` rebuilt a shorter array: setting *any* widget on such a
  node dropped the pack's value and shifted the one being set into its slot.
  Observed on a LoraManager-shaped node: `['<lora:foo:0.8>', 1.0]` →
  `set_widget('strength', 2.0)` → `[2.0]`, with `to_api` then submitting
  `lora_text=2.0`. `set_widget`, `get_widget`, `check_widget_value`,
  `named_to_widgets` and subgraph widget promotion now all carry the node's real
  socket set. Schema-only paths (fresh-node defaults, `add_node`) stay
  conservative as before.
- **Muted and bypassed nodes no longer block runs and saves.** `to_api` drops
  mode-2/mode-4 nodes, but `validate` walked them anyway — so a muted branch (the
  standard way to disable one) produced `unconnected-input` **errors**, and
  `run_workflow` answered `status: invalid` / `save_workflow` refused, for a graph
  whose prompt document didn't contain those nodes at all. Disabled nodes are now
  reported once as `info` (`node-disabled`) and otherwise skipped.
- **A bypassed dead-end is now caught (new `dead-input-source` error).** Bypass is
  a passthrough, so a bypassed node with its own input unconnected forwards a
  hole: `to_api` silently dropped the *consumer's* input and ComfyUI rejected the
  prompt with nothing in validate pointing at it. The consumer now reports it,
  naming the input — the bypass counterpart to `muted-input-source`.
- **Video and audio renders can finally be handed to the caller.**
  `save_output` and `run_workflow(save_dir=...)` filtered outputs to
  `kind == "images"`, so a Wan / LTX / AnimateDiff result was permanently stuck
  in ComfyUI's output tree and `save_output(prompt_id=...)` reported *"produced
  no output images"* for a job that had produced a video. All kinds now relocate;
  the inline preview stays image-only (it needs a decodable still).
- **`run_workflow(save_dir=..., wait=False)` no longer silently ignores
  `save_dir`.** It created the destination directory and then discarded it — the
  response now carries `save_dir_ignored` naming the exact follow-up
  `save_output(prompt_id=...)` call.
- **The Comfy Registry degrades instead of crashing the tool.** A transport
  failure raised a raw `httpx.ConnectError` out of `diagnose_workflow`, throwing
  away the local validation findings it had already computed — on an offline or
  firewalled host, which is a normal state for a local-first tool. It now raises
  a named `RegistryUnavailableError` that the tools convert into a structured
  `{error, hint}`, with the local findings intact.
- **Import failures are actionable.** `import_workflow` leaked
  `JSONDecodeError`, `KeyError: 'type'` and `invalid literal for int()` to the
  caller; it now returns the standard `{error, hint}` shape, and `from_ui` names
  exactly which node entry is malformed.
- **API prompts with non-numeric node ids import instead of crashing.**
  `from_api` did `int(node_id)` unconditionally. Non-numeric keys are now mapped
  to fresh ids (original preserved in `properties['api_node_id']`), with
  connections remapped to match.
- **Session writes are atomic.** `persist` runs on every seed roll, so an
  interrupted write was not hypothetical — and a half-written file made that
  workflow id permanently unloadable behind an opaque decoder traceback. Writes
  now go through a temp file + `os.replace`, and an unreadable file reads back as
  a named `KeyError` explaining the fix.
- **`organize_workflow` clears a stale "touch me" highlight.** `_paint_knobs`
  only ever added green, so a prompt node that later got wired from upstream kept
  telling the reader to type into a box they can't type into. Only draftsman's own
  swatch is cleared; a colour a human picked is left alone.

### Changed

- **`detect_family` builds its knowledge index once per call** instead of once
  per model reference — it globs the learned dir and parses every YAML in it, and
  `find_workflow` calls it for each of up to 400 saved workflows.
- **Registry lookups run concurrently** (bounded at 6): a diagnose on a workflow
  with a dozen missing classes was a dozen serial round trips to a remote host.
- **Mount readiness is cached against the configured path.**
  `get_instance_info`, `check_setup` and the capabilities resource each wrote and
  deleted a probe file on every call. `check_setup` still re-probes — it is the
  tool you run precisely because something on disk changed.
- **The model `folder` path segment is URL-quoted** in `list_models` /
  `get_model_metadata`, matching every other path in the client.

### Docs

- `docs/PERMISSIONS.md` listed 16 read-only tools; the server annotates 18 —
  `check_setup` and `find_workflow` were missing from the allowlist.
- New ARCHITECTURE gotchas for the `socket_names` invariant, disabled-node
  validation, and relocation scope.

### Dev

- New `tests/test_round17_audit.py` (25 tests) pinning each fix, plus video/audio
  relocation and background-`save_dir` coverage in `test_output_relocation.py`.
- CI now builds the wheel and imports the knowledge data from it (nothing
  verified that `knowledge/families/*.yaml` actually shipped), and installs with
  `--frozen` so the committed `uv.lock` is validated.

### Audited, not changed

- The lazy `_State` accessors in `server.py` are **not** subject to a
  construct-twice race: they are synchronous, and a sync body cannot be preempted
  mid-way by the event loop. An invariant comment now records that this is load
  bearing — adding an `await` inside one would introduce the race.

## 0.7.2 — Cycle-safe auto-layout

### Fixed

- **Auto-layout no longer piles cyclic nodes at the far-left edge.** The layout
  ranker (`graph/layout._ranks`) used a plain topological sort, so a workflow
  containing a feedback edge (rare — an unusual custom node that loops output
  back to an upstream input) left every node in the cycle at rank 0, stacked and
  overlapping. The ranker now breaks a cycle by releasing its most-resolved node
  and continues, spreading the nodes across columns. Acyclic workflows — every
  normal image pipeline — hit an identical code path and are byte-for-byte
  unchanged (verified: the existing left-to-right, no-overlap, real-template, and
  determinism layout tests all still pass).

## 0.7.1 — Repo audit remediation

Correctness and hygiene fixes surfaced by a full-repo audit. No new tools or
behavior changes to a well-formed workflow; the fixes turn three latent failure
modes into early, actionable errors (or preserved data) and tighten the
developer tooling.

### Fixed

- **API-format import no longer misreads a 2-element list widget value as a
  wire.** `Workflow.from_api` decided "connection vs. literal value" purely by
  list length, so a widget value that happens to be a 2-element list (e.g. a
  coordinate pair `[512, 512]`) was dropped from the widgets *and* turned into a
  bogus connection — and a non-numeric first element (`["a", "b"]`) crashed the
  whole import on `int(...)`. It now treats a value as a link only when it is
  `[existing_node_id, integer_slot]`, preserving genuine list-valued widgets.
  Scope is limited to API-format import (the `name=`/UI-format path is
  unaffected).
- **Subgraph flatten no longer keeps a malformed inner link.** When an inner
  link's origin slot index exceeded the producing node's outputs,
  `graph/subgraph.py`'s expander recorded a "dropped" diagnostic but still
  created the link, leaving a dangling `[origin_id, bad_slot]` reference in the
  API prompt. It now drops the link (matching the target-slot-out-of-range path)
  so the API document stays consistent.
- **A required input fed by a muted node is caught before the run.** A `MODE_MUTE`
  producer is skipped at execution and isn't traced through (unlike Reroute /
  bypass), so a consumer's input serialized to a reference ComfyUI rejects — yet
  `validate` reported the input as "connected" and passed. `validate` now emits a
  `muted-input-source` error naming the muted node, so the failure is early and
  actionable instead of a confusing run-time error on a graph that "validated".

### Changed

- **Graceful shutdown.** The server now closes its lazily-created ComfyUI and
  Comfy Registry HTTP clients and stops the progress-tracker websocket loop on
  exit (via a FastMCP `lifespan`), instead of leaking "unclosed client session"
  warnings.
- **`COMFY_API_KEY` moved onto `Config`.** It was the one setting read at import
  time rather than through `load_config()`; centralizing it makes configuration
  uniform and testable.

### Dev

- **Committed `uv.lock`** for reproducible dev/CI installs (unpinned transitive
  dependencies before).
- **Added `mypy` to the dev group and CI** (default mode over `src`, plus
  `types-PyYAML`); the package now type-checks clean.

Asked to "make an image", an agent almost always builds from scratch even when a saved workflow already does exactly that — because `list_workflows` returns only filenames, so checking for a match means importing and inspecting each one, and it isn't worth the tokens. This round adds a discovery tool that does the matching server-side and hands back only a few compact, ranked candidates.

### Added

- **`find_workflow(intent)` tool** — describe the goal in words ("flux portrait at 1024 with a face detailer") and get back a few **ranked** matches, each a compact profile: model family, base model, resolution, feature tags (`lora` / `controlnet` / `detailer` / `upscale` / `inpaint` / `img2img` / …), and *why* it matched. Profiles are extracted straight from the saved JSON, so **hand-built workflows are covered too** — not just ones this tool authored. It returns summaries only, never full graphs; `import_workflow(name=...)` loads the one you pick. This keeps the token cost bounded no matter how large the workflow library is: the fetch-and-parse of every saved file happens server-side, and only the top handful of small profiles cross back to the agent.

### Notes

- Reuses the existing family detector, widget-name mapping, and userdata client (which already guards against path traversal); no new configuration. Saved files are fetched concurrently and each is profiled defensively — an unreadable or malformed file is skipped and reported in a `skipped` count rather than failing the call.
- **Version bump** — `0.6.0` → `0.7.0`.

## 0.6.0 — Round 15: Cowork/Code delivery readiness up front

A sandboxed client (Claude Cowork, Claude Desktop) can only be *handed* a finished render if `COMFYUI_MOUNT_DIR` points at a folder both this server and the caller can see. Until now that was discovered reactively — after spending a whole render — via a late error, and a natural relative `dest_dir` from an agent silently resolved against the server's own working directory (often `System32` on an MCP host). This round makes relocation readiness visible before the render, and turns the relative-path footgun into a clear refusal.

### Added

- **`get_instance_info` reports relocation readiness** — the "call first" tool now returns a `relocation` block (`configured` / `writable` / `path`, or an actionable `hint` when unset). An agent can see up front whether a render can be delivered to the user and, if not, ask them to set `COMFYUI_MOUNT_DIR` before wasting a render.
- **`check_setup` diagnostic tool** — a one-shot doctor for a fresh install or a sandboxed client: is ComfyUI reachable, can renders be relocated to a caller-reachable folder, is the partner-node key present. Unlike `get_instance_info` it never raises — a down instance is a failed check, not an error — so it's the right first call when a render can't be delivered or the instance seems unreachable. `ok` is gated on ComfyUI being reachable; relocation is a soft check surfaced via `hint`.
- **`draftsman://capabilities` resource** — a machine-readable snapshot of what the process can do right now: relocation status, background runs, and whether the partner-node API key (`COMFY_API_KEY`) is present. Same `relocation` block as `get_instance_info`, without a tool round-trip.
- **Mount-dir write probe** — relocation readiness is verified, not assumed: the mount dir is resolved, created, and a probe file is written+read+removed, so a configured-but-unwritable mount is reported as `writable: false` with the OS error rather than failing mid-render.

### Fixed

- **Relative `dest_dir` / `save_dir` is refused, not silently misplaced** — `run_workflow(save_dir=...)` and `save_output(dest_dir=...)` now reject a relative path with a clear error explaining that the server's working directory is not the agent's, so a relative path would land somewhere invisible. Absolute paths and `~`-expansions are unaffected. Previously a value like `./renders` resolved against the server's cwd (`System32` on Windows MCP hosts) and either failed opaquely or wrote out of sight.
- **Unreachable-instance errors are now actionable** — every ComfyUI HTTP call routes through one wrapper that turns a transport-level failure (instance down, wrong `COMFYUI_URL`, DNS/connect timeout) into a `ComfyConnectionError` naming the URL and the likely fixes ("is ComfyUI running… a remote instance must be started with `--listen`"), instead of surfacing a raw `httpx.ConnectError` an agent can't reason about. A real HTTP response (even 4xx/5xx) is untouched — only failures-to-connect are reclassified.

### Changed

- **Version is single-sourced** — `pyproject.toml` now derives the version dynamically from `comfy_draftsman.__version__` (`[tool.hatch.version]`), so the two can no longer drift. This session found them already diverged: `__init__` sat at `0.4.2` while `pyproject` had moved to `0.5.0` (Round 14 bumped one, not the other). A packaging test guards the config.
- **Removed a stray duplicate** of the `_WRITE_INSTANCE` / `_DESTRUCTIVE_INSTANCE` tool-annotation constants in `server.py` (defined twice, identically).

### Docs

- **"Using with Claude Cowork / Code" README section** — explains the shared-folder requirement for `COMFYUI_MOUNT_DIR` (the server and the sandbox must see the same directory), the absolute-path rule, and how to check readiness via `get_instance_info` / `check_setup`.

### Notes

- **Version bump** — `0.5.0` → `0.6.0` (now single-sourced from `__init__.__version__`).

## 0.5.0 — Round 14: readable layouts by default + queue etiquette

User feedback from real sessions: the organized layout swept every Show Text and PreviewImage node into one far-away Output group (pairing six previews with six samplers meant tracing wires across the whole canvas), and a test render had to wait behind a long existing queue.

### Changed

- **Display nodes stay beside their source (`organize_workflow`)** — Show Text-style nodes and `PreviewImage`-style nodes are now *companions*: they inherit the pipeline stage of the node they display and are glued directly beneath it, so the preview for a sampler chain sits inside that chain and a wildcard's Show Text sits under the wildcard. Chains of display nodes resolve to the real source; an unwired preview keeps its old Output placement. SaveImage-style disk writers still group under Output — they are real outputs, not displays.
- **Resolution is an input, not a sampler detail** — empty-latent canvas nodes (`EmptyLatentImage` & family) now classify into the leftmost **Inputs** band (titled `📐 Image Size` when that's all it holds), with a guidance note, so everything a user typically tweaks — source media, canvas size, models/LoRAs, prompts — reads left-to-right before the tuned machinery. They were previously buried in Sampling.

### Added

- **Front-of-queue runs without touching the queue (`run_workflow(front=...)`)** — `front` defaults to `None`: if ≥2 prompts are already pending, **nothing is queued** and `{status: "queue_busy"}` comes back with the pending count so the user can choose. `front=True` queues the run to go *next* after the current job — existing pending jobs are never deleted or interrupted — and `front=False` waits at the back of the line. Works for both `wait=True` and `wait=False` runs.
- **`get_run_status` detects partial accepts** — a `wait=False` run polled through `get_run_status` can now see queue-time partial accepts: the stored history entry's full submitted prompt is compared against ComfyUI's `outputs_to_execute`, and output nodes dropped at queue time downgrade the status to `"partial"` with `dropped_output_nodes` and the usual warning. Closes the round-13 `[MAYBE]` TODO.

### Notes

- **Version bump** — `0.4.2` → `0.5.0` (layout defaults changed; new `front` run parameter).

## 0.4.2 — Round 13: live-testing fixes

A long custom-node-heavy testing session (krea2 speed optimization) surfaced a handful of correctness and noise issues in the execution/inspection path. None change the workflow model; all make what draftsman *reports* match what ComfyUI actually did.

### Fixed

- **Inline images now render (`view_output`)** — `view_output` returned a dict *containing* an `Image` object, which FastMCP serializes as a Python `repr` string (`<...Image object at 0x...>`) rather than an image content block, so the picture never displayed. It now returns the list form `[{"meta": {...}}, Image(...)]` — the same shape `run_workflow`'s preview already uses — so the render is actually visible while text-only models still get the dimensions/filename `meta`.
- **Partial runs no longer masquerade as success (`run_workflow`)** — ComfyUI can return **HTTP 200 with `node_errors`** (not 400): it queues the prompt, runs the still-valid subgraph, and drops the rejected nodes' branches. Those node_errors were swallowed, so a run that executed only a few text-utility nodes in ~50 ms reported bare `status: success` with empty outputs. `run_and_wait` now threads the submit-time node_errors onto the result; `run_workflow` downgrades `status` to `"partial"` with a loud `warning`, and `wait=False` surfaces them on the `queued` response.
- **Display-node validation noise removed** — `widget-count-drift` fired on nearly every ShowText / rgthree "Display Any" / preview node, which stash the text they display into `widgets_values` beyond their declared schema widgets. A count overflow on an `output_node` is now recognized as expected and suppressed; shortfalls and non-output-node mismatches still report.

### Notes

- **Big-int seeds** — confirmed that `save_workflow`/`export` preserve seeds `> 2^53` exactly (Python `json` keeps arbitrary-precision ints). A rounded seed in a tool *response* is the MCP host's JS-side `JSON.parse` coercing to a double (display-only, not in the saved file); draftsman intentionally does not alter seed values to match a rounded readback.
- **Custom widget-backed JS inputs** (LoraManager `text`, StyleStringInjector2 `gallery`) remain a loud `js-widget-input` stop by design — a generic scalar-emit fix was considered and rejected because the live server rejected hand-serialized values that weren't rebuilt by the pack's own client-side JS. Tracked as an OPEN item in `docs/ARCHITECTURE.md`.

### Changed

- **Version bump** — `0.4.1` → `0.4.2`.

## 0.4.1 — Round 12: headless API-submission parity

Live testing against a custom-node-heavy workflow surfaced gaps where a graph that runs in the browser could not be driven through `run_workflow`, because several behaviors are implemented by ComfyUI's frontend JS and the raw `/prompt` backend never performs them. draftsman now mirrors them at submit time (as it already mirrors subgraph flattening).

### Fixed

- **Custom JS-widget inputs no longer fail silently** — inputs with a pack-specific type that the node's own frontend renders as a widget (e.g. LoraManager's `AUTOCOMPLETE_TEXT_LORAS`, style-gallery buttons) were silently dropped from the UI→API conversion, leaving their downstream chain unrunnable while ComfyUI still reported success. Two cases now handled: (a) a plain-scalar custom widget the node did not serialize as a socket is recognized per-instance and its value flows into the `/prompt` payload; (b) a custom widget the node exposes as a widget-backed slot whose value is pack-specific JS state (an object the raw API can't send) is now blocked at validation with a clear, actionable `js-widget-input` error (connect it, or swap for the pack's plain-STRING variant) instead of silently no-opping the branch or reporting a misleading "not connected".
- **`%date:FORMAT%` filename tokens** — `filename_prefix` tokens like `%date:yyyy-MM-dd%` (substituted by a frontend extension, never by the backend) are now substituted at API-serialization time, fixing an `OSError` on Windows (the literal `:` is an illegal filename char). The saved UI document keeps the literal token for the browser.
- **Step-alignment false positives** — the `step` check used a schema's `min` as the grid origin, so an epsilon `min` (e.g. `0.0001`) rejected every normal value (even a workflow's own saved `denoise=0.36`). Alignment now accepts either origin `0` or `min` with a step-relative tolerance.
- **Case-insensitive connect** — `edit_workflow`'s `connect` no longer rejects `STRING → string` as a type mismatch (litegraph slot typing is case-insensitive).
- **Combo false-positive flood** — a combo value absent from the `/object_info` snapshot is now a blocking `error` only for on-disk file listings and core-node enums; for third-party nodes that repopulate combos client-side (wildcard/LoRA/style pickers) it is a non-blocking `warning`. Model-installed checks and core-enum typos still block; the noise that forced `allow_invalid=True` is gone.

### Added

- **Seed re-roll on run** — `run_workflow` now honors `control_after_generate` (which only ever fired in the browser): seeds set to `randomize`/`increment`/`decrement` are re-rolled before submit and the new value persisted, so headless runs vary instead of repeating one seed. Pass `roll_seeds=False` for a deterministic re-run.
- **Findings cap** — `validate_workflow`/`diagnose_workflow` cap returned findings (most-severe first, every error kept) with a truncation marker, bounding token cost on noisy graphs.

### Changed

- **Version bump** — `0.4.0` → `0.4.1`.

## 0.4.0 — Round 11 improvements

### Added

- **Step constraint enforcement** — `INT`/`FLOAT` widget values are now validated against the `step` field exposed by `/object_info`. Misaligned values produce warning-level findings with two-sided float tolerance.
- **Subgraph definition editing** — `edit_workflow` now supports six ops for modifying inner subgraph definitions without unwrapping the parent workflow:
  - `add_node_to_definition`
  - `remove_node_from_definition`
  - `set_title_in_definition`
  - `set_mode_in_definition`
  - `connect_in_definition`
  - `set_widget_in_definition`
  Nested definitions remain unsupported and raise `NotImplementedError`.
- **Subgraph materialization diagnostics** — `subgraph.flatten()` returns a third `diagnostics` element that reports boundary links dropped during flattening, and `validate()` warns when inner nodes lack an `inputs` array.
- **`view_output` metadata** — the tool now returns `{"image": <Image>, "meta": {...}}` so text-only or metadata-bearing outputs can carry filename, format, dimensions, and subfolder alongside the image bytes.
- **Comfy Org API key support** — when `COMFY_API_KEY` is set in the environment, `run_workflow` injects it into the prompt payload as `extra_data.api_key_comfy_org`. Omitting the variable leaves the payload unchanged.

### Changed

- **Version bump** — `0.3.0` → `0.4.0`.
- **Documentation** — updated `ARCHITECTURE.md` TODOs and tightened `.gitignore` hygiene.

### Fixed

- Removed a duplicate handler for `add_node_to_definition`.
- Corrected integration-test assertions to match the new `view_output` return shape.
- Cleaned up unused test variables and trailing-newline lint.

### Tests

- Added unit coverage for step constraints, subgraph definition edits, dropped boundary links, and missing inner inputs.
- Integration tests pass against a live ComfyUI instance: **9 passed, 1 skipped** (Depth-Anything-3 nodes not installed on the test instance).
- Full suite: **291 unit tests passed**, **10 integration tests deselected**, `ruff check .` clean.
