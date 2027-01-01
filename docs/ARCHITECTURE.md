# Architecture

comfy-draftsman is a thin MCP wiring layer (`server.py`) over tested modules.
Ground truth is always the live ComfyUI instance's `/object_info`; the server
holds one lazily created client/session per process.

## Module map

```
src/comfy_draftsman/
├── server.py          # MCP tools/prompts - thin wiring only, no logic
├── config.py          # env-driven config (COMFYUI_URL, DRAFTSMAN_SESSION_DIR, ...)
├── session.py         # workflow_id -> Workflow store, persisted under ~/.comfy-draftsman
├── imaging.py         # preview downscaling / JPEG re-encode for inline images
├── outputs.py         # render relocation to disk: dest resolve, safe join, dedupe, sweep-sheet pruning
├── graph/
│   ├── model.py       # Workflow/Node/Link graph; from_ui/to_ui (schema 0.4) + to_api
│   ├── widgets.py     # positional widgets_values <-> named values; dynamic combos
│   ├── subgraph.py    # schema-1.0 subgraph flattening (see below)
│   ├── validate.py    # live-instance validation + write-time value checks
│   ├── lint.py        # readability/wiring lint (advisory only)
│   ├── spend.py       # which nodes bill the user (partner/API detection)
│   ├── annotate.py    # organize_workflow: titles, groups, notes, knob highlights
│   ├── layout.py      # staged auto-layout, overlap resolve and nudge
│   ├── lorabase.py    # which model file each LoRA lands on; training-base variant check
│   ├── port.py        # cross-family model ports
│   └── port_loaders.py # ... their loaders: which to swap, for what, which file
├── comfy/
│   ├── client.py      # httpx client for ComfyUI REST endpoints
│   ├── catalog.py     # object_info search/summaries; safetensors metadata digest
│   ├── progress.py    # websocket ProgressTracker for non-blocking runs
│   └── registry.py    # Comfy Registry lookups (missing node packs)
└── knowledge/         # per-model-family tuning floor (YAML) + learned overlay
```

## Data flow

```
UI JSON (schema 0.4/1.0)
  └─ Workflow.from_ui ──► graph model ──► edit ops / organize / validate
                                            └─ to_ui  ──► save_workflow (userdata)
                                            └─ to_api ──► POST /prompt (run_workflow)
                                                 └─ subgraph.flatten() first when
                                                    instances are present
```

- **Validation gates:** `run_workflow` and `save_workflow` refuse on
  `validate()` errors unless `allow_invalid=True`. They, `validate_workflow`,
  `diagnose_workflow` and a template `create_workflow` validate against the
  cached `object_info` and re-read it only when that finds an error
  (`server._validated`), so a model file added mid-session still passes. A
  full re-read is not cheap: ComfyUI rescans every model folder (1-2 s per
  loader class on a large install, the per-class endpoint included) and
  answers no other request meanwhile, which is what made calls queue behind
  each other. A file deleted mid-session is caught by ComfyUI's own /prompt
  check. Sweeps, `port_workflow` and `upload_image` still refresh up front.
  `lint()` never blocks.
- **Write-time value checks:** `edit_workflow`'s `set_widget`/`add_node` ops
  reject invalid widget values (combo membership, ranges, types) immediately
  via `validate.check_widget_value`, with closest-match suggestions; a per-op
  `"force": true` skips the check.

## Capacity and spend: two gates that teach through their responses

Both features added in 0.15.0 answer a question before something irreversible
happens - a render into a GPU that cannot hold the model, or a submit that
charges the user's account. Both are built the same way, and the shape is the
point:

> **Push cost into the response path; keep it out of the always-loaded surface.**

Tool descriptions and input schemas are re-sent on every request whether or not
a tool is called (~21.9k chars / 29 tools at 0.15.0). A gate that fires *before*
the irreversible act can therefore explain itself entirely in its own return
value, read only by the caller that hit it. That is why 0.15.0 added four
features and exactly one new parameter, and why
`tests/test_round18_tokens.py` now asserts a ceiling on the whole surface.

### Hardware fit

```
family YAML `hardware:` ──┐
                          ├─► knowledge.fit_verdict(guidance, devices) ─► dict | None
/system_stats `devices` ──┘
```

- `hardware.vram_gb` is **optional and per-family**, valid at family level and
  inside a `variants:` entry (it rides `get_guidance`'s existing deep merge - so
  a variant with a genuinely different floor must restate *both* `minimum` and
  `recommended`, exactly as sdxl/turbo restates min/max/default).
- `hardware.source` is **required whenever `vram_gb` is present**, enforced by
  `tests/test_hardware_fit.py`. Only flux, sdxl and wan carry blocks; the other
  six report nothing rather than a guessed number.
- **`None` is the common return, and the design centre.** No block, no devices,
  or a comfortable fit all mean the caller emits no key at all. A block that
  says "everything is fine" is pure cost on every call, forever.
- **Compared against `vram_total`, never `vram_free`.** A free-VRAM shortfall is
  "release the cached model first", not "this model does not fit your GPU";
  conflating them is wrong every time another job is resident. Free VRAM gets
  its own `tight` verdict pointing at `manage_queue(action="free")`.
- A 0.5GB slack absorbs drivers reporting 15.99GB for a 16GB card.
- Surfaced as `fit` on `get_model_guidance` (which also **strips the raw
  `hardware` block** from the payload - the prose is folded into `advice`) and
  as an advisory `capacity` on `run_workflow`. Neither ever blocks: draftsman
  gates only on `validate()` errors, and a curated floor is not authoritative
  enough to refuse someone their own hardware.

**The device cache.** `_State.devices` holds `/system_stats`'s device list for
the process lifetime, seeded by `get_instance_info` (the "call first" tool) and
loaded lazily otherwise. This is safe because VRAM *total* cannot change while
ComfyUI is running, and total is what drives the verdict. `run_workflow`'s
preflight re-reads live (`_load_devices(refresh=True)`) precisely because free
VRAM does change - and `_fit(guidance, live=False)`, the default, **strips
`vram_free` before comparing**, so a cached snapshot can never produce a stale
"only 1GB of your 24GB is free" verdict hours after that job finished. `_load_devices` is `async` on purpose: the lazy accessors
above it must stay synchronous (see the INVARIANT comment in `server.py`), and
two racing cold calls here are harmless - the fetch is idempotent and holds no
resource.

### The spend gate

`graph/spend.py` answers "does submitting this graph cost money?" from the
`/object_info` snapshot alone. Primary signal is ComfyUI's per-class
`api_node` boolean; a `category` starting with `api node` is the fallback for
instances predating the flag. **A missing field means not billable** - failing
open is deliberate, because over-prompting on every unclassifiable node trains
users to click through the one prompt that matters.

**It reads the API prompt, not the editing graph.** `to_api()` has already
flattened subgraph instances and dropped muted/bypassed nodes, so the API
prompt is by definition exactly what `POST /prompt` will execute. Scanning
`wf.nodes` instead misses a partner node packaged inside a subgraph - whose
node type is a definition uuid appearing nowhere in `object_info` - and bills
the user silently. Regression-tested both in `tests/test_spend_gate.py` and
through the protocol in `tests/test_mcp_offline.py`.

Detection runs **only in `run_workflow`**, never in validate/lint/organize
where it would cost payload for no gain. It sits after `to_api` and **before**
`apply_seed_control`: rolling seeds mutates and persists the stored workflow,
so a refused run that had already rolled would drift the user's graph on every
declined prompt without queueing anything. Every early return in `run_workflow`
- queue_busy, invalid, the spend gate, an unusable `save_dir` - is above the
roll for the same reason. A submit that *fails* is not rolled back: the browser
advances the seed at queue time too, and a rollback would restore an
already-rendered seed whenever a connection drops after the prompt was
accepted.

`_confirm()` carries a three-way degrade shared by all three call sites:

| Client | Outcome |
|---|---|
| elicits, user accepts | proceed |
| elicits, user declines | `{prefix}_declined`, nothing happened |
| cannot elicit | `{prefix}_confirmation_required` + the way forward, **or** proceed |

That last fork is per call site, not policy. `run_workflow` and `manage_queue`
refuse by default - a wrong "yes" spends money or destroys someone else's
render, and neither is recoverable - but each carries an explicit opt-in
(`confirm_spend`, `confirm`) so a non-eliciting client is inconvenienced, not
locked out. `save_workflow(overwrite=True)` proceeds instead, because the
caller already passed an explicit destructive flag; it also only asks once a
`FileExistsError` proves a real file is about to be replaced, since overwriting
a free name destroys nothing.

`_Confirmation.confirm` is a **required** field with no default. An optional
one is a field a client may omit from its form entirely - and then a user who
pressed Accept comes back as `confirm: false` and is told they declined, the
opposite of what they chose. Required means the client must collect an answer;
a response missing it fails validation and lands on the cannot-ask path, which
is honest about not knowing rather than inventing a refusal.

`manage_queue`'s gate is deliberately **precise**: interrupt/clear/delete only
prompt when the affected prompt_ids are absent from `_State.submitted`, i.e.
when the action would destroy work this session did not queue. Cleaning up
after itself stays silent, which is what keeps the prompt meaningful. It needs
no new parameter because the condition is inferred from state draftsman already
tracks.

`Context` is MCPServer-injected and hidden from the JSON schema, so `ctx` costs
nothing on the wire - asserted, not assumed, in `test_round18_tokens.py`.

## Subgraphs (schema 1.0 `definitions.subgraphs`)

A subgraph instance is a node whose `type` is the definition's uuid. The
frontend expands instances client-side at queue time; the backend never sees
them, so draftsman mirrors that expansion in `graph/subgraph.py`:

- Definition `inputs`/`outputs` are boundary slots; inner links use pseudo node
  ids **-10** (input boundary) / **-20** (output boundary), with the
  boundary-side slot index pointing into those lists.
- The instance node exposes only *some* boundary inputs as sockets — match
  instance input slots to definition inputs **by name**, never by position.
- **An instance's own `widgets_values` are what runs**, not the inner nodes' copies.
  `subgraph.host_widgets` says what each position sets, in either form a file can have:
  - Frontend 1.46.3 and later (ComfyUI 0.29.0): one value per definition input that
    feeds an inner widget, in definition input order. Nothing in the file says so; the
    rule was read from the frontend's `SubgraphNode.ts` and checked on the 151 such
    instances in the bundled templates.
  - Older: `properties.proxyWidgets`, a list of `[innerNodeId, widgetName]` the values
    zip over. Bundled templates of that age ship no values, so inner defaults hold.
    `["-1", name]` means the definition input of that name, not a node.
  - Converting an older file, the editor keeps entries it can't convert in
    `properties.proxyWidgetErrorQuarantine`. A `hostValue` there wins over
    `widgets_values` at every load until the editor saves the node, so `from_ui` moves it
    into place (`take_quarantined`); left in, it would undo an edit.

  One input can feed several inner widgets, and a value can pass into a nested
  instance, whose input is matched by its own name before its inner widget's (two prompts
  are both called `text` inside). `null` means "not set here": the inner value holds.
  The editor shows a saved `null` as empty instead, so `fill_holes` replaces one with the
  inner value on import and after a definition edit.
- `_expand` writes those values into a **copy** of the inner node's list. The list is the
  definition's, shared by every instance.
- `set_widget` on an instance sets a value it holds. `set_widget_in_definition` refuses
  one that every instance overrides, since no run would see it. A definition edit that
  drops an exposed setting realigns the instances by name (`model.update_subgraph`).
- Seeds roll where their value is held (`model._roll_subgraph_seeds`): on the instance, on
  a nested instance, or in the definition when no instance holds one. As in the browser, a
  definition rolls once however many instances share it, and a linked seed stays.
- Flattened node ids follow the frontend's `instanceId:innerId` convention in
  provenance/reporting; nesting recurses (depth-capped).
- `validate()` flattens first, so inner nodes get full checks with subgraph
  provenance on each finding: the ids the `*_in_definition` edit ops take, or the
  `set_widget` call when the instance holds the value (`subgraph.held_at`).

## Porting to another model family

`graph/port.py` works in two stages, because a subgraph's nodes and its settings live in
different places:

1. **Nodes** are swapped in each graph: the top level and every definition in use
   (`Level`). Links keep their ids and only change origin, so a loader that feeds the
   subgraph's own output stays connected. An exposed file setting is handed to the new
   loader with a new label, unless it also feeds a node that stays. One with no successor
   (the second text encoder) is removed from the definition and from every node showing it.
2. **Settings** are decided on the flattened graph and written where the value that runs is
   held (`subgraph.holder`): the node, the subgraph node that exposes it (also a nested
   one), or the definition. Muted and bypassed subgraphs are opened too.

Which loaders to swap (`port_loaders.plan`) is decided on the flattened graph by what their
output reaches: a model that gets to a sampler, a text encoder whose conditioning meets that
model, a VAE that decodes its latent. The rest stays, as does a model that is the target family
already. A model with a name no family claims is kept too if its text encoder is the target's.

What they become comes from the family's `loader_nodes`:

```yaml
loader: unet_clip_vae            # or checkpoint: everything below comes from one file
loader_nodes:                    # the model loader is UNETLoader unless `model` says else
  clip: {class: CLIPLoader, widgets: {type: wan}, file_widgets: {clip_name: [umt5_xxl]}}
  vae: {class: VAELoader, file_widgets: {vae_name: {5b: [wan2.2_vae], "": [wan_2.1_vae]}}}
```

- File patterns are best first. A whole file name matches only that file, `*` is a wildcard,
  `!part` rules a file out, anything else is part of the path. Where the file depends on the
  model, they are keyed by a part of the model's file name (`""` is any).
- Model files are told apart by the family their name belongs to (`knowledge.family_detector`),
  not by these patterns: "flux" is in "flux2". Among several, one for the same job wins
  (edit for edit, high noise for high noise), then the plainest name.
- The picked model file decides the variant, and that the sampler settings.
- Leave `loader_nodes` out for a family that needs more than these three files. Under
  `loader: checkpoint` a role listed there is one the checkpoint lacks. Both are flagged.
- `tests/test_round_02528_port_loaders.py` holds what each family's official template loads,
  offers all those files at once, and expects each family to pick its own.

What a port can't do it puts in `flags`: a setting wired from another node (a link wins over
the widget, so setting that would do nothing), a file that is not installed or has several
candidates, a value outside the node's range (SDTurboScheduler's 10 steps), and what was made
for the old model (LoRA, ControlNet). The server ports a copy, so an error leaves the workflow as
it was.

## Talking to ComfyUI

`comfy/client.py` uses ComfyUI's own HTTP and websocket API, the one the browser uses;
there is no other dependency on ComfyUI. Checked live on 0.3.50, 0.6.0, 0.27.0 and
0.50.0.

- **No version checks.** A newer call is tried and falls back on the answer, so an old
  instance costs one 404. `_version_note` only names an untested version to the agent.
- **Routes go out under `/api`** (`_send` adds it). Every ComfyUI since 2024 serves them,
  and 0.50.0 logs a deprecation warning for the bare form. `/ws` and the static
  `/templates` files are not under it.
- **Draftsman picks the `prompt_id`** and records it before the request goes out
  (`on_queued`). Recorded from the result, a run in progress or abandoned by its caller
  looked like somebody else's job, and stopping it asked the user first.
- **Cancel is per job**: `POST /api/jobs/{id}/cancel` (0.26.0), else `/interrupt` with the
  id. With `--max-concurrent-workflows` more than one prompt can be running.
- **`/object_info` is re-read after a restart**: `/api/features` carries a
  `server_boot_id` (0.47.0), compared at most every 15 s. Without one the cache is
  refreshed as before, when validation finds an error.
- **`ExecutionBlocked` is not a failure.** A node that blocks its branch with a message
  (ExecutionBlocker) sends an ordinary `execution_error` event, then the rest of the graph
  runs and the job succeeds. The event names the first node *skipped*, not the one that
  blocked, and `/history` keeps nothing of it, so `blocked_nodes` comes from the
  websocket only.
- **V3 nodes report steps only in `progress_state`.** Every node passes through it as 0
  of 1, which is not a step count.
- **A background run waits for the tracker's socket** (`ProgressTracker.ready`, 2 s at
  most). Events sent before it is up are gone.

## Gotchas (hard-won; do not relearn)

- object_info is cached per process; file combos go stale when files are added -
  upload_image refreshes, validate_workflow refreshes.
- **Dynamic nodes** (text concatenators, switches...) declare dozens of
  optional widgets in `object_info` but the frontend serializes only the ones
  in use — a widgets_values shortfall there is normal. Never pad with `None`.
- **The frontend runs `.replace()` over every string widget at queue time**, so
  a `null` widget value crashes the editor even on connected/optional slots.
- **Seed control widgets are a name heuristic:** the frontend appends a
  `control_after_generate` widget after any INT literally named `seed`/
  `noise_seed`, even when the schema has no flag (`widgets.has_control_slot`
  mirrors this).
- **Never default any path off `Path.cwd()`** — MCP hosts launch servers from
  arbitrary/system directories. Session state lives under
  `~/.comfy-draftsman` (`DRAFTSMAN_SESSION_DIR` overrides).
- **object_info is multi-megabyte** — never return it (or a full combo list, or
  a raw safetensors header) to the model. Everything recurring must be capped
  or digested; full detail belongs to explicitly-requested tools
  (inspect/export/view).
- **Token discipline:** `edit_workflow` returns a compact delta by default
  (`summary=true` opts into the full graph); summaries clip long widget
  strings; guidance sentences are stated once per result, not per item.
- **The tool surface is the only budget paid unconditionally.** Descriptions
  and input schemas are re-sent on *every* request for the life of a session,
  whether or not any tool is called - a response payload is paid once, by the
  one caller who asked for it. So the cheapest place to explain a new behavior
  is the response of the gate that fires, not the docstring everyone loads.
  `server._trim_published_surface()` runs at import, after the last `@mcp.tool`.
  It does two things. It `inspect.cleandoc`s every description, because MCPServer
  publishes `fn.__doc__` raw and only Python 3.13+ strips docstring indentation
  at compile time - without this, 3.11/3.12 users pay ~650 chars of source
  indentation forever, and the surface measures differently per interpreter
  (**this is exactly how it was found: the ceiling test passed locally on 3.13
  and failed in CI on 3.12**). And it drops pydantic's auto-generated `title`
  from every published schema
  (`workflow_id` -> "Workflow Id", `<tool>Arguments`): ~13% of the surface for
  zero information, since the key it echoes sits right beside it. **Gotcha:** it
  reaches `mcp._tool_manager._tools`, a private SDK attribute, so it is wrapped
  in `contextlib.suppress` and returns a count - a rename costs tokens, never
  correctness, and `test_round18_tokens.py` is what notices. Safe because
  `Tool.parameters` is publish-only: argument validation runs off
  `fn_metadata.arg_model`, a separate schema nothing here touches (proven by
  `test_stripping_titles_did_not_break_argument_validation`, not assumed).
  **Gotcha for any ceiling test:** assert the *absence of indentation*, not a
  byte count, for anything that can vary by interpreter - a byte count that
  means something different per Python version is a gate that fails in CI only.
- **Every list a tool returns must be bounded, and per-item repetition is a
  bug.** This is the rule the 0.9.0 audit found broken in five places, so it is
  written down with its enforcement points:
  - *Findings* go through `server._cap_findings` (severity-sorted, errors never
    dropped) or `server._cap_lint` (advisory, straight cap). **Every** tool that
    returns findings uses one — `validate_workflow`, `diagnose_workflow`,
    `organize_workflow`, `port_workflow`, `run_workflow`, `save_workflow`.
  - *File and choice lists* are capped with a true `count` plus a hint naming
    the narrowing parameter: `catalog._apply_choices` (combos, 24),
    `list_models` (`_MODEL_FILES_CAP` 60, hint `search=`) and `list_templates`
    (`_TEMPLATES_CAP` 40, `_TEMPLATE_DESC_CAP` 110, hint `search=`). They are the
    same data — an instance with 400 LoRAs must not return 400 names just because
    the caller asked a different tool. **A cap without a count is a correctness
    bug, not just a token one:** `list_templates` returned a bare `list[:60]` out
    of ~450 templates, so a caller who found no match reasonably concluded the
    catalog had none. Search runs over the *full* record, not the clipped entry —
    otherwise the clip makes real matches unfindable.
  - *Folded schemas* are capped: `search_nodes(detail=True)` fills only the top
    `_DETAIL_SCHEMA_CAP` hits, since a schema is ~300-700 tokens each.
  - *A condition affecting N nodes is ONE finding* naming a few ids and counting
    the rest, with the full list in a `node_ids` field — never N findings. See
    `lint._overlap_findings` and validate's `node-disabled`. A pairwise report is
    quadratic: 20 co-located nodes once produced 190 findings identical in
    substance, and 52 produced 1,326 (~30k tokens in one response).
  - `tests/test_round18_tokens.py` asserts ceilings on all of the above, so a
    regression fails in CI instead of in a user's context window.
- **`ok` means "no errors", never "no findings".** `validate_workflow` and
  `diagnose_workflow` both gate on `level == "error"`. Using `not findings` (as
  diagnose once did) makes an informational note — a disabled node, a subgraph
  instance — report a healthy workflow as broken.
- **Subgraph fixtures must be realistic:** minimal hand-built defs without
  boundary links or inner `inputs` arrays behave differently from real
  exports — `tests/fixtures/subgraph_real_template.json` is the reference.
- **Subgraph edit ops** — editing subgraph definitions parses them into
  Workflow objects internally; nested definitions (depth > 1) raise
  NotImplementedError.
- **proxyWidgets** — removing an inner node may invalidate an older file's
  proxyWidgets overrides — a warning is returned in the op result.
- **MCPServer image returns must be a bare `Image` or a list element** — a dict
  that *contains* an `Image` (e.g. `{"image": Image(...)}`) is repr'd into text
  and never renders. `view_output` and `run_workflow`'s inline preview both
  return the **list** form `[{"meta": {...}}, Image(...)]` (a sibling meta dict
  carries dimensions/filename for text-only models). Never wrap an `Image` in a
  dict.
- **Partial-accept is not success.** ComfyUI can return **HTTP 200 with
  `node_errors`** (not 400): it queues the prompt, executes the still-valid
  subgraph, and drops the rejected nodes' branches. `queue_prompt` only *raises*
  on 400, so those node_errors ride back inside the 200 body;
  `run_and_wait` threads them onto the result and `run_workflow` downgrades
  `status` to `"partial"` with a loud `warning` (and `wait=False` surfaces them
  on the `queued` response). A run that touched only text-utility nodes in 51 ms
  otherwise looks like a clean success with mysteriously-empty outputs.
- **Big-int seeds survive save, not the host transport.** Python `json` keeps
  arbitrary-precision ints, so `save_workflow`/`export` write seeds like
  `17190566679778241971` exactly. If a seed reads back rounded
  (`...43000`) in a tool *response*, that is the MCP host's JS-side
  `JSON.parse` coercing >2^53 to a double — display-only, not in the saved
  file. Draftsman does not (and cannot) fix the host's number handling; never
  "correct" a seed to match a rounded readback.
- **Frontend-only behaviors are mirrored at submit (`to_api`/`run_workflow`), not
  in the saved graph.** The raw `/prompt` backend never runs the JS the browser
  does, so draftsman replays it for headless parity:
  - *Custom JS-widget inputs:* a pack can declare an input whose type is a bespoke
    string (`AUTOCOMPLETE_TEXT_LORAS`, `ZIPN_STYLE_GALLERY_BUTTON`) that its own
    frontend renders as a widget, not a socket. Schema alone can't tell it from a
    connection type, so it's recognized **per-instance**: an input the node did
    *not* serialize in its `inputs` socket array can only be a widget
    (`widgets._is_custom_widget`, gated on `socket_names`). Schema-only paths
    (fresh-node defaults, `add_node`) stay conservative — never infer a custom
    widget without instance context. When such an input is instead exposed as a
    widget-backed slot (carries a `widget` marker) and is unconnected, its value
    is treated as pack-specific JS state the raw API can't replay — `validate`
    blocks it with a `js-widget-input` error (with the remediation) rather than
    silently no-opping the branch (validate.py:388). This block is currently
    value-agnostic (it fires whether the stored value is a dict/list or a plain
    scalar); making it scalar-aware was deliberately not done because the live
    server rejected hand-serialized scalar values anyway — see the OPEN TODO. A
    generic tool cannot replay a pack's client-side JS; the honest outcome is a
    loud, actionable stop.
  - *`%date:FORMAT%` filename tokens:* substituted in `to_api` only (the saved UI
    doc keeps the literal token for the browser), and only in a `filename_prefix`
    widget, typed or fed by a PrimitiveNode. The frontend does this for the core savers
    and sends every other string as typed (checked with `graphToPrompt` in the live
    editor), so a token in a RegexReplace or StringConcatenate reaches the node.
    Custom savers get it too, since packs mirror the core behaviour in their own JS or
    Python. `.NET`-style tokens, longest first (`yyyy` before `yy`). See
    `model._substitute_filename_tokens`.
  - *Seed `control_after_generate`:* `run_workflow(roll_seeds=True)` re-rolls
    randomize/increment/decrement seeds before submit and **persists** the new
    value (so `inspect` reflects the run and increment advances). The API itself
    never re-rolls — a fixed seed repeats forever otherwise.
- **Combo-membership severity is confidence-gated.** A value absent from the
  `/object_info` snapshot blocks (error) only for on-disk file listings or core
  nodes (`python_module` not under `custom_nodes`); third-party nodes that
  repopulate combos client-side (wildcard/LoRA/style pickers) get a non-blocking
  warning. Keeps the "is this model installed" check strict without flooding on
  client-populated pickers. An **empty** list is a folder with no file in it, and
  ComfyUI rejects every value there, so it blocks the same way; only the two lists
  the editor fills itself are exempt (`validate._editor_fills`). A pack's empty list
  with a model file name in it is a warning. `validate_workflow`/`diagnose_workflow` also cap
  returned findings (errors always kept) for token discipline.
- **Display nodes are layout companions, not outputs.** `organize_workflow`
  treats Show Text-style and `PreviewImage`-style nodes as *companions*: they
  inherit the stage of the node they display and are glued directly beneath it
  (`annotate._companion_sources` + `apply_staged_layout(companion_of=...)`).
  Grouping them into a distant Output band made readers trace wires across the
  canvas to pair previews with samplers — the original layout complaint.
  SaveImage-style disk writers are NOT companions. An unwired display node
  falls back to its classified stage. Empty-latent canvas nodes classify as
  `inputs` (they're the resolution knob), so all user-tweakable things sit on
  the left edge.
- **Front-of-queue is additive, never destructive.** `POST /prompt` accepts
  `"front": true` — the prompt runs next after the current job; pending jobs
  stay queued. `run_workflow(front=None)` (default) refuses to queue when ≥2
  prompts are pending and returns `queue_busy` so the USER decides; it never
  clears/interrupts anything. The check is best-effort (an unreachable
  `/queue` never blocks a run) and happens before seeds are rolled, so a
  gated run doesn't advance increment seeds.
- **Long renders and paid partner-node jobs: `wait=True` times out the
  response, not the job.** The long-render pattern is
  `run_workflow(wait=False, front=False)` → poll `get_run_status` → `save_output`
  once it finishes — the only path that survives a render that outlives the
  response. `asyncio.timeout` in `client.run_and_wait` cancels the synchronous
  response, NOT the ComfyUI job: the run continues server-side and the render
  still lands in ComfyUI's output tree. If the prompt_id was lost mid-run, it
  is recoverable from `manage_queue(status)`'s `draftsman_submitted` map while
  the job is queued or running (it is recorded when the run is sent), and by a
  direct `/history/<prompt_id>` lookup after that. draftsman
  intentionally does NOT auto-convert a timed-out `wait=True` into a background
  run: the agent that called `wait=True` meant the synchronous contract, and
  auto-conversion would silently change the response it receives — same logic
  as front-of-queue never being destructive above. The recovery path is
  documented here rather than papered over. Trigger: rtome's 2026-08-07 report
  of a paid partner-node render that timed out on `wait=True` and initially
  appeared lost.
- **Muted/bypassed nodes are not validated, by design.** `to_api` drops mode-2
  (mute) and mode-4 (bypass) nodes, so their own widget values and unconnected
  inputs cannot break a run — and muting a branch is *the* standard way to
  disable it. `validate` reports each disabled node once as `info`
  (`node-disabled`) and checks nothing else about it; validating them anyway
  produced blocking errors that refused `run_workflow`/`save_workflow` for a
  graph whose prompt document didn't contain those nodes at all. What a disabled
  node does to its *consumers* is still checked, on the active consumer:
  `muted-input-source` (a mute never runs, so its consumer's input is left out) and
  `dead-input-source` (bypass is a passthrough, so a bypassed node with its own
  input unconnected forwards a hole and `to_api` silently drops the consumer's
  input).
- **The muted/dead-source check must cover OPTIONAL inputs too, not just
  required ones.** Round 21 added `muted-input-source`/`dead-input-source` but
  only walked `schema["input"]["required"]` — a node's required/optional split
  governs whether an input must be wired, not whether a *wired* source is real,
  and `to_api` drops a muted node's own entry from the API document regardless
  of which section declared the consumer's input. A live session muted a node
  feeding RES4LYF's `ClownsharKSampler_Beta.options_group` (`required: false`
  on a live instance) and got a clean `validate()` result, then a raw
  ComfyUI-side `KeyError` at `/prompt` time instead of a normal draftsman
  rejection. `_connected_source_finding` (validate.py) is now shared by a
  parallel walk over `optional` specs — skipping the required-only checks
  (`unconnected-input`, `js-widget-input`) that don't apply when a slot is
  legitimately allowed to be empty. Autogrow markers needed a second fix on top:
  the marker name is never a real socket (see the autogrow gotcha below), so
  neither the required nor optional by-name lookup ever reaches the actual
  synthesized sockets — `_autogrow_source_findings` walks them directly and is
  called from both the required and optional autogrow branches.
- **The API conversion fills what the browser fills (`widgets.named_for_api`).**
  A file saved before a node gained a widget is short. The browser fills the
  missing widgets from the schema at load, so a REQUIRED one missing from the
  draftsman `/prompt` document is a `required_input_missing` rejection of a file
  that runs fine in the browser (MoGeInference `refine_steps`, CurveEditor
  `curve`). Required widgets therefore get their schema default; optional ones
  stay omitted, because dynamic nodes legitimately leave unused ones out.
  CustomCombo is frontend-defined: saved as `[choice, index, option1, ...]`,
  and the browser sends `index` as the choice's position among the options
  (-1 if absent), which the backend returns as INDEX. The bundled blueprints
  (`/global_subgraphs`) are the reference for what the browser saves; the live
  integration test checks control slots against them. A raw length comparison
  is too noisy to assert: blueprints predate newer widgets.
- **A dead (bypassed) source is an error only on a REQUIRED input.** On an
  optional input or an autogrow socket `to_api` omits the input, exactly as the
  frontend does, and the run succeeds (a bypassed LoadImage on TextGenerate's
  `images.image1`), so `dead-input-source` is a warning there. Since 0.25.25 a
  muted source works the same way: `to_api` used to emit a reference to the
  missing node, but the frontend's `graphToPrompt` deletes such inputs. Neither
  kind counts toward an autogrow container's `min`, so `autogrow-underfilled`
  still catches a container left short.
- **Links inside a subgraph definition are objects, never arrays.** The frontend
  reads array links only when the graph says `version: 0.4`, which definitions
  never do; an array there loads as a link without an id and the subgraph opens
  unwired, with no error. `update_subgraph` writes objects (keeping `parentId`,
  the reroute) and `from_ui` converts arrays an older draftsman left. Check a
  change here in the real editor: `to_api` reads both forms, so tests and headless
  runs look fine either way.
- **Unknown slot and node keys are kept by allowlist (`_SLOT_KEYS`, `_NODE_KEYS`).**
  Never pass `widgets_values_named` through an edit: the frontend saves it next to
  `widgets_values` and prefers it on load by default (setting
  `Comfy.Workflow.NamedValuesRestore`), which would undo the edit.
- **`widgets_values_named` is read once, at import (`server._settle_named_values`).**
  A node that gained a parameter since the save has positions that no longer match the
  schema, while the browser restores it correctly by name. `widgets.realign_by_name`
  rebuilds the array only when the names the schema knows hold exactly the positional
  values in order: then nobody edited just one record, and no pack JS widget sits in the
  array (the rebuild would drop it and shift the saved file). A parameter added
  mid-list may make no value differ: its name is just absent from the saved names,
  which counts as drift too. Subgraph instances save names as well. Anything else that
  disagrees is reported in `value_conflicts` and the positional value stays. A schema
  whose `control_after_generate` is a string names that widget after it (`randomize`).
- **`socket_names` is required on every path that REBUILDS an existing node's
  `widgets_values`.** A pack's custom JS-widget input is only recognizable
  per-instance (`widgets._is_custom_widget`), so a slot walk without the node's
  declared sockets misses that widget entirely — and `named_to_widgets` then
  writes a *shorter* array, destroying the custom value and shifting every later
  one up a slot. `set_widget`, `get_widget`, `check_widget_value`, `to_api`,
  `apply_seed_control`, `_validate_nodes` and subgraph widget promotion all pass
  it. Schema-only contexts (fresh-node defaults, `add_node`) deliberately do
  **not** — never infer a custom widget without instance context.
- **Relocation covers every output kind; the inline preview does not.**
  `save_output` / `run_workflow(save_dir=...)` relocate images, gifs, videos and
  audio alike (a video render is exactly as stuck inside ComfyUI's output tree),
  but the inline thumbnail stays image-only because `downscale_image` needs a
  decodable still. Relocation needs *finished* files, so `save_dir` does not
  apply to `wait=False`; that returns `save_dir_ignored` naming the follow-up
  `save_output(prompt_id=...)` rather than silently dropping the request.
- **Display/output nodes overflow `widgets_values` on purpose.** ShowText,
  rgthree "Display Any", and preview nodes stash the text/data they display into
  `widgets_values` beyond their declared schema widgets. A count *overflow* on a
  node whose schema sets `output_node` is expected and suppressed (not
  `widget-count-drift`); a shortfall, or any mismatch on a non-output node, still
  reports.
- **ComfyUI's V3 io system declares five META types, and they are not values.**
  `comfy_api/latest/_io.py` defines `COMFY_MATCHTYPE_V3`, `COMFY_AUTOGROW_V3`,
  `COMFY_DYNAMICSLOT_V3`, `COMFY_DYNAMICCOMBO_V3` and `COMFY_MULTITYPED_V3`.
  Each is a schema marker the frontend expands into something else, so **each
  breaks a different draftsman heuristic that assumes a type string describes a
  value**. Two were found broken at once in round 20, so treat a new `COMFY_*_V3`
  as guilty until checked:
  - *MatchType is a wildcard.* `comfy_execution/validation.py` short-circuits
    `validate_node_input` to True whenever either end is a MatchType
    ("validation for this is handled by the frontend"), because such a node
    adopts whatever it is wired to. Core nodes use it — `ComfySwitchNode` is
    MatchType in *and* out. Treating it as concrete made `link-type-mismatch`
    fire on every wire touching a switch, and since that check gates
    `run_workflow`/`save_workflow`, it made any workflow containing one
    unrunnable and unsavable — including every bundled Krea-2 template.
    `model.MATCH_TYPE` + `types_compatible`.
  - *None of them is a widget.* A node routinely does NOT serialize a meta input
    into its `inputs` socket array (an autogrow node emits `value0..valueN`
    instead of its `values` marker; an unconnected MatchType slot is just
    absent) — which is exactly the shape `widgets._is_custom_widget` reads as "a
    pack's JS-rendered widget". Counting one invents a slot and shifts every
    later `widgets_values` entry. `widgets.is_v3_meta_type` matches the
    `COMFY_*_V3` shape rather than a fixed set, so a new core meta type can't
    silently reintroduce it.
  - `COMFY_MULTITYPED_V3` never reaches a type comparison — a MultiType input
    serializes as its comma-joined member types, which the union branch of
    `types_compatible` already handles. `COMFY_DYNAMICCOMBO_V3` **is** a widget
    and is handled separately (`widgets.is_dynamic_combo`); it is excluded from
    `_is_custom_widget` by the earlier `is_widget_input` check, not by the meta
    carve-out.
- **ComfyUI declares which inputs are widgets; believe it over the type name.**
  V3's `WidgetInput.as_dict` serializes `socketless` (the frontend draws a widget
  and never a socket) and `widgetType` (which widget renders a bespoke or union
  io type). `widgets.is_widget_input` honours both, ahead of any type-name
  reasoning — but **after** `forceInput`, which is the node author's explicit
  "draw a socket" and appears together with `socketless` on 7 inputs (a type
  whose class defaults to socketless, overridden per node). Note `socketless`
  is serialized as a real `false` too, so test truthiness, not key presence.
  Before round 21 these were ignored and 26 classes on a stock instance had a
  declared widget treated as a required connection socket: `ColorToRGBInt`
  (whose only parameter is a socketless COLOR) got a phantom socket, no widget
  value, and a *blocking* `unconnected-input` for a graph that was fine, and
  `TextOverlay` dropped `color` and shifted every later widget up a slot.
  `widgets.widget_kind` uses `widgetType` for value checks, since a union like
  `"FLOAT,INT"` names no single checkable kind.
- **An autogrow input is a growing socket LIST, and its API key is dotted.**
  `COMFY_AUTOGROW_V3` (66 inputs on a stock instance) declares only a *marker*
  plus a `template`; the real sockets are synthesized from `prefix`+index
  (`image0`…`image49`) or an explicit `names` list, with the first `min`
  mandatory. Three separate traps, all hit in round 21:
  - *The marker is not a socket.* Reported as an unconnected required input, it
    blocked 56 required markers on a stock instance. `validate` now checks the
    real requirement instead (`autogrow-underfilled`), and `lint` mirrors the
    exemption — lint contradicting validate is noise, and `save_workflow` nags
    about an unclean lint.
  - *The prefix is not the marker name* (`images` → `image0`). It must be read
    from the template, never derived.
  - **The prompt key is `{marker}.{slot}` (`images.image0`), not the bare canvas
    name.** Confirmed twice — from `parse_class_inputs`/`finalize_prefix`, which
    prefixes the marker id onto every expanded name, and independently from the
    frontend bundle, which builds each slot as
    ``{name: `${marker}.${slot}`, display_name: slot}``. Emitting the bare name
    does **not** error: the backend simply never matches it and the node runs
    with that input silently missing. `to_api` normalizes
    (`widgets.autogrow_api_key`), `connect` accepts either spelling, and an
    imported socket is never renamed — canonicalizing one would silently rewrite
    the user's file. **Gaps are legal**: the backend collects whichever names the
    prompt carries, so `image0`+`image2` runs as written and nothing needs
    renumbering.
  - `/object_info` names only the marker, so `get_node_info` expands the slot
    names (capped, `catalog._AUTOGROW_NAMES_SHOWN`) — without that they are
    undiscoverable and `connect` has nothing to aim at.
- **A remediation string must name an op that exists.** Every finding on a node
  inside a subgraph used to end "edit_workflow can't reach inside; rebuild flat
  to change it" — written before the `*_in_definition` ops landed and never
  revisited. `inspect_workflow`'s `subgraph_note` said the same. A live session
  read it, believed it, and hand-rebuilt a 14-node graph to change one wrong
  model path that `set_widget_in_definition` fixes in one call. `flatten`'s
  provenance now carries `definition` + `inner_id` (the exact arguments those
  ops take) and an `editable` flag that is honest about the limit —
  `subgraph_as_workflow` refuses both a nested node *and* any definition that
  itself contains an instance, so `editable` requires depth 1 **and** no nested
  instance. Only a genuinely unreachable node is told to rebuild flat. The ids
  ride on the finding as structured fields; the how-to sentence is stated once
  per result (`server._subgraph_edit_hint`), never per finding.
- **A subgraph definition's boundary inputs are not all connectable.** The
  instance node exposes only some as real sockets and `connect` addresses
  instance sockets, so `inspect_workflow` marks the rest `name (internal)`
  (`server._subgraph_summary(sg, wf)`; omit `wf` and nothing is claimed). The
  bundled Z-Image template declares six and exposes one — listing all six
  unqualified sent a session chasing a `value` socket that does not exist,
  while `edit_workflow`'s own error message listed the real ones. Two tools
  disagreeing about what a node has is worse than either being terse.
- **A lint that fires on correct work is worse than no lint.**
  `no-prompt-preview` walked only the encoder's upstream chain, so it missed a
  Show Text *tapped off* the generator's output (generator → display alongside
  generator → encoder). That is the more common hand-wired shape and shows the
  identical string — arguably better, since the display isn't in the path it
  reports on. `lint._has_text_display` accepts both. Callers who see a rule
  fire on work they know is right stop reading the rule.
- **Socket types are checked; COMBO is not a wildcard.** `model.types_compatible`
  is the single source of truth (case-insensitive, `*`/`ANY`/empty wildcards,
  comma-joined unions intersect) and is used by both `connect` (refuses a
  mismatch unless `"force": true`) and `validate`'s `link-type-mismatch` (error).
  Before round 19, `connect` treated `COMBO` as a second wildcard alongside `*` -
  a STRING wired into a converted combo widget passed local validation and was
  then rejected by ComfyUI's own executor at queue time
  (`return_type_mismatch`), which queues the prompt anyway and runs only the
  rest of the graph. `validate` did not check link types at all, so the same
  mistake arriving via `import_workflow` was invisible until the failed run.
- **`PrimitiveNode` and `Reroute` are real, authorable virtual nodes**, not
  merely tolerated ones. Both were already in `VIRTUAL_TYPES` (so `to_api`
  already inlined a primitive's value and traced through a reroute), but
  `add_node`'s installed-class gate only special-cased `NOTE_TYPES`, so
  `add_node(class_type="PrimitiveNode")` failed with "not installed on this
  instance" even though the class is a standard ComfyUI frontend concept. This
  blocked the correct idiom for "a value that adapts to and can cycle whatever
  it's wired to" (a dropdown, a checkpoint, a LoRA), forcing a same-type-only
  workaround.
  - **A primitive is typeless until connected** (`outputs[0].type == "*"`) and
    adopts its target's type on `connect` (`Workflow._mirror_primitive`,
    mirroring the frontend's `widgetInputs.ts #onFirstConnection`/`setType`,
    which is browser JS a headless author has no other way to replay). Verified
    against a real export: `outputs[0]` carries `{"widget": {"name": "steps"}}`,
    `title` becomes the mirrored widget's name, `widgets_values` is
    `[value, "fixed"]` for number/combo or `[value]` for STRING (the frontend's
    `addValueControlWidget` only fires for number and combo types -
    `widgets.primitive_takes_control`). Only an *unresolved* primitive (still
    `type == "*"`) adopts - one already bound keeps its type, so a second
    connect never silently retypes an in-use value.
  - **`set_widget` addresses a primitive by the mirrored widget's real name or
    the alias `"value"`**, plus `"control_after_generate"` - its slot names come
    from the GRAPH (what it mirrors), not from `object_info`, since a primitive
    has no schema of its own.
  - **Nothing else validates a primitive's value** - its consumer's widget slot
    is *connected*, so the consumer's own widget check is skipped (same as any
    other wired input). `validate._primitive_findings` is the one place that
    checks it, against every widget it drives (`Workflow.primitive_targets`,
    which sees forward through Reroutes) via the same `check_widget_value` used
    everywhere else - so the confidence gate (core enum vs. client-populated
    third-party combo) still applies. An unbound primitive (drives nothing) is a
    non-blocking `primitive-unbound` warning, not an error: `to_api` drops
    virtual nodes, so it cannot break a run, only waste a value.
  - **`apply_seed_control` rolls a primitive's control mode too**
    (`Workflow.roll_primitive_control`) - this is the only way a headless
    caller can cycle a COMBO across runs, since `control_after_generate` is
    applied by browser JS and the raw `/prompt` API never sees it. Faithful to
    the frontend including the parts that feel wrong: an index walk **clamps**
    at the ends of the option list (does not wrap), and randomize is uniform
    over the *option index*, not a value-weighted pick.
  - **Layout/annotate treat a primitive as a tweakable**: `classify` puts it in
    the `inputs` band (same reasoning as the empty-latent canvas node - it
    exists to be hand-set) and `_paint_knobs` colors it green. A `Reroute` is a
    display companion of its source (like Show Text/PreviewImage), not left to
    land wherever its rank happens to fall - it exists purely to shorten a wire,
    so stranding it elsewhere lengthens the very thing it's for.
  - **`_summary` only hides `NOTE_TYPES` links now**, not all of
    `VIRTUAL_TYPES`. Hiding every link touching a primitive or reroute made an
    authored primitive look unconnected in the very view used to verify it built
    correctly; a Note genuinely has no sockets, so it contributes nothing to
    hide.
  - `layout.estimate_size` has no schema for a virtual class and would flatten
    a 75×26 Reroute or a 300×160 multiline-STRING primitive into the generic
    "unknown class" box - `apply_layout`/`apply_staged_layout` skip it for
    anything in `VIRTUAL_TYPES` and keep the size construction already gave it.
- **`OutputSlot` round-trips a primitive's widget marker.** A real
  `PrimitiveNode` output serializes as
  `{"name": "INT", "type": "INT", "widget": {"name": "steps"}, "links": [...]}`
  (confirmed in the bundled `tests/fixtures/sdxl_simple_example.json`, which
  itself uses primitives to drive `steps`/`end_at_step`/both prompts). Before
  round 19 `OutputSlot` had no field for it, so `from_ui` silently dropped the
  marker on every workflow using primitives - including that bundled fixture -
  and the round-tripped `to_ui` primitive no longer named what it mirrored.
- **A custom output node's non-file return values were invisible.**
  `client._collect_outputs` (feeding both `run_workflow`'s `outputs` and
  `save_output`'s relocation) only ever harvested the four FILE keys
  (`images`/`gifs`/`videos`/`audio`). A node like `NH_SaveImagePath` that also
  returns `filenames`/`path`/`saved_count`, or a ShowText-style node returning
  `text`, had those values silently dropped - the caller had to go find the
  real save directory by reading the running ComfyUI process's command line.
  `client._collect_data_outputs` now harvests every OTHER key per output node
  into `run_workflow`/`get_run_status`'s `data_outputs` (omitted entirely when
  empty), value-clipped and total-budgeted the same way findings are capped
  elsewhere in this server - `FILE_OUTPUT_KEYS` stays the file-only source for
  relocation, untouched.
- **Family detection is anchored to the diffusion-model loader, and NEVER a
  LoRA.** `knowledge._model_refs` used to return every string widget matching
  a model file extension with no notion of which one names the diffusion
  model - a placeholder LoRA named `LTX23_The_Cook_….safetensors` on a
  MiniMax H3 graph outscored everything, and `organize_workflow` stamped LTX
  Video's CFG guidance onto a graph with no CFG node at all (a prior session
  hit the identical bug with an SDXL LoRA, explaining an old "the notes talk
  about SDXL checkpoints" complaint). `_model_refs` now tags each reference
  `primary` (`ckpt_name`/`unet_name`/…), `aux` (any widget name matching
  `lora|vae|clip|control_net|…` - can never name the diffusion model), or
  `other`. `detect_family_detail` scores `primary` refs first, only falling
  back to `other` if none match, and **never** considers `aux`. Variant
  matching (turbo/lightning/…) uses `primary_model_filenames` for the same
  reason - a LoRA named `…turbo…` must not select an unrelated base model's
  turbo notes. `model_filenames` (all roles) is kept for search/matching,
  where a LoRA name is a legitimate signal - only *detection* needs the
  narrower view.
- **`apply_staged_layout` does not position Note/MarkdownNote nodes - if
  `annotate` doesn't handle that itself, they land on top of the new
  layout.** A real session's 7 hand-written `MarkdownNote` nodes stayed at
  their old position while everything around them moved, producing 49
  overlapping pairs across 11 nodes - which `organize_workflow`'s own
  returned `lint` block then reported, meaning the tool shipped a layout it
  had already diagnosed as broken. `annotate()` is now four explicit phases:
  (1) lay out via `apply_staged_layout`, (2) `_park_foreign_notes` relocates
  ONLY human-authored notes that actually collide with something (one sitting
  in clear space was placed there on purpose and must not move) into a column
  left of the graph, (3) place generated notes above each band with `_wrap`
  columns sized to the note's REAL width (not a fixed 58 - the previous
  mismatch between the wrap width and the height *estimate* was a secondary
  contributor to the same overlap), (4) `layout.resolve_overlaps` sweeps
  anything still colliding (nodes only ever move down, never sideways, so it
  terminates and never undoes a band's x-position), and group bounds are
  computed LAST, from these final positions, via the shared
  `Workflow.group_from_nodes`/`group_bounding_for` helper `edit_workflow`'s
  `add_group`/`set_group` ops also call - a hand-made group and a generated
  one end up geometrically identical. If an overlap still survives all four
  phases, `organize_workflow` says so in a top-level `warning` instead of
  silently shipping it.
- **A note's `Safe ranges:` line must check the graph has the knob before
  claiming a range for it.** The line used to render unconditionally from
  whatever a family's guidance carried; a learned overlay whose `cfg` block
  is prose-only (H3: `{"note": "No CFG - guidance-distilled"}`, no numeric
  `min`/`max`) rendered the literal string `Safe ranges: CFG None-None, steps
  None-None.` - and the same code would assert a CFG range on any
  guidance-distilled chain (`BasicGuider`, `SamplerCustomAdvanced`) that has
  no `cfg` widget at all. `annotate._graph_knobs` collects the widget/input
  names actually present on a stage's nodes; each range clause now requires
  BOTH a real numeric `min`/`max` AND membership in that set, and a prose-only
  `cfg.note` is emitted as prose instead of a fabricated range. The output
  note is read from the output nodes' own declared input types
  (`_output_medium`: `IMAGE`→images, `VIDEO`→video, `AUDIO`→audio, mixed→the
  honest generic "files") instead of the old hardcoded "Finished images land
  here" on a video/audio workflow.
- **`force: true` on `connect` can create a socket `/object_info` never
  declared - a DIFFERENT case from the `js-widget-input` TODO below, and the
  two must not be conflated.** Some packs (rgthree's "Any Switch", dynamic
  collectors) build their inputs in frontend JS, so the schema declares none
  at all; `Workflow.connect` used to raise "has no input" BEFORE the `force`
  check ever ran, so there was no override. The `in_slot is None and force`
  branch (`model.py`) now creates the slot typed as the origin output's own
  type (there is no schema to check against) and links it - `to_api` emits it
  as an ordinary link and ComfyUI accepts it normally. This differs from
  `js-widget-input`: that block is a *declared widget-backed slot* whose
  VALUE is unreplayable pack-specific frontend state (LoraManager's active-tag
  resolution); this is a *missing socket* carrying an ordinary link. Confusing
  the two would either wrongly loosen the honest `js-widget-input` stop or
  wrongly re-block a working rgthree wire.
- **A curated `sources:`/`multiple_of:` value is a claim about a specific
  model, and a wrong one is worse than none.** Two new family-YAML fields,
  both opt-in and both scoped so a caller who threads no state gets the old
  behavior unchanged: `sources` (list of `{match, what, url}`, surfaced by
  `knowledge.matching_sources` into the Models note's "Where to get these
  files" list - checked reachable by hand before being committed, never
  synthesized; `record_learning`'s docstring documents the key so an agent
  can add one after verifying); `multiple_of` (the VAE/patchify structural
  alignment requirement, checked by `lint._resolution_alignment_findings`
  against a canvas node's width/height, naming the nearest legal value -
  never auto-rewritten or forced via an injected math node, since an odd size
  may be deliberate). `lint()`'s new `learned_dir` parameter **defaults to
  `None`, which skips the resolution check entirely** - this is a deliberate
  opt-out, not "no learned overlay so use the floor" - so no existing caller
  that doesn't thread `_config().learned_dir` through starts seeing the new
  finding just because a family YAML gains `multiple_of`. Only the three
  server.py call sites (`organize_workflow`, `lint_workflow`, `save_workflow`)
  pass the real configured path. Seeded `multiple_of` only where confirmed
  against a live schema step or a vendor's own docs (see the round-23
  changelog entry for which families and how); left unset for families where
  it could not be confirmed rather than guessed.
- **`output_node: true` does not mean "writes a file to disk" - a pack can
  set it on a pure text-producing node too.** Confirmed live against the
  exact reported MiniMax H3 workflow, post-fix: EA Nodes' `EA_LMStudio` (the
  vision-LLM prompt enhancer, three STRING outputs) declares
  `output_node: true` in its real `/object_info` schema - almost certainly
  for UI-preview reasons, not because it terminates the pipeline. `classify`
  used to trust the flag unconditionally (checked first, before the
  STRING-only-output → `prompt_build` heuristic could run), so this node and
  its companion Show Text boxes landed in the **Output** band - directly
  undermining round 23's own "prompt-building machinery gets its own band,
  early" goal. The `output_node` branch now also requires the node's outputs
  NOT be STRING-only (`_classify_by_schema`); a genuine terminal writer has
  no output slots at all (or a non-STRING one), so real save nodes are
  unaffected. Caught by re-running `organize_workflow` on the live reported
  workflow after the rest of round 23 landed, not by the fixture-based test
  suite - the fixture object_info doesn't happen to contain a node shaped
  like this. `tests/test_round23_reader_priority.py` now pins both the
  narrowed case and the still-must-still-work terminal-writer case.

- **Bypass is resolved the way the frontend resolves it, not by "first linked
  input".** `Workflow._trace_origin` mirrors `ExecutableNodeDTO.resolveOutput` /
  `_getBypassSlotIndex` (verified against the installed `comfyui_frontend_package`
  bundle): the same-index input first if type-compatible, then the first input whose
  type *equals* what the consumer's socket wants, then the first compatible one;
  linked-ness is never consulted, so an unlinked chosen input drops the consumer's
  input. The wanted type is the *consuming* socket's type, and each hop restarts with
  the forwarded input's own type. `_lg_valid` is litegraph's `isValidConnection`,
  deliberately not `types_compatible` (which has COMBO/MatchType rules the frontend's
  bypass lacks). Order is the stored `node.inputs` order, which is what the browser
  holds after loading.
- **Organize stages need graph position, not just the schema.** `classify` /
  `_classify_by_schema` decide from one node; `annotate._restage_by_graph` then
  moves routing nodes (`utilities/logic`) to their leftmost consumer's stage and
  pulls an IMAGE→IMAGE "post" node that is *not downstream of any sampling-stage
  node* back to its source's stage. It does nothing when the graph has no sampling
  stage (a pure image-processing graph is all post). A Prompt Building (STRING)
  node whose consumers are all Post or Output (a filename builder for a save node,
  a detailer's prompt) moves to that stage. Nodes no output node depends on
  (`_unused_nodes`, reverse walk from every `output_node`) go to an "Unconnected"
  band, unpainted and with no knob table; a graph with no output yet is left alone,
  and a class the instance doesn't know is never judged. `layout.apply_staged_layout`
  flows a stage's columns into rows at `BAND_WRAP_W`; when that would make a band
  more than twice as tall as wide (28 tall text nodes made one 11,700 px column),
  `_flow_rows` is retried at each cumulative column width and the squarest result
  wins. The Qwen 2.1 fixture is the acceptance case (canvas ≤ 2.5× its height).
  `layout="panel"` swaps the pipeline bands for Controls (green knobs, plus nodes
  with an unwired glossary knob: samplers, detailers) | Pipeline | Unconnected; the
  knob judgement still runs on the pipeline stage, so both layouts paint the same
  nodes. Panel puts model/VAE/encoder loaders in Pipeline (set once; LoRA loaders stay
  Controls), counts a `seed` only on a node that outputs NOISE/LATENT/IMAGE (an LLM's
  seed is set-once machinery), and ignores knobs the family pins. Knob table rows name
  their node once more than one node contributes, and a glossary name holding a
  non-number (a pack's `height` combo of Random/tall) is a different knob and is
  skipped. Core `Primitive*` nodes (category `utilities/primitive`) and the frontend
  `PrimitiveNode` get one row each, labelled by title. A knob the family guidance
  pins to its current value (`knobs.locked_value`: `min == max`; and only when steps
  are pinned too, a one-entry sampler/scheduler list and denoise 1 - most floors'
  one-entry lists are just Comfy's template default) gets no row; the note
  says "Fixed by the model" instead, because H3-Image's 6-step floor listed as
  editable invited a breaking edit. Technique notes marked `skip_for_distilled` (the
  LCM "burnt output from non-distilled settings" warning) are dropped when the family
  caps cfg at 1.
- **A note may quote a family as a reference, never the graph's own values as
  "tuned".** The sampling note compares the graph's steps/CFG to the family range
  and, when outside, says so and omits the base-model numbers.
- **Elicitation is best-effort and honest about it.** `_confirm` skips `elicit` when
  the client did not advertise the capability (or `DRAFTSMAN_ELICITATION=off`) and
  reports a dismissed dialog as `*_not_confirmed`, never as a decline.
- **Lint `no-prompt-preview` only looks at CONDITIONING producers.** A node with a
  `prompt` widget is not an encoder (LLM nodes have one).

- **A sweep never mutates the session workflow.** `server._run_sweep` rebuilds a
  fresh `Workflow` from `to_ui()` per variant and applies the ops with `_apply_ops`
  (the loop `edit_workflow` uses), so a variant's edits cannot leak into the graph the
  user is looking at. Seeds are applied to the API graph (every INT input literally
  named `seed`/`noise_seed`), not the workflow, for the same reason. Crop tiles are
  capped at 512 px per side and never rescaled: the point of a crop is the 1:1 pixels.
  A box with any float is a 0-1 fraction of each image (`imaging._pixel_box`), so it
  tracks the subject across resolutions; it is capped at 512 px around its centre.
  Each box gets its own square-ish sheet, since one row per run was unviewably tall.
  A run whose sampler came from ComfyUI's cache (`execution_cached`) is marked
  `sampling_cached`, because its `elapsed_s` timed only the nodes after the sampler.
  Sampler-object nodes (KSamplerSelect, SamplerLCM: output `SAMPLER`) are always
  cached and do not count; before 0.25.7 they marked every SamplerCustomAdvanced run
  as cached. `allow_invalid` skips the per-variant validate gate as it does for a
  single run. The crop guide comes back on every sweep, with the sweep's own crops
  drawn on it as numbered red boxes, so a wrong box shows before a second sweep.
  `sampling_s` (`ComfyClient._sampling_s`) is the comparable number: per sampler
  node, seconds per step between the first and last websocket `progress` tick, times
  steps. Model loads happen before step 1, so a queue shared with other families'
  jobs (model swaps) does not skew it; the sweep still marks such cells
  `shared_queue`. Detailer nodes count too, and a step counter that restarts (one
  detailer pass per face) starts a new segment. `node_s` gives each run's slowest
  nodes from the websocket `executing` start times (a node runs until the next one
  starts), so a face pass or a model load is visible per node.
  A run whose sampler calls the model more than once per step (heun, dpm_2,
  dpmpp_sde, seeds_2/3 ... `server._PASSES_PER_STEP`, read from ComfyUI's
  k_diffusion samplers) carries `passes_per_step` (sweep cells and single
  `run_workflow` results), so its 2-3x `sampling_s` is not read as a slow setting.
  `always_rerun` only compares runs that did not follow other jobs: after another job,
  an unchanged node re-running usually means that job evicted ComfyUI's cache, and
  is reported apart as `rerun_after_other_jobs`. `sweep.freeze=<node id>` runs only
  that node's ancestors once with a `PreviewImage` on its first IMAGE output, then
  rewires every cell to a `LoadImage` of the `[temp]` result (`_freeze_stage`), so
  random/LLM nodes above it cannot differ per cell. A `reference` with
  `always_rerun` nodes and no freeze gets `reference_warning`. `sweep.axes`
  (`{name: [{label, ops}]}`) is expanded by `_sweep_spec` into the cartesian
  product of variants before anything else runs: each cell's ops are every
  axis's ops in axis order, its label the axis labels joined by ` / `, so a
  3-subject x 3-shot matrix sends 6 op lists, not 9 copies. The 24-run cap
  applies to the product.
- **Every run carries `extra_pnginfo.workflow`** (`server._extra_data`), as the browser
  sends it: save nodes embed it and some nodes read it. A sweep cell gets its own
  variant with the driven seed written back (`_with_seed`), never the session graph.
- **Video strips need ffmpeg** (`imaging.video_strip`, found on PATH, run in a thread
  with a timeout). It is optional on purpose: no Python video dependency for one sheet.
  `SaveVideo` reports its mp4 under the `images` output key, so file type is decided
  by extension (`is_video`), not by key.
- **An unknown class is looked up before it is refused.** `_object_info_for` asks
  `/object_info/<class>` for names the cache lacks (edit, import), since a pack can
  appear with a ComfyUI restart mid-session. `search_nodes` has no name to ask for, so
  a miss re-reads everything, at most once a minute (`_STALE_SEARCH_S`).
- **A `set_widget` by `index` is checked when the position has a name.**
  `server._index_write_value` names the position (`_widget_names`: the pack's saved
  names, else the schema walk when `positional_mapping_plausible`) and runs the same
  check as a by-name write; on a subgraph instance `host_widgets` names the inner
  node. Only a position nothing names (pack state past the schema) stays raw. Agents
  reach for `index` whenever a summary shows bare value lists, so `inspect_workflow`
  prints `widget_names` beside them, inner subgraph nodes included.
- **Model files are matched by file name across subfolders.** Templates name files
  bare; `validate.listed_spelling` points a value at the one listed file with that
  name in a file combo (two in different folders: no guess), so `create_workflow`
  and `import_workflow` (`_resolve_subfolder_files`, reported as
  `model_paths_resolved`) and `set_widget` all land on the installed path.
- **A name-alike must be the same model family.** `validate._name_alikes` offers only
  files sharing the first word of the name and not detected as another family; names
  within one vendor differ by a word that decides what the model does.
- **`layout.min_height` mirrors LiteGraph's `computeSize`** (20 px per slot row, 24 per
  widget, 58 per multiline box), since the editor grows a node to it on load whatever
  size was saved. Packs whose JS adds widgets are listed in `_JS_MIN_H`, measured in
  the editor. Pack nodes count at most `MAX_WIDGET_ROWS` widgets: one that declares
  dozens usually hides them, and counting them made false overlaps in saved graphs.
- **A title sets a node's minimum width.** The editor widens every node but a Reroute to
  its title on load. `layout.title_width` estimates it from the title's length: at the
  measured average for layout, where the gutter absorbs the spread, and at the narrow end
  in `visible_box`, since the average reported overlaps in saved graphs that had none.
  `annotate` therefore titles nodes before it lays them out.
- **LoadImage takes paths its combo never lists.** The `image` combo holds only
  the input folder's root, but LoadImage's `VALIDATE_INPUTS` makes ComfyUI skip
  the combo check and test `exists_annotated_filepath` instead, which accepts
  `sub/file.png` (what `upload_image(subfolder=)` hints) and `file.png [output]`.
  `validate._annotated_upload` accepts both forms on any `*_upload` combo;
  a `..` or absolute path is still rejected.
- **ComfyUI ignores unknown input keys.** `/prompt` drops an input its schema
  lacks without a word, and so does `Workflow.from_api`. `import_workflow` on an
  API document lists them as `unknown_inputs` (dotted keys count by their root,
  LM JS inputs are known), the usual sign of a template built for another model.
- **`dead-end-node` lint.** A node with wired inputs and unlinked outputs that is
  not an output node never runs (ComfyUI executes only what reaches an output),
  so an unwired LoRA silently does nothing. validate stays quiet: the graph runs.
- **Multi-word `search_nodes`.** The full phrase ranks first; nodes matching
  only some of the words follow (more words first), and core nodes lead pack
  nodes at equal rank, so "face crop" reaches MediaPipeFaceLandmarker and
  CropByBBoxes even when a pack node's description holds the phrase. A node's own
  `search_aliases` count like its display name ("ckpt" is in no name or description),
  and deprecated nodes, which the editor's search hides, come last.
- **One websocket clientId per `run_and_wait`.** ComfyUI's `/ws` handler pops the
  socket's sid in its `finally`, so a socket that closes while a new one with the same
  `clientId` connects can remove the new one, and that run never sees its events.
  `run_and_wait` queues under a fresh uuid each call; the ProgressTracker keeps its
  own long-lived id.
- **An op key's type is checked once, up front** (`server._KEY_TYPES`), so handlers can
  use `int(op["node_id"])` and `op["title"]` as they are. A new op key needs an entry
  there; `test_no_malformed_op_raises` feeds every key of every op bad values. `null` in
  an optional key means "not given".
- **Edit batches are all or nothing.** `edit_workflow` runs the ops on a
  `copy.deepcopy` first; any failure returns `applied: []` and changes nothing, then
  the real apply runs. Before 0.25.5 the ops before a failure were kept, so a retry
  of the fixed batch re-added them and an earlier op's `ref` (scoped to one call)
  could not be reused. `copy_nodes` clones nodes from another session workflow
  (deep copy, new ids, links between copied nodes re-added by input name) and names
  each input that was fed from outside the copy and is now unwired. Every op's keys
  are checked before any op runs, and one error lists every malformed op (a batch
  with three wrong key names took three round trips). `name` and `from_slot` are
  renamed to `input` and `from_output` (`_alias_keys`) when the op takes the real key
  and not the alias. An `add_group`/`set_group` batch returns `group_warnings` from
  `lint.group_findings`: a group whose box holds no node centre, or two groups that
  partly overlap (full nesting is allowed).
- **Seed rolls stay inside the frontend's range.** The browser's randomize caps at
  `SAFE_INTEGER_MAX` = 2**50 (`widgets.FRONTEND_SEED_MAX`); a seed above 2**53 rounds
  when the browser loads the file, so `roll_seed_controls` and
  `roll_primitive_control` randomize no higher.
- **The banding score is a spectral line test, in color too.** `imaging.banding_score`
  averages the image down to one column profile and one row profile per RGB channel
  (linear, so the opponent colors red-green and blue-yellow come from the profiles;
  convert to `F` before the BOX resize or sub-level color shifts round away). Each
  profile is high-passed (9-sample mean), FFT'd, and the peak at 10-64 px periods is
  divided by the median of the bins 3-12 real bins away: a stripe is a sharp line,
  content a broad bump. Peak over the whole-spectrum median gave busy FIBO renders
  20-43; 8 px is every VAE's texture and peaks in clean renders. MOSS-Image SFT's
  banding is vertical COLOR stripes, ~48 per width (16 px at 768), invisible in
  brightness: the first version (grid-folded brightness in smooth tiles) scored a
  visibly banded SFT render the same as a clean one, and only seemed to work because
  it was tested at 2-4 MP, where SFT does not draw them. Thresholds (clean 1-7, banded
  12-16, `BANDING_VISIBLE` 8) come from the local MOSS and FIBO output folders; reference write-up of the
  artifact: huggingface.co/MATLOWAI/MOSS-Image-SFT-DeBand. A family whose VAE grain
  peaks at a fixed period sets `banding: {grain_period_px, grain_max}` in its YAML: a
  flagged score whose stripe is within 1 px of that period and under `grain_max` is
  reported as `banding_grain`, not `banding_stripe`. H3-Image's 16 px grain scores
  10-23 with nothing visible at 6x contrast; Krea2's scores 8-15 on snow, fur and
  similar texture, nothing visible at 4x.
- **The session store writes through.** `server._persist` runs after every mutating
  tool (create/import/edit/organize/port, and seed rolls), best-effort on `OSError`,
  because the MCP server is a per-conversation process and an in-memory-only workflow
  is gone when a conversation resumes. Do not add a mutating tool without it.
- **The schema-title strip must not touch parameter names.** `_trim_published_surface`
  skips the keys of a `properties` dict; popping every `"title"` key once deleted a real
  parameter called `title` while `required` still listed it.

- **Widget values map by POSITION, and pack JS can break that.** The frontend writes
  one `widgets_values` entry per `node.widgets` item, so a pack that adds a button or
  header widget (a null hole) or moves a widget (Identity Forge, older LoRA Manager
  toggles, easy promptLine) shifts every later value off its schema name. There is no
  general realignment: a survey of real saves found hole-skipping recovers too few
  nodes. `widgets.positional_mapping_plausible` instead DETECTS it, only when values
  outnumber slots: a null on a custom node, a value outside a non-file combo, or a wrong
  primitive type in a real slot. Missing files never count (uninstalled model, not
  misalignment), and core nulls stay `null-widget-value`. A misaligned node gets one
  `widget-layout-unmapped` error and no per-slot findings; by-name `set_widget` refuses
  it and points at `index`. Surplus values that map plausibly are pack state and are
  carried through a by-name set (`model.set_widget` appends the old tail).
- **A value of the wrong type is the evidence that values shifted.** When a pack
  update adds, drops or reorders parameters, the count check alone misses a same-count
  reorder (Flux2KleinEnhancer renamed its five floats) and only says "re-check" on a
  changed count. validate checks each mapped value's Python type against its widget
  (`validate.widget_type_problem`; a number or boolean in a combo of names counts too)
  and reports `widget-type-mismatch`, merged to one finding past two per node. Level
  follows ComfyUI's queue-time cast (`execution.validate_inputs` runs
  `int()`/`float()`/`str()`/`bool()`): castable is a warning (it runs, not as meant),
  uncastable is a headless error, since a JS-reordering pack still loads in the editor.
  `import_workflow` returns these and the drift warnings as `widget_drift`. Saved
  `inputs[].widget` names were surveyed as a realignment source and rejected: they also
  list JS-only widgets (LoadImage's `upload`, LoRA Manager's `text`).
- **Core link types are never JS widgets.** `widgets._is_custom_widget` treats a
  custom-typed input missing from a saved node as a pack JS widget, but a `MODEL`,
  `LATENT` or other `CORE_SOCKET_TYPES` input missing there is a socket the pack added
  after the save: it is reported unconnected instead of eating a widget value.
- **Resolution lives on more than the latent.** Size-tuned model patches (MODEL in,
  only MODEL out, own width/height: ModelSamplingFlux, JigsawHiRes, Krea2ModelSampling)
  take pixels; one fed a LATENT (JigsawHiRes's optional input) sizes itself from it and
  is skipped. `model-sampling-size-mismatch` traces each sampler whose `latent_image`
  comes straight from a canvas and compares the patches upstream of it, so a hi-res
  pass on an upscaled latent is never compared with the first pass; a patch at
  canvas/8 or /16 is named as latent units. `set_resolution` sets every active canvas
  and patch in one op (sweep variants included): a primitive-fed dimension sets the
  primitive, a computed one is disconnected, and a computed size node that also
  supplies the latent (Krea2's `Resolution`) is refused, since disconnecting its INTs
  would leave the latent at the old size. Every value is checked before anything
  changes, and a drifted node is written by name only when every value up to
  width/height fits its slot.
- **LM Randomizer and Pool save no name list.** Their values are a config dict, plus
  the `loras` list on the Randomizer. `widgets.LM_SAVED_LAYOUTS` names them, but only
  when the count and every value's type match, so a pack update that changes the
  layout falls back to the loud `js-widget-input` stop. With `roll_mode` "fixed" the
  Python runs the saved `loras`, so a headless run equals the browser's run.
  `validate` downgrades any headless-only error to info on a node that no output
  reaches (`executed_ids`), because ComfyUI prunes that node before it would run.
- **A saved widget-name list beats position.** LoRA Manager's JS writes
  `properties.__lm_widget_ids`, the exact name of each `widgets_values` entry (a
  hidden autocomplete-meta dict comes first). `widgets.saved_widget_names` trusts it
  only when it is a list of strings as long as the values; then `set_widget` writes
  by that name, validate skips the positional count/drift checks, and `to_api` takes
  those values for declared inputs, wrapping a list as `{"__value__": [...]}` the way
  the frontend does (ComfyUI would read a bare list as a link). LM executes from the
  `loras` list only (its Python drops `text`); the browser rebuilds that list from the
  text's `<lora:name:strength[:clip]>` tags on load. So a freshly added LM node gets
  the layout LM itself saves (`widgets.lm_fresh_widgets`: meta dict, text, `[]`), and
  `set_widget` keeps the two in step the way LM's `mergeLoras` does: setting `text`
  rebuilds `loras` (existing entries keep their state, text strengths win), setting
  `loras` appends missing tags to the text. `lastAccepted` in the meta dict is
  session-only autocomplete state LM strips on export, so it is dropped on every set.
  Nodes with a control_after_generate or dynamic combo still stop loudly.
  `all_slot_names` lists LM's text/loras names so `add_node` can set them at creation.
  The loader's optional `clip`/`lora_stack` (and the stacker's `lora_stack`) are not in
  object_info (its optional section is a `FlexibleOptionalInputType`); LM's
  `onNodeCreated` adds them with `addInput`, so `widgets.LM_JS_INPUTS` names them for
  `add_node` and `connect`.
- **`headless: true` findings block runs, not saves.** `js-widget-input` and
  `widget-layout-unmapped` mean the raw API can't carry the node, while the editor can;
  `save_workflow` filters them out of its gate, `run_workflow` and the sweep do not.
  Do not mark a finding headless if the editor would also break on it (a null string
  widget crashes the editor at queue time, so `null-widget-value` stays a save error).
- **Organize treats a saved node size as a minimum** (`layout._fit_size`). A pack's
  JS-drawn widget can be hundreds of pixels taller than `estimate_size` predicts.
- **A custom input type nothing outputs is a pack JS widget** (`widgets.is_unfed_custom_input`).
  `/object_info` can't say which bespoke types a pack's JS renders as widgets
  (`LORAS`, `AUTOCOMPLETE_TEXT_LORAS`, `RANDOMIZER_CONFIG`), but a type no installed
  class outputs can't be wired, so `add_node` gives it the frontend's widget-backed
  slot (`"widget": {"name": ...}`), not a bare socket that blocked save as
  `unconnected-input`. Its value stays out of `widgets_values` (pack JS state; the
  editor fills defaults for a short array). Known ceiling: a real socket whose
  producer pack isn't installed (Impact's `IPADAPTER_PIPE`) gets the marker too.
  A trimmed test fixture without the producer class trips this as well.
- **A link belongs to the input that claims it.** The frontend draws and queues a link
  from `inputs[i].link`; `link.target_slot` can go stale when a hand edit drops an
  input. `Workflow.from_ui` re-points the slot and `import_workflow` reports each
  repair under `link_repairs`; an unclaimed out-of-range link is reported, not guessed.
- **A collapsed node shows only its title pill**, above `pos` (pos.y - 30), so the
  overlap lint, `resolve_overlaps` and `nudge_overlaps` (all through
  `layout.visible_box`) ignore its expanded `size`.
- **`nudge_overlaps` slides each move to a clear spot.** A one-step move past the
  blockers could land on a third node and wait for the next pass; dense graphs ran
  out of passes and left moved nodes overlapping. Each move now slides right or
  down past every box it hits (at most one step per node) and takes the shorter.
- **A LoRA trained on another variant of its model is the commonest "bad LoRA".**
  A Base-trained character LoRA on MOSS SFT gave soft, cartoony faces. `validate_workflow`
  reads each live LoRA's `ss_base_model_version` (`/view_metadata/loras`) and warns
  `lora-base-mismatch` when it and the model file name different variant words of
  the same family (`lorabase.variant_mismatch`); no metadata or no variant word on
  either side stays silent. LoRA Manager names drop the extension (and a randomizer's
  `last_used` pick keeps its folder), so the server resolves them against the
  `loras` listing. LoRA Manager loads from its `loras` list only: an entry the text
  names but `active: false` silently does not load, so `set_widget` says so.
- **LoRA Manager's HTTP API has no per-name info route.** `list_models(metadata_for=)`
  finds the file with `/api/lm/loras/list?search=` (exact `file_name` match), then
  reads its Civitai record from `/api/lm/loras/metadata?file_path=`; `usage_tips` is
  a JSON string (`"{}"` when unset). Any failure means the pack is absent: say nothing.
- **`classify(default=...)`.** The public default stays "sampling"; organize passes
  `""` and lets `_restage_by_graph` place undecided nodes by their consumers
  (consumer-first, so config chains like Pool -> Randomizer -> Loader propagate).

## Remaining TODOs

Open:

- **[OPEN] Realign packs whose JS widgets sit in `widgets_values`.** 0.25.27 maps
  drifted nodes by `widgets_values_named` only when the schema knows every positional
  value. A pack with its own JS widget in the array is still only reported: rebuilding
  it needs to know whether the pack's current JS saves that widget by position.
- **[OPEN] VRAM floors for the unsourced families.** Most family YAMLs (every one
  without a `hardware:` block - grep the floor) correctly report nothing. The
  0.25.6 Comfy-Org families are template-default floors only: components and
  Comfy's defaults, which are rarely the tuned optimum. sd15 in particular was left out on purpose: no citable floor was
  found for it, and it runs comfortably on anything ComfyUI itself supports, so
  the verdict would never fire. Add one only from a source that states the
  number - `hardware.source` is a test-enforced requirement, not a convention.
  The accepted cost of the silence is that nothing nudges an agent to research
  them; each family YAML's `research:` directive is the mitigation.
- **[CLOSED in 0.15.0] `scripts/check-agents-md.ps1` does not exist.** `AGENTS.md`
  used to tell contributors to run it before pushing, naming a `scripts/` directory
  the repo has never had (and `pwsh` is not on the Linux CI runner). Resolved by
  dropping the command, not by adding the script: the checker is a machine-local
  maintainer tool. An instruction naming an operation the reader cannot perform
  costs more than no instruction - it burns a contributor's time proving the
  command is missing, and it trains the next reader to skip the whole section.
  If a public equivalent is ever wanted, it belongs in CI as a Python check over
  a committed denylist, not as a shell command in a doc.

- **[OPEN] `COMFY_DYNAMICSLOT_V3` is classified but never exercised.** It is
  excluded from widget inference like the other meta types
  (`widgets.is_v3_meta_type`), but **zero** inputs on a stock ComfyUI 0.29
  instance with ~3,700 classes declare one, so nothing here has been tested
  against reality — unlike `COMFY_AUTOGROW_V3` (66 inputs) and
  `COMFY_MATCHTYPE_V3` (36), which round 20/21 could verify. Its shape
  (`slotType` + a nested `inputs` dict, expanded under a dotted prefix) is close
  enough to autogrow that `graph/widgets.py`'s autogrow helpers are the model to
  copy. Do not implement it speculatively — wait for a pack that uses it, then
  verify against a real serialized node the way round 21 did. Re-checked
  2026-10-10 on a live stock instance: still zero.
- **[OPEN] Widget-backed custom-JS inputs stay a loud stop, by design.** Packs
  like LoraManager (`text` / `AUTOCOMPLETE_TEXT_LORAS`) and StyleStringInjector2
  (`gallery` / `ZIPN_STYLE_GALLERY_BUTTON`) expose an input as a widget-backed
  slot whose value is *pack-specific frontend JS state* (e.g. LoraManager's
  effective lora text is resolved client-side from the `active:true` entries at
  queue time). `validate` blocks these with `js-widget-input` (see Gotchas) and
  `to_api` can't emit them. A generic "just emit the scalar" fix was
  **considered and rejected**: on the live instance the server *rejected* a
  hand-serialized `text` until it was rebuilt from the active entries, so
  emitting a raw value would trade a loud, honest error for a silently-wrong
  render. A real fix needs per-pack resolution logic; 0.25.0 added it for the LM
  Lora Loader's `text`/`loras` pair only (see the saved-widget-name gotcha). The
  Randomizer and Pool followed in 0.25.14 (a known saved layout). Workaround for a caller that
  must run such a graph headlessly: connect the input to a plain-STRING source,
  swap in the pack's plain-STRING node variant, or run it from the ComfyUI
  frontend. (Code note: `validate` blocks on any widget-backed unconnected
  custom input regardless of value type; the surrounding docs' hint at
  value-awareness is aspirational, not implemented — see above for why.) Note
  this is the *widget-backed slot* case only; a custom input the node did not
  serialize as a socket at all is handled and now survives the write path too —
  see the `socket_names` gotcha above.
  - **Round 21 narrowed this precisely, and the boundary is now evidence-backed
    rather than assumed.** The blocked types carry **no schema flags at all** on
    a live instance — `AUTOCOMPLETE_TEXT_LORAS` (4 nodes), `RANDOMIZER_CONFIG`,
    `LORA_POOL_CONFIG`, `LORAS` are all bare `["TYPE", {}]`. Meanwhile the
    LoraManager nodes that *are* ordinary widgets declare
    `widgetType: AUTOCOMPLETE_TEXT_PROMPT` on a `AUTOCOMPLETE_TEXT_PROMPT,STRING`
    union, and round 21's `socketless`/`widgetType` rule picks exactly those up
    while leaving the four JS-state ones blocked. So the flags double as the
    discriminator: **flagged ⇒ the value is a plain widget value the API can
    carry; unflagged bespoke type ⇒ pack JS state.** Confirmed over 60 of the
    user's real saved workflows — the surviving `js-widget-input` blocks are all
    and only the unflagged ones. If a pack ever flags a genuinely JS-resolved
    input, that rule breaks and this becomes a real bug; there is no test that
    can catch it locally, so it is written here.
  - **Round 29 eased the cost without changing the verdict.** `js-widget-input` is a
    `headless` finding, so such a graph can be SAVED (the editor resolves the pack
    state) while `run_workflow` still refuses it, and `set_widget` by `index` can edit
    the raw pack value. Per-pack resolution for a headless run remains open.
- **[OPEN] `multiple_of` unset for wan, qwen_image, krea2.** Round 23
  investigated all three: LTX's 32 came from Lightricks' own docs, and
  sd15/sdxl/sd35/flux came straight from their empty-latent node's own live
  `/object_info` step (8 or 16) - but WAN's ComfyUI tutorial docs don't state
  a divisibility requirement, and neither qwen_image nor krea2 have a
  dedicated empty-latent node in the trimmed test fixture to check against a
  live schema. Chroma got `16` anyway on strong architectural inference
  (explicitly FLUX-schnell-derived, reuses FLUX's own VAE file) but is flagged
  as inferred, not schema-verified, in its own YAML comment. Verify each
  against a live instance's `/object_info` (whichever Empty*LatentImage/Video
  node the family's template uses) or the model's own release notes before
  adding - do not guess from general video-DiT conventions. Re-checked 2026-10-10:
  the families' YAMLs still name no latent node, and the live widget steps
  (EmptyLatentImage 8; EmptySD3LatentImage / EmptyHunyuanLatentVideo 16) say what the
  editor allows, not what the model needs - so still open.
- **[OPEN] Face-likeness scoring for sweeps.** Reported 2026-11-24: reference-identity sweeps (turnarounds, character sheets) want per-cell similarity to the reference so cells rank without eyeballing. The reporter did it in ~50 lines with insightface buffalo_l ONNX files (SCRFD det_10g + ArcFace w600k_r50) on onnxruntime CPU. Report head yaw (nose offset from the eye midpoint / eye distance) beside it, since similarity alone rewards copying the reference pose. Deferred: it adds onnxruntime as an optional dependency and model-file discovery under models/insightface; design it as an optional extra (`score="face"`) that says nothing when the models are absent. Also deferred from the same report: sweeps above 24 runs and background sweeps.
- **[OPEN] `diff_workflow` to show what changed between two workflow revisions.** Reported as Nice-to-have 3: callers currently export → hand-diff JSON to see what moved. A `diff_workflow(a, b)` returning added/removed/changed nodes + edges (bounded, like the rest of the surface) would replace that. Deferred from round 26; design the output shape to stay under the tool-surface token ceiling.
- **[OPEN] Elicitation on the 2026-07-28 protocol.** mcp 2.x carries elicitation in an `InputRequiredResult` round-trip on that protocol, and `ctx.elicit` raises `NoBackChannelError` there, so `_confirm` takes its documented fallback (`*_confirmation_required` + the explicit confirm flag) even for an eliciting client. Pre-2026 handshakes (`initialize`, what clients send today) still get the dialog. The native path is a resolver (`Annotated[ElicitationResult[...], Resolve(fn)]` returning `Elicit(...)`), but each gate decides *whether* to ask deep inside the tool (paid nodes, foreign queue jobs, existing file), so it means lifting those checks into resolvers. Do it when a client negotiates 2026 by default.

Recently closed:
- **[DONE, 0.21.0] MCP 2.x port.** `mcp>=2.3,<3` (`MCPServer` replaces `FastMCP`; result and annotation fields are snake_case). The ceiling stays: a major can break a module-scope import, as 2.0.0 did to 0.15.0.
- **[DONE, round 29 / 0.20.0] Widget-mapping plausibility, organize staging/knobs/sizes,
  learned-note history.** See `CHANGELOG.md` 0.20.0 and the Gotchas entries above.
  Also closed: **`api_node` detection verified live** (2026-10-10: partner classes
  on a stock instance carry `api_node: true`, so the field, not the category
  fallback, carries the spend gate).
- **[DONE, round 26] Validation fixes + token-surface trims.** Closed 8 of 11 reported items after direct validation (the other 3 were real but deferred — see Open above). Implemented: `model._as_dict` coercion so string-serialized UI dicts (`properties`/`flags`/`extra`/`config`) no longer crash `organize_workflow` (`'str' object has no attribute 'get'`); `run_workflow` now hard-rejects `save_dir` on a `wait=False` run with `status:"invalid"` (previously it silently ignored `save_dir` and a background run's files were unreachable); `run_and_wait` surfaces the queued `prompt_id` on timeout instead of raising and losing it; `export_workflow_json(path=...)` writes the JSON to a file and returns `saved_to` instead of embedding the graph; `import_workflow(file_path=...)` reads a local `.json` file; `node_summary` exposes `widget_count`/`input_count`; `combo-value-unlisted` demoted from `warning` to `info` (it was noise on valid custom-client combos); `edit_workflow` docstring documents the `group_id`/`color` shape. **Behavior change to note:** `save_dir` + `wait=False` used to be a silent no-op and now errors — callers that passed both must switch to `save_output(prompt_id=..., dest_dir=...)` after `get_run_status` reports success. `refresh_node`, `diff_workflow`, and the MCP 2.x port are tracked as Open TODOs.


- **[DONE, round 23] Family detection anchored to the diffusion model;
  organize_workflow overlap fix; reader-priority reorganization; layout/group
  edit ops; force-socket creation; knob cards; curated sources; resolution
  alignment.** From a live bug report building a MiniMax H3 R2V+Voice
  workflow (`organize_workflow` claimed the graph was LTX Video from a
  placeholder LoRA's filename, and shipped a layout with 49 overlapping node
  pairs it had already diagnosed as broken in its own returned lint) plus a
  separate design review of the default organization itself. See the Gotchas
  above for the mechanics of each; summary:
  - `detect_family` now scores only the diffusion-model loader widget
    (primary refs), never a LoRA/VAE/CLIP filename (aux refs) - see the
    family-detection gotcha above.
  - `annotate()` restructured into four ordered phases (layout → place notes
    → resolve overlaps → group bounds from final positions) with a new
    `layout.resolve_overlaps` sweep and a park-only-if-colliding pass for
    human-authored notes - `organize_workflow` never again ships a layout its
    own lint has flagged as broken; it says so in a `warning` if one survives.
  - `_note_text`'s `Safe ranges:` line and output-medium line are now graph-
    aware (`_graph_knobs`, `_output_medium`) instead of asserting whatever a
    family's guidance carried regardless of what's actually on the canvas.
  - `edit_workflow` gained `set_pos`/`add_group`/`set_group`/`remove_group` -
    the reported session's #1 pain point was no way to fix layout without
    `export_workflow_json` → hand-edit → re-`import_workflow`, the single
    largest token cost of that session. Docstrings were compressed to hold
    the tool-schema token ceiling despite the four new ops.
  - `Workflow.connect(force=True)` can now create a socket `/object_info`
    never declared (rgthree's Any Switch and similar frontend-JS-built
    inputs) - distinct from the `js-widget-input` TODO below; see the gotcha.
  - Default organization reorganized from six pipeline-order bands into seven
    reader-priority bands (Inputs, Prompt Building, Models & LoRAs,
    Conditioning, Sampling, Post-Processing, Output): an unwired encoder
    prompt box (the classic hand-typed box) now lives in the leftmost Inputs
    band instead of a middle "Conditioning" band, while a multi-step prompt-
    building pipeline (wildcard bank → concatenator → LLM step) stays
    together in its own band even when its root producer is itself unwired.
  - New `graph/knobs.py` + `knowledge/techniques.yaml`: every note now
    renders a markdown table of that band's editable knobs (current value,
    live-schema range/choices, a tradeoff sentence) plus any matching
    technique's tradeoff (EasyCache/TeaCache, SageAttention, TorchCompile,
    FreeU, LCM/Lightning/Hyper) - range/choices always come straight from
    `/object_info` via the same cap `get_node_info` uses, never invented, and
    a wired knob is shown as `(wired)` with no claim made.
  - `knowledge.matching_sources` surfaces a family's curated model-file
    download links into the Models note - never synthesizes a URL; two
    families seeded with URLs verified reachable before commit.
  - New `resolution-not-aligned` lint check for families with a confirmed
    alignment requirement (`multiple_of`), gated behind `lint()`'s
    `learned_dir` parameter so no untouched caller starts seeing it.
- **[DONE, round 22] Optional-input muted-source check, queue attribution.**
  From a live Chroma-HD-Flash troubleshooting session's bug report (one real
  bug, several UX gaps; two reported items were host/ComfyUI behavior, not
  draftsman defects). See Gotchas for the muted/dead-source mechanics. Also:
  `get_node_info`'s "not installed" error now suggests installed lookalikes
  (a live report hit `SigmasRescale` vs. the real `Sigmas Rescale`, with a
  space); `manage_queue(status)`/`get_run_status` now attribute prompt_ids this
  process itself queued via `run_workflow` (`draftsman_submitted` /
  `workflow_id`), closing the "was that timeout my run or the user's queue"
  ambiguity; `list_models` names `get_node_info` as the loader-specific escape
  hatch when a search comes up empty (a loader node can scan folders beyond
  the standard type-to-folder mapping); `run_workflow`'s docstring names the
  text-only-caller path (`return_preview=False` + `save_dir`) explicitly. Full
  writeup in the CHANGELOG, including what was deliberately NOT changed and why.
- **[DONE, round 21] Widget flags + autogrow authoring.** Closed four of round
  20's five open TODOs, two of which rested on a premise that turned out to be
  false — a reminder to re-check a TODO's *claim* before implementing around it:
  - *"No flag in `/object_info` distinguishes a widget from a socket."* There are
    two, `socketless` and `widgetType`. Using them fixed 26 classes.
  - *"Core autogrow nodes declare their full slot range up front, so connecting
    works."* They declare only the marker; connecting was impossible and the
    marker was reported as an unconnected required input.
  - *"Nested primitive chains are unhandled."* They are **unrepresentable** — a
    `PrimitiveNode` has no inputs at all, so `connect` refuses by name with the
    available list. Better than resolving it would have been; closed, not built.
  - *"`roll_primitive_control`'s randomize should maybe be value-weighted."*
    Decided WONTFIX: it mirrors the frontend's `addValueControlWidget`, which is
    index-uniform, and a combo with uneven option counts per category has no
    defensible notion of "fair". Matching the frontend IS the correct behaviour,
    so this was never pending work.

    Measured over 60 of the user's real saved workflows: 15 blocking false errors
    removed (`unconnected-input` 24→10, `js-widget-input` 16→15, lint
    `unconnected-input` 30→24) with every other finding count unchanged —
    `missing-node-class` 176, `invalid-combo-value` 87, `null-widget-value` 32,
    `out-of-range` 1 — and every surviving error verified genuine.
- **[DONE, round 20] V3 meta types + honest subgraph remedies.** From a live
  session that logged its snags while building a Krea-2 + LM Studio workflow;
  three of seven were real, two more surfaced while verifying those.
  `COMFY_MATCHTYPE_V3` was treated as a concrete type, so every wire touching a
  core `ComfySwitchNode` raised a blocking `link-type-mismatch` and made the
  bundled Krea-2 templates neither runnable nor savable; the V3 meta types were
  being counted as custom JS widgets and shifting `widgets_values`; every
  subgraph-inner finding claimed `edit_workflow` couldn't reach it (false — and
  the direct cause of a 14-node hand-rebuild); `inspect_workflow` listed
  unreachable boundary inputs as if connectable; and `no-prompt-preview` fired
  on graphs whose Show Text was tapped rather than inline. Plus `list_templates`
  silently dropping ~390 of ~450 templates. See Gotchas for the mechanics;
  `tests/test_round20_v3_types_and_subgraph_edits.py` pins all of it. Three
  reported items were **not** defects and were deliberately not "fixed" — the
  CHANGELOG's *Not changed* section records why, so they don't get relitigated.
- **[DONE, round 19] PrimitiveNode/Reroute authoring, socket type checking, data
  outputs.** From a live session that hit three walls building a
  character-cycling workflow, plus one found in the ensuing audit: `connect`
  treated COMBO as a wildcard (a STRING wired into a converted combo widget
  validated clean, then silently partial-ran on the live server);
  `PrimitiveNode`/`Reroute` were in `VIRTUAL_TYPES` but unauthorable via
  `add_node`, blocking the one correct idiom for a value that mirrors and can
  cycle a dropdown; `run_workflow`/`get_run_status` only ever surfaced FILE
  outputs, dropping a custom node's other return values entirely; and
  `OutputSlot` silently lost a primitive's widget marker on every save
  round-trip, including in the bundled SDXL template. All four fixed - see
  Gotchas for the mechanics. Net tool-schema cost went DOWN (~19.6k vs ~20.0k
  chars) despite the new capability, by collapsing `edit_workflow`'s five
  near-duplicate `*_in_definition` doc lines into one rule.
- **[DONE, round 18] Token efficiency** — `lint`'s overlap report collapsed from
  one finding per overlapping *pair* (quadratic: 1,326 findings / ~30k tokens on
  a 52-node graph) to one finding for the set; `save_workflow`/
  `organize_workflow`/`port_workflow` now cap their findings like the other
  tools (~35k → ~5.4k tokens on a messy graph); `list_models` and
  `search_nodes(detail=True)` capped; the `node-disabled` note collapsed to one
  finding. Plus two bugs: `_cap_findings` could return more than it received with
  a false "…0 more omitted" marker, and `diagnose_workflow`'s `ok` flipped on a
  purely informational finding. Ceilings pinned in
  `tests/test_round18_tokens.py`.
- **[DONE, round 17] Repo-audit remediation** — `set_widget` no longer destroys
  a neighbouring widget's value on pack nodes with custom JS-widget inputs
  (`socket_names` threaded through the whole write path); muted/bypassed nodes
  no longer emit blocking validation errors, with the new `dead-input-source`
  check covering what bypass actually breaks; relocation covers video/audio, not
  just images; `save_dir` on a background run says so instead of no-opping; the
  Comfy Registry degrades to a structured error instead of throwing away a
  diagnose's local findings (and resolves concurrently); import parse failures
  are actionable and API prompts with non-numeric node ids import; session
  writes are atomic; `detect_family` stopped rebuilding its YAML index per
  model reference. See the CHANGELOG for the full list.

- **[DONE, round 14] Layout companions + queue etiquette** — display nodes
  (Show Text / PreviewImage) glued beneath their source instead of a far-away
  Output group; empty-latent canvas nodes moved to the Inputs band;
  `run_workflow(front=...)` queue-busy gate and front-of-queue submits;
  `get_run_status` partial-accept detection (the round-13 `[MAYBE]` — the
  stored history entry's submitted prompt vs `outputs_to_execute`).
- **[DONE, round 13] Live-testing fixes** — `view_output` list-form image return
  (was a dict-wrapped `Image` that never rendered); partial-accept `node_errors`
  surfaced through `run_and_wait`/`run_workflow` (was a silent "success" with
  empty outputs); `widget-count-drift` suppressed on display/output nodes;
  big-int seed rounding traced to host transport (saved files are exact). See
  Gotchas.
- **[DONE, round 12] Headless API-submission parity** — custom JS-widget input
  serialization, `%date:%` token substitution, seed `control_after_generate`
  re-roll, case-insensitive connect, epsilon-`min` step alignment, and
  core-vs-custom combo severity (see Gotchas). All had been failing silently for
  custom-node-heavy workflows driven through `run_workflow`.
- **[DONE] Edit inside subgraph definitions** — flattening covers
  run/validate/export; targeted edits of definition internals are implemented
  (parsed into Workflow objects internally). Nested definitions (depth > 1)
  raise NotImplementedError.
- **[DONE] `step` constraint on INT/FLOAT widgets** — surfaced by
  `get_node_info` and enforced by validation during set_widget/add_node ops.
- **[DIAGNOSTIC ADDED] Inner nodes omitting `inputs` arrays** — lint checker
  detects missing `inputs` arrays on subgraph definition inner nodes and
  reports them as a diagnostic (with the node id and definition uuid); a
  synthetic fallback would still guess wrong, so this is surfaced rather than
  silently fixed.
