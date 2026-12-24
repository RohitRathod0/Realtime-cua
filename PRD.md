# Realtime computer-use agent — PRD (Scogo AI challenge)

Dec 20, 2026 · @Rathod Saab

## Overview

Build a voice-driven computer-use agent that watches the screen, listens continuously and acts in under 1 second from the end of a spoken instruction, then prove the gain with a benchmark against the standard sequential loop using the same model.

**Context.** Karan Singh (Co-founder & CTO, Scogo AI) posted this as the hiring problem for a paid engineering internship. Submission = GitHub repo + working demo + findings, sent by DM.

**The problem with today’s agents.** Most computer-use agents run one step at a time: capture screenshot → send to model → wait → execute → repeat. Every stage waits on the one before it, so latency adds up and the agent is blind while the model thinks.

**Our approach.** Split perception, listening, inference and execution into four concurrent loops that share state instead of waiting on each other. All latency gains must come from the system design, not from a different model.

**What the reviewer will judge.** How the build handles the four hard problems he named: back pressure (30 FPS in, \~2 FPS processed), the UI changing while a click is being generated, the user changing the instruction mid-sentence, and staying aware without burning inference credits.

## Success metrics and latency budget

The headline target is median end-of-speech → first action under 1,000 ms, with min/max reported honestly even if the max misses.

| Metric | Definition | Target |
| --- | --- | --- |
| Action latency (median, min/max) | Speech-to-text end-of-utterance event → first input event fired by executor | median < 1,000 ms |
| Task success rate | Scripted task reaches its verified end state | ≥ baseline |
| Stale-action rate | Commands dropped by the staleness check ÷ commands generated | Reported, with a non-zero count on the “UI changes” task |
| Wrong-action rate | Actions executed on the wrong target | 0 on the scripted suite |
| Cost per task | Input + output tokens per task, and model calls per task | Lower than baseline |
| Frames dropped | Captured frames never sent to the model | Reported |

**Latency budget (pipelined path, ms)**

| Stage | Budget |
| --- | --- |
| Final speech-to-text partial after end of speech | 150 |
| Frame already in slot (capture runs in parallel) | 0 |
| Encode + send request on a warm connection | 60 |
| Model time to first token | 400 |
| Stream until first command is complete JSON | 200 |
| Validate + staleness check + execute | 40 |
| **Total** | **850** |

The sequential baseline pays capture, full model response and execution one after another, so it is expected to land around 2–4 s per step.

## Scope and non-goals

The build is a single-machine prototype that drives one dedicated Chrome profile window on Windows, with voice input and a reproducible benchmark.

**In scope**

- Screen capture of one window or monitor, local change detection
- Streaming speech-to-text with partial transcripts and end-of-utterance events
- One multimodal model behind one client module, streaming output
- Action set: `click`, `double_click`, `type`, `key`, `scroll`, `wait`, `done`
- Sequential baseline agent and pipelined agent sharing the same model, prompt and action set
- Benchmark harness, results table, demo video

**Non-goals**

- No model training, fine-tuning or model swaps between the two agents
- No multi-monitor, mobile or remote-desktop support
- No WebRTC: capture and agent are on the same machine, so it adds latency and complexity for no gain (the README explains this choice)
- No UI for the agent beyond a terminal log and an optional on-screen overlay
- No long-horizon planning or memory across tasks

**Safety constraint**

The agent acts only inside a dedicated Chrome profile window: capture is cropped to that window, and any input outside its rectangle is rejected. Irreversible actions (submit, send, delete, purchase) require a final transcript, never a partial one.

## Architecture

Four asyncio tasks run in one process and talk only through a shared `AgentState`; no loop ever awaits another loop’s work.

```text
  screen (30 FPS)            mic (16 kHz)
       |                          |
  [observe]                  [listen]
  change gate                streaming STT
       |                          |
       v                          v
  latest_frame slot  <---  AgentState  --->  intent (text, version, final?)
  (frame_id, ts,            |  state_changed event
   marks, elements)         v
                         [infer]  -- one stream in flight, cancellable
                            |  parse commands as they complete
                            v
                       actions queue (cmd, frame_id, intent_version)
                            |
                         [execute]  -- validate, staleness check, resolve mark -> coords
                            v
                       mouse / keyboard
```

**Shared state (`AgentState`)**

| Field | Writer | Readers | Notes |
| --- | --- | --- | --- |
| `latest_frame` | observe | infer, execute | Single slot, overwritten; holds `frame_id`, timestamp, image, element marks |
| `intent` | listen | infer, execute | `text`, `version` (int, bumped on meaningful change), `is_final` |
| `state_changed` | observe, listen | infer | `asyncio.Event`; set on meaningful frame change or intent change |
| `inflight` | infer | infer | Handle to the running model stream, so it can be cancelled |
| `actions` | infer | execute | `asyncio.Queue`; each command tagged with `frame_id` + `intent_version` |
| `metrics` | all | benchmark | Timestamped events written to a JSONL trace |

**Loop responsibilities**

1. `observe`: capture at up to 30 FPS, downscale, compare with the last *accepted* frame, and only on a meaningful change write the slot, rebuild element marks and set `state_changed`.
2. `listen`: feed mic audio to streaming speech-to-text; on each partial, update `intent.text`; bump `intent.version` only when the normalised text changes meaningfully; mark `is_final` on end of utterance and set `state_changed`.
3. `infer`: wait for `state_changed`; skip if there is no active intent; cancel the in-flight stream if the intent version moved; otherwise start a stream with the newest frame + intent; push each command the moment its JSON closes.
4. `execute`: pop commands; drop any whose `intent_version` is old; run the staleness check; resolve the element mark to current coordinates; fire the input event; log timing.

The sequential baseline reuses the same capture, model client, prompt, parser and executor, but calls them in a plain `while` loop.

## Design decisions for the four hard problems

Each of the reviewer’s four questions gets one mechanism, one config knob and one benchmark task that proves it.

### 1. Back pressure (30 FPS in, \~2 FPS processed)

- No frame queue anywhere. `latest_frame` is a single slot that is overwritten; old frames are dropped by design and counted.
- Change gate: downscale to 64×36 grayscale, mean absolute pixel difference vs the last accepted frame; accept if above `FRAME_DIFF_THRESHOLD` (default 0.02). Cursor-only and caret-blink changes fall under the threshold.
- At most one model stream in flight. A new `state_changed` while a stream runs does not queue a second request: `infer` picks up the newest slot when it next loops.
- Proof: log captured vs accepted vs sent frames per second.

### 2. UI changes while the model generates a click

- Set-of-marks: before sending a frame, draw numbered boxes over clickable elements (from Windows UI Automation only; there is no OCR or contour fallback: if UI Automation returns no elements, `marks_empty` is traced and the frame is skipped) and send the element list with it. The model outputs `click(mark=14)`, never raw x,y.
- The executor resolves mark 14 to coordinates from the **current** frame’s element list at execution time, matching by role + label, not by number alone.
- Staleness check before every click: compare a 64×64 crop around the target in the current frame with the same crop from the frame the model saw (`frame_id`). If the difference exceeds `CROP_DIFF_THRESHOLD` (default 0.10, tuned in Phase 3) or the element cannot be re-found, drop the command, log it as stale and set `state_changed` so `infer` re-plans.
- Commands older than `MAX_CMD_AGE_MS` (default 1,500) are dropped.
- Proof: the “moving target” benchmark task shifts the button while the model is generating.

### 3. Instruction changed mid-sentence

- `intent.version` bumps when the normalised partial transcript changes meaningfully (not on every token).
- On a version bump, `infer` cancels the in-flight stream (close the HTTP stream / task cancel) and the executor drops every queued command with an older version.
- Policy: read-only and reversible actions (scroll, focus, navigate within page) may start on partial transcripts; irreversible actions (submit, send, delete, purchase, closing a tab) wait for `is_final`.
- Proof: the “correction” benchmark task says “open the settings — no, open the profile page”.

### 4. Staying aware without burning credits

- Event-driven inference only: the model is called when there is an active intent **and** (a new intent version **or** an accepted frame change). With no intent, zero model calls.
- After a `done` command, the agent returns to idle until new speech.
- Send frames downscaled to a long side of `MODEL_IMAGE_MAX_PX` (default 1024), cropped to the target window.
- Keep a persistent connection and cache the static prefix (system prompt, action schema, few-shot examples) with the provider’s prompt caching.
- Minimal reasoning setting on the model; output is a compact JSON command list, no prose.
- Proof: cost per task and model calls per task, baseline vs pipelined.

## Tech stack and assumptions

Python 3.12 with asyncio, one process, on Windows 11, driving a dedicated Chrome profile window. The process is set per-monitor DPI aware at startup so capture pixels and click coordinates match. The Chrome profile is launched with --force-renderer-accessibility so page elements appear in UI Automation with their role and label.

| Concern | Choice | Why |
| --- | --- | --- |
| Screen capture | `mss` | Fast, cross-platform, \~10 ms per grab |
| Change detection, crops | `numpy`, `opencv-python` | Cheap pixel diff on downscaled frames |
| Element marks | `Windows UI Automation via uiautomation (window rect + element tree)`; no fallback (`marks_empty` is traced and the frame is skipped) | Gives role + label so marks survive layout shifts |
| Input | `pynput` | Mouse + keyboard events; coordinates are correct once the process is DPI aware |
| Audio | `sounddevice` | 16 kHz mono stream |
| Speech-to-text | `vosk` (local, streaming; small English model), partials every 300 ms of audio; end of utterance from `webrtcvad` after 500 ms of silence | Partials are needed for mid-sentence correction; Vosk updates its hypothesis per 100 ms chunk in a few ms on CPU. `faster-whisper` was tried and rejected: Whisper always encodes a 30 s window, so each partial cost 1.4–2.5 s on CPU |
| Model | Gemini Flash (latest) via streaming API, minimal thinking | Fast, multimodal, streams, supports context caching |
| HTTP | `httpx` async with HTTP/2 keep-alive | Persistent connection |
| Config | `pydantic-settings` + `.env` | All thresholds in one place |
| Tests | `pytest`, `pytest-asyncio` | Each module testable on its own |

**Assumptions to confirm**

- Model provider: Gemini is the default. If credits are on another provider, only `model_client.py` changes; the prompt and parser stay the same.
- Same model, same prompt, same image size and same action schema for both agents; the only variable is the pipeline.
- Tests that touch the model, mic or screen are marked `@pytest.mark.live` and skipped by default; everything else runs offline with fixtures.

## Repo structure

One module per concern, each with its own test file, so any file can be built and tested without the rest.

```text
realtime-cua/
  README.md                 # what, why, results table, how to run, design notes
  pyproject.toml
  .env.example
  src/rcua/
    config.py               # all thresholds + keys (pydantic-settings)
    trace.py                # JSONL event logger with perf_counter_ns timestamps
    capture.py              # mss grab, downscale, change gate
    marks.py                # element detection + set-of-marks overlay + re-find by role/label
    stt.py                  # streaming STT wrapper -> partial / final events
    intent.py               # Intent dataclass, normalise + version bump rule
    model_client.py         # streaming multimodal call, cancel, prompt caching
    prompt.py               # system prompt + action JSON schema
    parser.py               # incremental parser: token stream -> complete commands
    executor.py             # validate, staleness check, resolve mark, fire input
    state.py                # AgentState
    agent_sequential.py     # baseline loop
    agent_pipelined.py      # observe / listen / infer / execute
    main.py                 # CLI: --mode sequential|pipelined --task <id> | --voice
  bench/
    tasks/                  # local HTML test pages, one per task
    server.py               # serves tasks, exposes /state for success checks
    run_bench.py            # N runs x both modes -> results.csv
    report.py               # results.csv -> results.md table + latency plot
  tests/
    fixtures/               # saved frames, audio clips, recorded model streams
    test_<module>.py        # one per src module
```

Benchmark tasks use local HTML pages, not real websites, so runs are deterministic and the success check is exact.

## Build phases

Eight phases, built strictly in order; a phase is done only when its acceptance checks pass and the previous phases’ tests still pass.

**Phase 0 — Scaffold and trace**

- Files: `pyproject.toml`, `.env.example`, `config.py`, `trace.py`, `tests/test_trace.py`
- Accept: `pytest` passes; `trace.event("x", k=v)` writes one JSONL line with a perf\_counter\_ns timestamp; config loads defaults with no `.env`.

**Phase 1 — Capture and change gate**

- Files: `capture.py`, `tests/test_capture.py`
- Accept: on fixture frames, identical → rejected, cursor-only change → rejected, modal opened → accepted; capture is cropped to the target Chrome window’s rectangle; a 10 s live run logs captured vs accepted FPS.

**Phase 2 — Model client, prompt, incremental parser**

- Files: `prompt.py`, `model_client.py`, `parser.py`, tests
- Accept: parser emits each command the moment its JSON object closes, from a recorded token stream fixture split at random byte boundaries; malformed objects are skipped and logged; `model_client` can be cancelled mid-stream (live test); time to first token is logged.

**Phase 3 — Marks and executor**

- Files: `marks.py`, `executor.py`, tests
- Accept: marks are drawn on a fixture page and the element list has role + label; `resolve(mark)` re-finds the element after it moves 100 px; staleness check drops a click when the crop changed; `valid()` rejects unknown actions and coordinates outside the target window; a live click lands on the right element at 125% and 150% display scaling.

**Phase 4 — Sequential baseline + benchmark tasks**

- Files: `agent_sequential.py`, `bench/tasks/*`, `bench/server.py`, `main.py` (`--mode sequential --task`)
- Accept: baseline completes T1 (click) end to end; the trace shows per-step capture / model / execute timings. Text instructions are used here; voice comes in Phase 6.

**Phase 5 — Pipelined agent (text intent)**

- Files: `state.py`, `intent.py`, `agent_pipelined.py`
- Accept: same tasks pass in `--mode pipelined`; only one stream is ever in flight (asserted from trace); queued commands with an old frame or intent version are dropped; the “moving target” task: correct button clicked; raw_coordinate_target logged (would-have-clicked); stale drops logged when the target changes appearance or can't be re-found.

**Phase 6 — Voice and mid-sentence correction**

- Files: `stt.py`, voice wiring in both agents, `main.py --voice`
- Accept: from a recorded audio fixture, partials update `intent.text` and the version bumps on meaning changes only; the “correction” task cancels the first stream and ends on the corrected target; irreversible actions never fire before `is_final`.

**Phase 7 — Benchmark, report, demo**

- Files: `bench/run_bench.py`, `bench/report.py`, README results section
- Accept: `python bench/run_bench.py` runs each task the Benchmark plan's number of times per mode (5 for T1, T4 and T5; 1 for T6) and produces `results.csv` for both modes and all tasks; `report.py` writes the results table and a latency distribution plot; README has setup, results, design notes and known limitations.

## Benchmark plan

Four scripted tasks, in both modes, with the same model, prompt, image size and machine; the pipeline is the only variable. Runs per mode: 5 for T1, T4 and T5; 1 for T6.

| Task | What it tests | Success check |
| --- | --- | --- |
| T1 Click | “Click the blue Continue button” on a page with 12 buttons | `/state` shows `continue_clicked` |
| T4 Moving target | Button shifts 150 px, 300 ms after the frame is sent | Correct button clicked; stale drops logged |
| T5 Correction | “Open settings — no, open profile” (audio fixture) | Profile open, settings never opened |
| T6 Idle cost | 20 s of no speech while the page animates | Model calls = 0 in pipelined mode |

**Rules**

- Warm-up run discarded per mode; runs alternate between modes to spread network noise evenly.
- Text-instruction runs (T1, T4) start the clock at instruction injection; voice runs (T5) start at the speech-to-text end-of-utterance event.
- Report median latency with min/max, success rate, stale drops, model calls and tokens per task; note "n=5 due to free-tier API limits".
- Also report a latency breakdown per stage for one representative run of each mode.
- Any failed run stays in the data and is explained in the findings.

## Deliverables

The DM to Karan Singh carries three links and a 3-line summary of the headline number.

- [ ] Public GitHub repo with README: problem, architecture diagram, results table, how to run, design notes on the four hard problems, known limitations
- [ ] Demo video (2–3 min): sequential vs pipelined side by side on T1, then the T4 moving target and the T5 voice correction live, with an on-screen latency counter
- [ ] Findings: `results.md` with the benchmark table, latency plot, per-stage breakdown and what did not work
- [ ] DM text: headline latency (baseline vs pipelined, same model), one sentence per hard problem, the three links

## Instructions for Claude Code

Save this PRD as `PRD.md` in the repo root, then run Claude Code one phase per prompt using the template below.

**Rules for every phase**

- Build only the files listed for the current phase. No code for later phases, no speculative abstractions, no future-proofing.
- Every file must be testable on its own; offline tests use fixtures, live tests are marked `@pytest.mark.live`.
- Every timing-relevant step writes a `trace.event` with a perf\_counter\_ns timestamp.
- All thresholds come from `config.py`; no magic numbers in modules.
- Stop after the phase: run `pytest`, show the output, list files created, and wait for the next prompt.
- If a design choice in this PRD turns out to be wrong in practice, stop and explain instead of silently changing it.

**Prompt template**

```text
Read PRD.md. Implement Phase <N> only, exactly as specified under "Build phases" and "Design decisions".
Do not touch files outside Phase <N>'s list except to wire them in if the phase says so.
When done: run pytest (skip live tests), paste the result, list the files you created, and explain
how each acceptance check for Phase <N> is met. Then stop.
```

**First prompt**

```text
Read PRD.md. Implement Phase 0 only. Then stop and report as described.
```
