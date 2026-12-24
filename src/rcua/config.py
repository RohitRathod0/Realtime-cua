"""All thresholds and keys in one place.

Values load from environment variables prefixed ``RCUA_`` or from a ``.env``
file; every field has a default so the config loads with neither present.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RCUA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # --- keys (empty means "not configured"; live code must check) ---
    groq_api_key: SecretStr = Field(
        SecretStr(""), validation_alias=AliasChoices("RCUA_GROQ_API_KEY", "GROQ_API_KEY")
    )
    deepgram_api_key: SecretStr = SecretStr("")

    # --- model (identical for both agents; OpenAI-compatible API) ---
    model_base_url: str = "https://api.groq.com/openai/v1"
    model_name: str = "qwen/qwen3.8-27b"
    model_reasoning_effort: str | None = Field(
        "none", description="Groq reasoning_effort; 'none' = minimal reasoning, None = omit"
    )
    model_max_request_image_bytes: int = Field(
        20_000_000, gt=0, description="Groq: requests with an image must stay under 20 MB"
    )
    model_temperature: float = Field(0.0, ge=0)
    model_max_output_tokens: int = Field(
        128, gt=0,
        description="Replies are ~10 tokens per command; Groq charges the daily limit for prompt + max_tokens",
    )
    model_timeout_s: float = Field(30.0, gt=0)
    model_image_max_px: int = Field(1024, gt=0, description="Long side of frames sent to the model")
    model_jpeg_quality: int = Field(85, ge=1, le=100)

    # --- incremental parser ---
    parser_max_object_chars: int = Field(
        4000, gt=0, description="An unclosed object longer than this is dropped as malformed"
    )

    # --- target Chrome window ---
    chrome_path: Path | None = Field(None, description="chrome.exe; None = auto-detect")
    chrome_profile_dir: Path = Path(".chrome-profile")
    chrome_start_url: str = "about:blank"
    chrome_window_width: int = Field(1280, gt=0)
    chrome_window_height: int = Field(800, gt=0)
    target_window_title: str | None = Field(
        None, description="Attach to a Chrome window whose title contains this, if no pid is given"
    )
    window_find_timeout_s: float = Field(10.0, gt=0)

    # --- capture / change gate (hard problem 1) ---
    capture_fps: float = Field(30.0, gt=0)
    gate_width: int = Field(64, gt=0, description="Change-gate downscale width")
    gate_height: int = Field(36, gt=0, description="Change-gate downscale height")
    gate_presample_stride: int = Field(
        4, ge=1, description="Take every Nth pixel before the gate downscale (speed)"
    )
    frame_diff_threshold: float = Field(
        0.02, ge=0, le=1, description="Mean abs gray diff (0..1) to accept a frame"
    )

    # --- element marks (set-of-marks) ---
    marks_legible_px: int = Field(
        512, gt=0, description="Mark tags stay readable when the frame's long side is this small"
    )
    marks_max_elements: int = Field(200, gt=0)
    marks_min_size_px: int = Field(4, gt=0, description="Ignore elements thinner than this")

    # --- executor / staleness (hard problem 2) ---
    crop_size_px: int = Field(64, gt=0, description="Side of the staleness-check crop")
    crop_diff_threshold: float = Field(
        0.10, ge=0, le=1, description="Mean abs diff (0..1) above which a click is stale"
    )
    max_cmd_age_ms: int = Field(1500, gt=0, description="Commands older than this are dropped")
    scroll_px_per_notch: int = Field(100, gt=0, description="Pixels one wheel notch scrolls")
    exec_scroll_max_px: int = Field(5000, gt=0)
    exec_wait_max_ms: int = Field(5000, gt=0)
    exec_type_max_chars: int = Field(500, gt=0)

    # --- speech-to-text (local faster-whisper, CPU) ---
    stt_model: str = Field("base.en", description="base.en: correct on both fixtures, ~3x faster than small.en here")
    stt_compute_type: str = "int8"
    stt_cpu_threads: int = Field(4, gt=0, description="4 was fastest on the 4P+4E dev CPU")
    stt_model_dir: Path = Path(".models/whisper")
    stt_partial_interval_ms: int = Field(
        300, gt=0, description="Audio between partials; a partial waits if one is still running"
    )
    stt_eou_silence_ms: int = Field(700, gt=0, description="VAD silence that ends the utterance")
    stt_vad_on: float = Field(0.5, ge=0, le=1, description="Speech probability that starts speech")
    stt_vad_off: float = Field(0.35, ge=0, le=1, description="Below this a window counts as silence")
    stt_preroll_ms: int = Field(200, ge=0, description="Audio kept before the detected speech start")
    stt_min_stable_partials: int = Field(
        2, ge=1, description="Speculative inference starts once a partial repeats this many times"
    )

    exec_clicks_on_partial: bool = Field(
        False, description="Reversible clicks may run on a partial transcript (irreversible never do)"
    )

    # --- agents / benchmark ---
    model_min_interval_s: float = Field(
        25.0, ge=0,
        description="Gap between model calls; Groq free tier: 7,000 input tokens/min at ~2.9k per call",
    )
    model_max_retry_wait_s: float = Field(30.0, ge=0, description="Longest Retry-After honoured on a 429")
    agent_max_steps: int = Field(3, gt=0, description="Model calls per run before giving up")
    empty_frame_retry_s: float = Field(0.2, ge=0, description="Wait after a frame with no marks")
    pipelined_timeout_s: float = Field(90.0, gt=0, description="Give up a pipelined run after this")
    bench_dir: Path = Path("bench")
    bench_host: str = "127.0.0.1"
    bench_port: int = Field(8765, gt=0, lt=65536)
    page_ready_timeout_s: float = Field(15.0, gt=0, description="Wait for UIA to see the task page")

    # --- trace ---
    trace_path: Path = Path("traces/trace.jsonl")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
