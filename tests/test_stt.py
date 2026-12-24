"""Streaming STT: VAD end of utterance, partial / final ordering, fixtures.

Offline: the real Silero VAD (bundled with faster-whisper, local ONNX) runs on
the committed SAPI fixtures; the transcriber is a fake that reveals the
sentence word by word as more audio arrives, so the tests do not depend on
Whisper's speed. ``test_whisper_transcribes_fixtures`` runs the real model
and is marked live (it needs the downloaded model and ~20 s of CPU).
"""

import asyncio
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from rcua import trace
from rcua.config import Settings
from rcua.intent import IntentTracker
from rcua.stt import RATE, SileroVAD, StreamingSTT, read_wav, wav_source

FIX = Path(__file__).parent / "fixtures"
CLICK = FIX / "voice_click.wav"
CORRECTION = FIX / "voice_correction.wav"
TEXT = {CLICK: "Click the blue continue button.",
        CORRECTION: "Open the settings, no, open the profile page."}
S = Settings(_env_file=None)


@pytest.fixture
def trace_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    trace.configure(p)
    yield p
    trace.close()


def read_events(path):
    trace.close()
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


class GrowingTranscriber:
    """Fake Whisper: the share of words heard grows with the audio length."""

    def __init__(self, text, speech_s):
        self.words, self.speech_s, self.calls = text.split(), speech_s, []

    def __call__(self, audio):
        self.calls.append(len(audio))
        n = int(np.ceil(len(self.words) * min(1.0, len(audio) / RATE / self.speech_s)))
        return " ".join(self.words[:n])


async def run_stt(path, settings=S, transcriber=None, vad=None):
    events = []
    stt = StreamingSTT(transcriber or GrowingTranscriber(TEXT[path], read_wav(path).size / RATE - 1.6),
                       vad or SileroVAD(), events.append, settings, blocking_partials=True)
    await stt.run(wav_source(path, realtime=False))
    return events


# --------------------------------------------------------------------------- fixtures


@pytest.mark.parametrize("path", [CLICK, CORRECTION])
def test_fixture_is_16k_mono_pcm(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        assert 2.0 < w.getnframes() / 16000 < 10.0


# --------------------------------------------------------------------------- ordering


@pytest.mark.parametrize("path", [CLICK, CORRECTION])
async def test_partials_then_eou_then_one_final(path, trace_file):
    events = await run_stt(path)
    kinds = [e.kind for e in events]
    assert kinds[0] == "speech_start"
    assert kinds.count("speech_start") == kinds.count("eou") == kinds.count("final") == 1
    assert kinds[-2:] == ["eou", "final"]
    partials = [e for e in events if e.kind == "partial"]
    assert len(partials) >= 2
    assert kinds.index("eou") > max(i for i, k in enumerate(kinds) if k == "partial")
    # partials move forward in audio, at least the partial interval apart
    pos = [e.audio_ms for e in partials]
    assert all(b - a >= S.stt_partial_interval_ms - 32 for a, b in zip(pos, pos[1:]))
    assert [e.seq for e in events] == sorted(e.seq for e in events)
    assert [e.t_ns for e in events] == sorted(e.t_ns for e in events)
    assert events[-1].text == TEXT[path]
    # partials grow towards the final text
    assert len(partials[0].text) < len(partials[-1].text) <= len(TEXT[path])
    # traced with timestamps
    ev = read_events(trace_file)
    names = [e["event"] for e in ev if e["event"].startswith("stt_")]
    assert names[0] == "stt_speech_start" and names[-2:] == ["stt_eou", "stt_final"]
    assert all("t_ns" in e and "audio_ms" in e for e in ev if e["event"].startswith("stt_"))
    final = next(e for e in ev if e["event"] == "stt_final")
    assert final["since_eou_ms"] >= 0 and "reused_partial" in final


async def test_comma_pauses_do_not_end_the_correction_utterance():
    # "open the settings, | no, | open the profile page": ~0.4 s pauses
    events = await run_stt(CORRECTION)
    assert [e.kind for e in events].count("final") == 1
    assert events[-1].text.startswith("Open the settings") and events[-1].text.endswith("page.")


async def test_eou_waits_for_the_silence_threshold(trace_file):
    events = await run_stt(CLICK)
    eou = next(e for e in events if e.kind == "eou")
    speech_end = next(e for e in read_events(trace_file) if e["event"] == "stt_eou")["speech_end_ms"]
    assert eou.audio_ms - speech_end >= S.stt_eou_silence_ms - 32


async def test_partial_text_drives_intent_versions_by_meaning():
    events = await run_stt(CORRECTION)
    tracker = IntentTracker()
    versions = []
    for e in events:
        if e.kind in ("partial", "final"):
            intent, bumped = tracker.update(e.text, e.kind == "final")
            versions.append((intent.version, bumped))
    assert tracker.intent.is_final
    assert tracker.intent.words == ("open", "the", "settings", "no", "open", "the", "profile", "page")
    # versions only ever go up, and not on every partial
    assert all(b >= a for (a, _), (b, _) in zip(versions, versions[1:]))


# --------------------------------------------------------------------------- VAD logic (synthetic)


def energy_vad(window):
    return 1.0 if float(np.sqrt(np.mean(window ** 2))) > 0.05 else 0.0


def tone(seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * RATE), np.float32)


async def feed(stt, audio, chunk=480):
    for i in range(0, len(audio), chunk):
        await stt.feed(audio[i:i + chunk])
    await stt.flush()


async def test_short_gap_continues_long_gap_splits():
    events = []
    stt = StreamingSTT(lambda a: f"{len(a)}", energy_vad, events.append, S, blocking_partials=True)
    gap_short = (S.stt_eou_silence_ms - 300) / 1000
    gap_long = (S.stt_eou_silence_ms + 300) / 1000
    audio = np.concatenate([silence(0.3), tone(0.6), silence(gap_short), tone(0.6),
                            silence(gap_long), tone(0.6), silence(gap_long)])
    await feed(stt, audio)
    assert [e.kind for e in events].count("final") == 2
    assert [e.kind for e in events].count("speech_start") == 2


async def test_flush_finalises_speech_cut_off_by_end_of_stream():
    events = []
    stt = StreamingSTT(lambda a: "hello", energy_vad, events.append, S, blocking_partials=True)
    await feed(stt, np.concatenate([silence(0.2), tone(1.0)]))
    assert events[-1].kind == "final" and events[-1].text == "hello"


async def test_silence_only_emits_nothing():
    events = []
    stt = StreamingSTT(lambda a: "x", energy_vad, events.append, S, blocking_partials=True)
    await feed(stt, silence(2.0))
    assert events == []


async def test_final_reuses_a_partial_that_covers_all_speech():
    calls = []

    def tr(a):
        calls.append(len(a))
        return "hello world"

    events = []
    stt = StreamingSTT(tr, energy_vad, events.append, S, blocking_partials=True)
    await feed(stt, np.concatenate([silence(0.2), tone(0.5), silence(1.2)]))
    final = events[-1]
    assert final.kind == "final" and final.text == "hello world"
    assert final.compute_ms == next(e for e in reversed(events) if e.kind == "partial").compute_ms
    assert len(calls) == sum(1 for e in events if e.kind == "partial")


async def test_wav_source_paces_like_a_microphone():
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    n = 0
    async for chunk in wav_source(CLICK, realtime=True, chunk_ms=32, tail_silence_s=0):
        n += len(chunk)
        if n >= RATE // 2:
            break
    assert loop.time() - t0 >= 0.4  # half a second of audio took ~half a second


# --------------------------------------------------------------------------- real model


@pytest.mark.live
@pytest.mark.parametrize("path", [CLICK, CORRECTION])
async def test_whisper_transcribes_fixtures(path):
    from rcua.intent import normalise
    from rcua.stt import WhisperTranscriber

    events = await run_stt(path, transcriber=WhisperTranscriber(S))
    assert normalise(events[-1].text) == normalise(TEXT[path])
