"""Streaming STT: Vosk partials, VAD end of utterance, final, fixtures.

Offline: Vosk (local small English model) and webrtcvad run on the committed
SAPI fixtures, fed faster than real time. The model is downloaded by the
README setup step into ``.models/``; without it these tests are skipped.
Synthetic tests use a fake engine and an energy VAD to pin down the timing
rules.
"""

import asyncio
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from rcua import trace
from rcua.config import Settings
from rcua.intent import IntentTracker, normalise
from rcua.stt import (FRAME, RATE, StreamingSTT, VoskEngine, WebRtcVAD, read_wav, speech_bounds_ms,
                      wav_source)

FIX = Path(__file__).parent / "fixtures"
CLICK = FIX / "voice_click.wav"
CORRECTION = FIX / "voice_correction.wav"
S = Settings(_env_file=None)
needs_model = pytest.mark.skipif(not Path(S.stt_model_dir).is_dir(),
                                 reason=f"Vosk model missing at {S.stt_model_dir} (README setup)")

# What Vosk's small model hears. It has no punctuation, and "no" comes out as
# its homophone "know" -- recorded here as found, not hidden.
HEARD = {CLICK: "click the blue continue button",
         CORRECTION: "open the settings know open the profile page"}


@pytest.fixture(scope="module")
def engine():
    e = VoskEngine(S)
    e.warm()
    return e


@pytest.fixture
def trace_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    trace.configure(p)
    yield p
    trace.close()


def read_events(path):
    trace.close()
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


async def run_stt(path, engine, settings=S):
    events = []
    stt = StreamingSTT(engine, WebRtcVAD(settings), events.append, settings)
    await stt.run(wav_source(path, realtime=False))
    return events, stt


# --------------------------------------------------------------------------- fixtures


@pytest.mark.parametrize("path", [CLICK, CORRECTION])
def test_fixture_is_16k_mono_pcm(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        assert 2.0 < w.getnframes() / 16000 < 10.0


@pytest.mark.parametrize("path, start, end", [(CLICK, 520, 1980), (CORRECTION, 510, 3850)])
def test_speech_bounds_of_fixtures(path, start, end):
    # ground truth for "true end of speech": SAPI pads its own silence too
    audio = read_wav(path)
    assert speech_bounds_ms(audio) == (start, end)
    tail = audio[end * RATE // 1000:]
    assert len(tail) > RATE and float(np.abs(tail).max()) < 0.05


# --------------------------------------------------------------------------- ordering (Vosk)


@needs_model
@pytest.mark.parametrize("path", [CLICK, CORRECTION])
async def test_partials_then_eou_then_one_final(path, engine, trace_file):
    events, stt = await run_stt(path, engine)
    kinds = [e.kind for e in events]
    assert kinds[0] == "speech_start"
    assert kinds.count("speech_start") == kinds.count("eou") == kinds.count("final") == 1
    assert kinds[-2:] == ["eou", "final"]
    partials = [e for e in events if e.kind == "partial"]
    assert len(partials) >= 4  # streaming: a partial every 300 ms of speech
    pos = [e.audio_ms for e in partials]
    assert all(b - a >= S.stt_partial_interval_ms - 30 for a, b in zip(pos, pos[1:]))
    assert [e.t_ns for e in events] == sorted(e.t_ns for e in events)
    assert events[-1].text == HEARD[path]
    # the hypothesis grows towards the final
    assert len(partials[-1].text) >= len(partials[0].text)
    assert normalise(partials[-1].text)[:2] == normalise(HEARD[path])[:2]
    # Vosk is cheap per chunk
    assert float(np.median(stt.chunk_ms)) < 20
    ev = read_events(trace_file)
    names = [e["event"] for e in ev if e["event"].startswith("stt_") and e["event"] != "stt_engine_endpoint"]
    assert names[0] == "stt_speech_start" and names[-2:] == ["stt_eou", "stt_final"]
    final = next(e for e in ev if e["event"] == "stt_final")
    assert final["chunk_ms_median"] is not None and final["since_eou_ms"] >= 0


@needs_model
async def test_comma_pauses_do_not_end_the_correction_utterance(engine):
    events, _ = await run_stt(CORRECTION, engine)
    finals = [e for e in events if e.kind == "final"]
    assert len(finals) == 1
    assert finals[0].text.startswith("open the settings") and finals[0].text.endswith("profile page")


@needs_model
@pytest.mark.parametrize("path", [CLICK, CORRECTION])
async def test_final_arrives_soon_after_true_end_of_speech(path, engine):
    events, _ = await run_stt(path, engine)
    _, true_end = speech_bounds_ms(read_wav(path))
    eou = next(e for e in events if e.kind == "eou")
    # 500 ms of silence, plus the VAD's hang-over, plus one frame
    assert S.stt_eou_silence_ms <= eou.audio_ms - true_end <= S.stt_eou_silence_ms + 250


@needs_model
async def test_partial_text_drives_intent_versions_by_meaning(engine):
    events, _ = await run_stt(CORRECTION, engine)
    tracker = IntentTracker()
    log = []
    for e in events:
        if e.kind in ("partial", "final"):
            intent, bumped = tracker.update(e.text, e.kind == "final")
            log.append((e.text, intent.version, bumped, intent.stable))
    assert tracker.intent.is_final and tracker.intent.words[-2:] == ("profile", "page")
    versions = [v for _, v, _, _ in log]
    assert versions == sorted(versions)
    assert sum(b for _, _, b, _ in log) < len(log)  # not every partial bumps
    # the comma pause holds "open the settings" steady: a stable partial
    assert any(st and t == "open the settings" for t, _, _, st in log)


# --------------------------------------------------------------------------- timing rules (synthetic)


class FakeStream:
    """Engine stand-in: the hypothesis is the number of chunks heard."""

    def __init__(self, endpoint_after=None):
        self.n, self.endpoint_after, self.seg = 0, endpoint_after, 0

    def accept(self, pcm):
        self.n += 1
        if self.endpoint_after and self.n % self.endpoint_after == 0:
            self.seg += 1
            return True
        return False

    def partial(self):
        return f"w{self.n}"

    def result(self):
        return f"seg{self.seg}"

    def final(self):
        out, self.n = f"w{self.n}", 0
        return out


class FakeEngine:
    def __init__(self, **kw):
        self.kw = kw

    def stream(self):
        return FakeStream(**self.kw)


def energy_vad(frame):
    return float(np.sqrt(np.mean((frame.astype(np.float32) / 32768) ** 2))) > 0.05


def tone(seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * RATE), np.float32)


def feed(stt, audio, chunk=1600):
    for i in range(0, len(audio), chunk):
        stt.feed(audio[i:i + chunk])
    stt.flush()


def test_short_gap_continues_long_gap_splits():
    events = []
    stt = StreamingSTT(FakeEngine(), energy_vad, events.append, S)
    short, long = (S.stt_eou_silence_ms - 150) / 1000, (S.stt_eou_silence_ms + 200) / 1000
    feed(stt, np.concatenate([silence(0.3), tone(0.6), silence(short), tone(0.6),
                              silence(long), tone(0.6), silence(long)]))
    kinds = [e.kind for e in events]
    assert kinds.count("final") == 2 and kinds.count("speech_start") == 2


def test_partials_every_interval_while_speaking_only():
    events = []
    stt = StreamingSTT(FakeEngine(), energy_vad, events.append, S)
    feed(stt, np.concatenate([silence(1.0), tone(1.5), silence(1.0)]))
    partials = [e for e in events if e.kind == "partial"]
    # 1.5 s of speech plus the 0.5 s of silence before end of utterance
    assert 4 <= len(partials) <= 7
    start = next(e for e in events if e.kind == "speech_start").audio_ms
    eou = next(e for e in events if e.kind == "eou").audio_ms
    assert all(start < p.audio_ms < eou for p in partials)


def test_engine_endpoint_mid_utterance_is_joined_into_the_final(trace_file):
    events = []
    stt = StreamingSTT(FakeEngine(endpoint_after=5), energy_vad, events.append, S)
    feed(stt, np.concatenate([silence(0.2), tone(1.2), silence(0.8)]))
    final = events[-1]
    assert final.kind == "final" and final.text.startswith("seg1")
    assert [e.kind for e in events].count("final") == 1
    assert any(e["event"] == "stt_engine_endpoint" for e in read_events(trace_file))


def test_flush_finalises_speech_cut_off_by_end_of_stream():
    events = []
    stt = StreamingSTT(FakeEngine(), energy_vad, events.append, S)
    feed(stt, np.concatenate([silence(0.2), tone(1.0)]))
    assert events[-1].kind == "final" and events[-1].text


def test_silence_only_emits_nothing():
    events = []
    stt = StreamingSTT(FakeEngine(), energy_vad, events.append, S)
    feed(stt, silence(2.0))
    assert events == []


def test_odd_chunk_sizes_are_framed_exactly():
    events = []
    stt = StreamingSTT(FakeEngine(), energy_vad, events.append, S)
    audio = np.concatenate([silence(0.2), tone(1.0), silence(0.8)])
    for i in range(0, len(audio), 777):
        stt.feed(audio[i:i + 777])
    assert stt._pos == len(audio) // FRAME * FRAME
    assert [e.kind for e in events].count("final") == 1


async def test_wav_source_paces_like_a_microphone(trace_file):
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    n = 0
    async for chunk in wav_source(CLICK, realtime=True, tail_silence_s=0):
        assert len(chunk) <= RATE // 10  # 100 ms chunks
        n += len(chunk)
        if n >= RATE // 2:
            break
    assert loop.time() - t0 >= 0.35
    src = next(e for e in read_events(trace_file) if e["event"] == "audio_source")
    assert src["speech_end_ms"] > src["speech_start_ms"] > 0
