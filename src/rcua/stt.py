"""Local streaming speech-to-text: partials, end of utterance, final.

Vosk (Kaldi, small English model) runs on the CPU and is a true streaming
recogniser: each ~100 ms chunk of audio updates its hypothesis in about a
millisecond, so partials cost nothing to produce.

    audio (16 kHz mono, any chunk size)
      -> webrtcvad, one 30 ms frame at a time
           speech start: stt_speech_start_frames speech frames in a row
           end of utterance: stt_eou_silence_ms of non-speech frames
      -> Vosk, stt_chunk_ms of audio at a time (all audio, speech or not)
      -> partial: every stt_partial_interval_ms of audio while speaking, the
         recogniser's current hypothesis (Vosk's PartialResult); a steady
         cadence, so an unchanged hypothesis across a pause repeats, which is
         what the intent tracker's "stable" rule looks for
      -> final at end of utterance: Vosk's FinalResult, joined to any segment
         Vosk's own endpointer already closed mid-utterance (traced as
         stt_engine_endpoint)

End of utterance is our VAD's, not Vosk's endpointer: on the fixtures Vosk
closes a segment ~0.8-0.95 s after speech ends, our 500 ms rule fires ~0.6 s
after (webrtcvad hangs on ~0.1 s). The fixture's comma pauses are <= 0.33 s.

Every event is traced: stt_speech_start, stt_partial, stt_eou, stt_final.
The audio comes from ``wav_source`` (a fixture, paced like a mic) or
``mic_source`` (sounddevice).
"""

from __future__ import annotations

import asyncio
import json
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Callable, Protocol

import numpy as np

from rcua import trace
from rcua.config import Settings, get_settings

RATE = 16000
FRAME = 480  # webrtcvad frame: 30 ms at 16 kHz


def _ms(samples: int) -> float:
    return round(samples * 1000 / RATE, 1)


def to_pcm16(chunk: np.ndarray) -> np.ndarray:
    if chunk.dtype == np.int16:
        return chunk
    return (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16)


# --------------------------------------------------------------------------- events


@dataclass(frozen=True)
class SttEvent:
    kind: str  # speech_start | partial | eou | final
    text: str
    t_ns: int
    audio_ms: float  # position in the audio stream the event refers to
    compute_ms: float | None = None
    seq: int = 0


# --------------------------------------------------------------------------- engine


class RecognizerStream(Protocol):
    def accept(self, pcm: bytes) -> bool: ...  # True: the engine closed a segment
    def partial(self) -> str: ...
    def result(self) -> str: ...  # the segment just closed
    def final(self) -> str: ...  # flush the rest and reset


class Engine(Protocol):
    def stream(self) -> RecognizerStream: ...


class VoskStream:
    def __init__(self, recognizer) -> None:
        self.r = recognizer

    def accept(self, pcm: bytes) -> bool:
        return bool(self.r.AcceptWaveform(pcm))

    def partial(self) -> str:
        return json.loads(self.r.PartialResult()).get("partial", "")

    def result(self) -> str:
        return json.loads(self.r.Result()).get("text", "")

    def final(self) -> str:
        return json.loads(self.r.FinalResult()).get("text", "")


class VoskEngine:
    """Vosk small English model, loaded once from ``stt_model_dir``."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            import vosk

            vosk.SetLogLevel(-1)
            path = Path(self.s.stt_model_dir)
            if not path.is_dir():
                raise FileNotFoundError(
                    f"Vosk model not found at {path}; see README (setup) for the download step")
            self._model = vosk.Model(str(path))
        return self._model

    def stream(self) -> VoskStream:
        import vosk

        return VoskStream(vosk.KaldiRecognizer(self.model, RATE))

    def warm(self) -> float:
        """Load the model and decode a little silence (the first chunk is slow)."""
        t0 = trace.now_ns()
        st = self.stream()
        st.accept(np.zeros(RATE // 2, np.int16).tobytes())
        st.final()
        ms = round((trace.now_ns() - t0) / 1e6, 1)
        trace.event("stt_warmup", engine="vosk", model=Path(self.s.stt_model_dir).name, ms=ms)
        return ms


class WebRtcVAD:
    """Speech / non-speech per 30 ms frame."""

    def __init__(self, settings: Settings | None = None) -> None:
        import webrtcvad

        self._vad = webrtcvad.Vad((settings or get_settings()).stt_vad_aggressiveness)

    def __call__(self, frame: np.ndarray) -> bool:
        return self._vad.is_speech(to_pcm16(frame).tobytes(), RATE)


# --------------------------------------------------------------------------- streaming


class StreamingSTT:
    """Turns an audio stream into speech_start / partial / eou / final events."""

    def __init__(
        self,
        engine: Engine,
        vad: Callable[[np.ndarray], bool],
        emit: Callable[[SttEvent], None],
        settings: Settings | None = None,
    ) -> None:
        self.s = settings or get_settings()
        self.engine = engine
        self.vad = vad
        self.emit = emit
        self._rec = engine.stream()
        self._chunk = int(RATE * self.s.stt_chunk_ms / 1000)
        self._interval = int(RATE * self.s.stt_partial_interval_ms / 1000)
        self._pending = np.zeros(0, np.int16)  # not yet through the VAD
        self._rec_buf: list[np.ndarray] = []  # through the VAD, not yet given to the engine
        self._rec_len = 0
        self._pos = 0  # samples through the VAD
        self._seq = 0
        self.chunk_ms: list[float] = []  # engine time per chunk
        self._reset_utterance()

    def _reset_utterance(self) -> None:
        self._in_speech = False
        self._speech_run = 0
        self._silence = 0
        self._speech_end = 0
        self._last_partial_pos = 0
        self._segments: list[str] = []
        self._eou_ns = 0

    def _event(self, kind: str, text: str, audio_samples: int, compute_ms: float | None = None,
               **extra) -> SttEvent:
        self._seq += 1
        ev = SttEvent(kind, text, trace.now_ns(), _ms(audio_samples), compute_ms, self._seq)
        trace.event(f"stt_{kind}", text=text, audio_ms=ev.audio_ms, compute_ms=compute_ms,
                    seq=ev.seq, **extra)
        self.emit(ev)
        return ev

    def _text(self, tail: str) -> str:
        return " ".join(t for t in (*self._segments, tail) if t)

    def _accept(self) -> float:
        """Give the buffered audio to the engine; returns engine ms."""
        if not self._rec_len:
            return 0.0
        pcm = np.concatenate(self._rec_buf).tobytes()
        self._rec_buf, self._rec_len = [], 0
        t0 = trace.now_ns()
        closed = self._rec.accept(pcm)
        ms = (trace.now_ns() - t0) / 1e6
        self.chunk_ms.append(ms)
        if closed:
            seg = self._rec.result()
            trace.event("stt_engine_endpoint", text=seg, audio_ms=_ms(self._pos),
                        in_speech=self._in_speech)
            if seg and self._in_speech:
                self._segments.append(seg)
        return ms

    def _maybe_partial(self, engine_ms: float) -> None:
        if not self._in_speech or self._pos - self._last_partial_pos < self._interval:
            return
        self._last_partial_pos = self._pos
        t0 = trace.now_ns()
        text = self._text(self._rec.partial())
        if text:
            self._event("partial", text, self._pos,
                        round(engine_ms + (trace.now_ns() - t0) / 1e6, 2))

    def _finalize(self) -> None:
        self._eou_ns = trace.now_ns()
        self._event("eou", "", self._pos, speech_end_ms=_ms(self._speech_end))
        t0 = trace.now_ns()
        self._accept()  # the audio up to here
        text = self._text(self._rec.final())  # FinalResult also resets the recogniser
        ms = round((trace.now_ns() - t0) / 1e6, 2)
        med = float(np.median(self.chunk_ms)) if self.chunk_ms else None
        self._event("final", text, self._pos, ms,
                    since_eou_ms=round((trace.now_ns() - self._eou_ns) / 1e6, 2),
                    segments=len(self._segments),
                    chunk_ms_median=round(med, 3) if med is not None else None,
                    chunk_ms_max=round(max(self.chunk_ms), 3) if self.chunk_ms else None)
        self._reset_utterance()

    def feed(self, chunk: np.ndarray) -> None:
        """Consume audio (float32 in [-1, 1] or int16)."""
        self._pending = np.concatenate([self._pending, to_pcm16(chunk)])
        s = self.s
        n_frames = len(self._pending) // FRAME
        for k in range(n_frames):
            frame = self._pending[k * FRAME:(k + 1) * FRAME]
            speech = self.vad(frame)
            self._pos += FRAME
            self._rec_buf.append(frame)
            self._rec_len += FRAME
            if self._rec_len >= self._chunk:
                self._maybe_partial(self._accept())
            if not self._in_speech:
                self._speech_run = self._speech_run + 1 if speech else 0
                if self._speech_run >= s.stt_speech_start_frames:
                    self._in_speech = True
                    self._speech_end = self._pos
                    self._last_partial_pos = self._pos
                    self._event("speech_start", "", self._pos)
                continue
            if speech:
                self._silence = 0
                self._speech_end = self._pos
            else:
                self._silence += FRAME
                if self._silence * 1000 / RATE >= s.stt_eou_silence_ms:
                    self._finalize()
        self._pending = self._pending[n_frames * FRAME:]

    def flush(self) -> None:
        """End of the audio stream: finish an utterance still in progress."""
        if self._in_speech:
            self._finalize()

    async def run(self, source: AsyncIterator[np.ndarray]) -> None:
        async for chunk in source:
            self.feed(chunk)
            await asyncio.sleep(0)
        self.flush()


# --------------------------------------------------------------------------- audio sources


def read_wav(path: str | Path) -> np.ndarray:
    """16 kHz mono 16-bit PCM WAV -> float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16 kHz mono 16-bit PCM")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def speech_bounds_ms(audio: np.ndarray, threshold: float = 0.01, block_ms: int = 10) -> tuple[int, int]:
    """(start, end) of speech in a clean recording: first/last 10 ms block whose
    RMS exceeds ``threshold`` of full scale. The fixtures' ground truth."""
    blk = RATE * block_ms // 1000
    n = len(audio) // blk
    rms = np.sqrt(np.mean(audio[:n * blk].reshape(n, blk).astype(np.float64) ** 2, axis=1))
    idx = np.flatnonzero(rms > threshold)
    if not len(idx):
        return 0, 0
    return int(idx[0] * block_ms), int((idx[-1] + 1) * block_ms)


async def wav_source(path: str | Path, realtime: bool = True, chunk_ms: int = 100,
                     tail_silence_s: float = 1.0) -> AsyncIterator[np.ndarray]:
    """Play a WAV fixture as if it came from the mic: fixed-size chunks, paced
    by the wall clock (``realtime``), then silence so end of utterance fires.
    The ``audio_source`` trace event marks audio time 0 and carries the
    fixture's true speech bounds."""
    audio = read_wav(path)
    start, end = speech_bounds_ms(audio)
    audio = np.concatenate([audio, np.zeros(int(tail_silence_s * RATE), np.float32)])
    step = int(RATE * chunk_ms / 1000)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    trace.event("audio_source", kind="wav", path=str(path), seconds=round(len(audio) / RATE, 2),
                realtime=realtime, speech_start_ms=start, speech_end_ms=end)
    for i in range(0, len(audio), step):
        if realtime:
            delay = t0 + i / RATE - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
        yield audio[i:i + step]


async def mic_source(chunk_ms: int = 100, device: int | str | None = None) -> AsyncIterator[np.ndarray]:
    """The default microphone, 16 kHz mono int16, until cancelled."""
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    q: asyncio.Queue[np.ndarray] = asyncio.Queue()

    def callback(indata, frames, time_info, status):  # audio thread
        loop.call_soon_threadsafe(q.put_nowait, indata[:, 0].copy())

    trace.event("audio_source", kind="mic", device=device)
    with sd.InputStream(samplerate=RATE, channels=1, dtype="int16", device=device,
                        blocksize=int(RATE * chunk_ms / 1000), callback=callback):
        while True:
            yield await q.get()
