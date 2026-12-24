"""Local streaming speech-to-text: partials, end of utterance, final.

faster-whisper runs on the CPU (int8). Whisper is not a streaming model, so
partials come from re-transcribing the utterance's rolling audio buffer:

    audio (16 kHz mono float32, any chunk size)
      -> streaming Silero VAD, one 32 ms window at a time
           speech start: probability >= on-threshold for 2 windows
           end of utterance: probability < off-threshold for stt_eou_silence_ms
      -> partial: every stt_partial_interval_ms of speech audio, if no
         transcription is running, transcribe [utterance start .. now]
      -> final at end of utterance: the latest partial if its audio already
         covers all the speech, otherwise one more transcription

Scheduling is by *audio* time, so a fixture can be fed faster than real
time in tests; transcription runs on one worker thread. Every event is
traced: stt_speech_start, stt_partial, stt_eou, stt_final.

The audio itself comes from ``wav_source`` (a fixture, paced like a mic) or
``mic_source`` (sounddevice).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Callable, Protocol

import numpy as np

from rcua import trace
from rcua.config import Settings, get_settings

RATE = 16000
WINDOW = 512  # Silero VAD window at 16 kHz (32 ms)
CONTEXT = 64


def _allow_duplicate_openmp() -> None:
    # Anaconda's MKL and CTranslate2 each ship libiomp5md.dll; without this
    # the second load aborts the process (OMP error #15).
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


# --------------------------------------------------------------------------- events


@dataclass(frozen=True)
class SttEvent:
    kind: str  # speech_start | partial | eou | final
    text: str
    t_ns: int
    audio_ms: float  # position in the audio stream the event refers to
    compute_ms: float | None = None
    seq: int = 0


# --------------------------------------------------------------------------- engines


class Transcriber(Protocol):
    def __call__(self, audio: np.ndarray) -> str: ...


class WhisperTranscriber:
    """faster-whisper on the CPU; greedy, no timestamps, English only."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            _allow_duplicate_openmp()
            from faster_whisper import WhisperModel

            # a project-local download dir: Hugging Face's cache needs symlinks,
            # which Windows only allows in developer mode or as admin
            self._model = WhisperModel(
                self.s.stt_model, device="cpu", compute_type=self.s.stt_compute_type,
                cpu_threads=self.s.stt_cpu_threads, download_root=str(self.s.stt_model_dir),
            )
        return self._model

    def __call__(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio, language="en", beam_size=1, without_timestamps=True,
            condition_on_previous_text=False, vad_filter=False,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    def warm(self) -> float:
        """Load the model and run it once (the first call is much slower)."""
        t0 = trace.now_ns()
        self(np.zeros(RATE, np.float32))
        ms = round((trace.now_ns() - t0) / 1e6, 1)
        trace.event("stt_warmup", model=self.s.stt_model, ms=ms)
        return ms


class SileroVAD:
    """Speech probability per 32 ms window (faster-whisper's bundled model)."""

    def __init__(self) -> None:
        _allow_duplicate_openmp()
        from faster_whisper.vad import get_vad_model

        self._session = get_vad_model().session
        self._context = np.zeros(CONTEXT, np.float32)

    def reset(self) -> None:
        self._context = np.zeros(CONTEXT, np.float32)

    def __call__(self, window: np.ndarray) -> float:
        x = np.concatenate([self._context, window.astype(np.float32)])[None, :]
        h = np.zeros((1, 1, 128), np.float32)
        c = np.zeros((1, 1, 128), np.float32)
        out, _, _ = self._session.run(None, {"input": x, "h": h, "c": c})
        self._context = window[-CONTEXT:].astype(np.float32)
        return float(np.asarray(out).reshape(-1)[0])


# --------------------------------------------------------------------------- streaming


class StreamingSTT:
    """Turns an audio stream into speech_start / partial / eou / final events."""

    def __init__(
        self,
        transcribe: Transcriber,
        vad: Callable[[np.ndarray], float],
        emit: Callable[[SttEvent], None],
        settings: Settings | None = None,
        blocking_partials: bool = False,
    ) -> None:
        self.s = settings or get_settings()
        self.blocking_partials = blocking_partials
        self.transcribe = transcribe
        self.vad = vad
        self.emit = emit
        self._pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="stt")
        self._audio = np.zeros(0, np.float32)  # everything heard so far
        self._pending = np.zeros(0, np.float32)  # not yet run through the VAD
        self._pos = 0  # samples consumed by the VAD
        self._reset_utterance()
        self._seq = 0

    def _reset_utterance(self) -> None:
        self._in_speech = False
        self._speech_run = 0
        self._silence = 0
        self._utt_start = 0
        self._speech_end = 0
        self._last_partial_pos = 0
        self._partial_task: asyncio.Task | None = None
        self._last_partial: tuple[int, str, float] | None = None  # (covers up to sample, text, ms)
        self._eou_ns = 0

    @staticmethod
    def _ms(samples: int) -> float:
        return round(samples * 1000 / RATE, 1)

    def _event(self, kind: str, text: str, audio_samples: int, compute_ms: float | None = None,
               **extra) -> SttEvent:
        self._seq += 1
        ev = SttEvent(kind, text, trace.now_ns(), self._ms(audio_samples), compute_ms, self._seq)
        trace.event(f"stt_{kind}", text=text, audio_ms=ev.audio_ms, compute_ms=compute_ms,
                    seq=ev.seq, **extra)
        self.emit(ev)
        return ev

    async def _run_transcribe(self, start: int, end: int) -> tuple[str, float]:
        audio = self._audio[start:end].copy()
        t0 = trace.now_ns()
        text = await asyncio.get_running_loop().run_in_executor(self._pool, self.transcribe, audio)
        return text, round((trace.now_ns() - t0) / 1e6, 1)

    async def _partial(self, start: int, end: int) -> None:
        text, ms = await self._run_transcribe(start, end)
        self._last_partial = (end, text, ms)
        if self._in_speech and text:  # once end of utterance fired, it feeds the final instead
            self._event("partial", text, end, ms)

    async def _finalize(self, eou_pos: int) -> None:
        self._in_speech = False  # no partial is emitted from here on
        self._eou_ns = trace.now_ns()
        self._event("eou", "", eou_pos, speech_end_ms=self._ms(self._speech_end))
        if self._partial_task is not None:
            # a partial still running may already cover all the speech
            await asyncio.gather(self._partial_task, return_exceptions=True)
        last = self._last_partial
        reuse = last is not None and bool(last[1]) and last[0] >= self._speech_end
        if reuse:
            text, ms = last[1], last[2]  # compute of the partial it reuses
        else:
            end = min(len(self._audio), self._speech_end + int(0.2 * RATE))
            text, ms = await self._run_transcribe(self._utt_start, end)
        self._event("final", text, eou_pos, ms, reused_partial=reuse,
                    since_eou_ms=round((trace.now_ns() - self._eou_ns) / 1e6, 1))
        self._reset_utterance()

    async def feed(self, chunk: np.ndarray) -> None:
        """Consume audio (float32 in [-1, 1] or int16)."""
        if chunk.dtype == np.int16:
            chunk = chunk.astype(np.float32) / 32768.0
        self._audio = np.concatenate([self._audio, chunk.astype(np.float32)])
        self._pending = np.concatenate([self._pending, chunk.astype(np.float32)])
        s = self.s
        while len(self._pending) >= WINDOW:
            win, self._pending = self._pending[:WINDOW], self._pending[WINDOW:]
            p = self.vad(win)
            self._pos += WINDOW
            if not self._in_speech:
                self._speech_run = self._speech_run + 1 if p >= s.stt_vad_on else 0
                if self._speech_run >= 2:
                    self._in_speech = True
                    self._utt_start = max(0, self._pos - 2 * WINDOW - int(s.stt_preroll_ms * RATE / 1000))
                    self._speech_end = self._pos
                    self._last_partial_pos = self._utt_start
                    self._event("speech_start", "", self._pos)
                continue
            if p >= s.stt_vad_off:
                self._silence = 0
                self._speech_end = self._pos
            else:
                self._silence += WINDOW
                if self._silence * 1000 / RATE >= s.stt_eou_silence_ms:
                    await self._finalize(self._pos)
                    continue
            due = self._pos - self._last_partial_pos >= s.stt_partial_interval_ms * RATE / 1000
            busy = self._partial_task is not None and not self._partial_task.done()
            if due and not busy:
                self._last_partial_pos = self._pos
                job = self._partial(self._utt_start, self._pos)
                if self.blocking_partials:
                    await job  # audio waits for compute (deterministic tests)
                else:
                    self._partial_task = asyncio.create_task(job)

    async def flush(self) -> None:
        """End of the audio stream: finish an utterance still in progress."""
        if self._in_speech:
            await self._finalize(self._pos)

    async def run(self, source: AsyncIterator[np.ndarray]) -> None:
        try:
            async for chunk in source:
                await self.feed(chunk)
                await asyncio.sleep(0)  # let a finished partial report before more audio
            await self.flush()
        finally:
            self._pool.shutdown(wait=False)


# --------------------------------------------------------------------------- audio sources


def read_wav(path: str | Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16 kHz mono 16-bit PCM")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


async def wav_source(path: str | Path, realtime: bool = True, chunk_ms: int = 32,
                     tail_silence_s: float = 1.0) -> AsyncIterator[np.ndarray]:
    """Play a WAV fixture as if it came from the mic: fixed-size chunks, paced
    by the wall clock (``realtime``), then silence so end of utterance fires."""
    audio = read_wav(path)
    audio = np.concatenate([audio, np.zeros(int(tail_silence_s * RATE), np.float32)])
    step = int(RATE * chunk_ms / 1000)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    trace.event("audio_source", kind="wav", path=str(path), seconds=round(len(audio) / RATE, 2),
                realtime=realtime)
    for i in range(0, len(audio), step):
        if realtime:
            delay = t0 + i / RATE - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
        yield audio[i:i + step]


async def mic_source(chunk_ms: int = 32, device: int | str | None = None) -> AsyncIterator[np.ndarray]:
    """The default microphone, 16 kHz mono float32, until cancelled."""
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    q: asyncio.Queue[np.ndarray] = asyncio.Queue()

    def callback(indata, frames, time_info, status):  # audio thread
        loop.call_soon_threadsafe(q.put_nowait, indata[:, 0].copy())

    trace.event("audio_source", kind="mic", device=device)
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", device=device,
                        blocksize=int(RATE * chunk_ms / 1000), callback=callback):
        while True:
            yield await q.get()
