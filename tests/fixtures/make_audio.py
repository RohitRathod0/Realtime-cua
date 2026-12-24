"""Regenerate the voice fixtures with Windows SAPI text-to-speech (offline).

    python tests/fixtures/make_audio.py

Writes 16 kHz mono 16-bit WAVs next to this file, each padded with 0.4 s of
silence before the speech and 1.2 s after it (room for end-of-utterance
detection):

  voice_click.wav       "click the blue continue button"
  voice_correction.wav  "open the settings, no, open the profile page"
"""

from __future__ import annotations

import tempfile
import wave
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent
RATE = 16000
LEAD_S, TAIL_S = 0.4, 1.2
FIXTURES = {
    "voice_click.wav": "click the blue continue button",
    "voice_correction.wav": "open the settings, no, open the profile page",
}
SAFT16kHz16BitMono = 18
SSFMCreateForWrite = 3


def speak_to_pcm(text: str, rate: int = 0) -> np.ndarray:
    import win32com.client

    tmp = Path(tempfile.mkdtemp()) / "tts.wav"
    stream = win32com.client.Dispatch("SAPI.SpFileStream")
    fmt = win32com.client.Dispatch("SAPI.SpAudioFormat")
    fmt.Type = SAFT16kHz16BitMono
    stream.Format = fmt
    stream.Open(str(tmp), SSFMCreateForWrite)
    voice = win32com.client.Dispatch("SAPI.SpVoice")
    voice.Rate = rate
    voice.AudioOutputStream = stream
    voice.Speak(text)
    stream.Close()
    with wave.open(str(tmp), "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def write_wav(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.astype(np.int16).tobytes())


def main() -> None:
    for name, text in FIXTURES.items():
        speech = speak_to_pcm(text)
        pcm = np.concatenate([np.zeros(int(LEAD_S * RATE), np.int16), speech,
                              np.zeros(int(TAIL_S * RATE), np.int16)])
        write_wav(OUT / name, pcm)
        print(f"wrote {OUT / name}  {len(pcm) / RATE:.2f} s  {text!r}")


if __name__ == "__main__":
    main()
