"""Normalize a downloaded recording (MP3 or WAV, any sample rate/channel
layout) into the mono 16kHz 16-bit PCM WAV that audio_features.py and the
Gemini pipeline both expect, with a duration/integrity check.

Decoding goes through PyAV, which bundles its own FFmpeg libraries, so no
system ffmpeg install is required.
"""
from __future__ import annotations

import logging
import wave
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

logger = logging.getLogger("callgrade")

TARGET_SAMPLE_RATE = 16000
DEFAULT_MIN_DURATION_SEC = 20.0  # matches settings.ini's Sampling.min_duration_sec default


@dataclass
class AudioPrepResult:
    ok: bool
    output_path: Path | None
    duration_sec: float
    error: str | None = None


def normalize_to_wav(
    input_path: Path,
    output_path: Path,
    min_duration_sec: float = DEFAULT_MIN_DURATION_SEC,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> AudioPrepResult:
    """Decode input_path (mp3/wav/anything FFmpeg can read) and write a mono
    16-bit PCM WAV at target_sample_rate to output_path.

    Flags the result not-ok (without raising) for a corrupt/unreadable file,
    a file with no audio stream, or a decoded duration below
    min_duration_sec — callers decide whether to skip/log/retry.
    """
    try:
        container = av.open(str(input_path))
    except Exception as e:
        return AudioPrepResult(ok=False, output_path=None, duration_sec=0.0, error=f"could not open: {e}")

    try:
        if not container.streams.audio:
            return AudioPrepResult(ok=False, output_path=None, duration_sec=0.0, error="no audio stream")
        audio_stream = container.streams.audio[0]

        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=target_sample_rate)
        chunks: list[np.ndarray] = []
        try:
            for frame in container.decode(audio_stream):
                for resampled in resampler.resample(frame) or []:
                    chunks.append(resampled.to_ndarray().reshape(-1))
            for resampled in resampler.resample(None) or []:
                chunks.append(resampled.to_ndarray().reshape(-1))
        except Exception as e:
            return AudioPrepResult(ok=False, output_path=None, duration_sec=0.0, error=f"decode failed: {e}")
    finally:
        container.close()

    if not chunks:
        return AudioPrepResult(ok=False, output_path=None, duration_sec=0.0, error="decoded zero audio frames")

    samples = np.concatenate(chunks).astype(np.int16)
    duration_sec = len(samples) / target_sample_rate

    if duration_sec < min_duration_sec:
        return AudioPrepResult(
            ok=False,
            output_path=None,
            duration_sec=duration_sec,
            error=f"duration {duration_sec:.1f}s below minimum {min_duration_sec:.1f}s",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sample_rate)
        wf.writeframes(samples.tobytes())

    return AudioPrepResult(ok=True, output_path=output_path, duration_sec=duration_sec, error=None)
