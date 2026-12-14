"""Audio-only feature extraction for the B1 (no-LLM) rule-based baseline.

Produces the AudioFeatures consumed by src/baseline/rule_scorer.py from a
normalized mono WAV file (see audio_prep.py), using plain signal processing
only — no ASR, no diarization model, no transcript. That keeps B1 a genuine
"No LLM" baseline to compare the LLM-based and hybrid methods (M1/M3)
against.

Pipeline:
1. Energy-based voice activity detection (VAD) — classify each short frame
   as speech or silence relative to the call's own peak loudness.
2. Turn segmentation — group speech frames into turns, merging pauses
   shorter than MIN_PAUSE_SEC so a single sentence isn't split into many
   turns.
3. Speaker-turn heuristic — alternate turns between Agent/Customer,
   starting with the Agent (sales calls, where the
   agent opens the call). This is a weak proxy, not real speaker
   diarization, and is the main limitation to call out when comparing B1
   against methods that have the real transcript.
4. Speaking-rate proxy — count syllable-like envelope peaks in the agent's
   speech and divide by the agent's speech duration. This approximates
   "words per second" without doing real ASR.
"""
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AudioFeatures:
    """Coarse per-call audio statistics.

    talk_ratio: fraction of the call duration that is speech (either side).
    agent_talk_ratio: fraction of speech time attributed to the agent (0-1).
    silence_ratio: fraction of the call duration that is silence.
    speaking_rate_wps: agent speaking rate in words (or syllables) per second;
        0.0 if not estimated.
    duration_sec: total call duration in seconds.
    """

    duration_sec: float
    talk_ratio: float
    agent_talk_ratio: float
    silence_ratio: float
    speaking_rate_wps: float = 0.0


def features_text(f: AudioFeatures) -> str:
    return (
        f"duration_sec={f.duration_sec:.2f}, talk_ratio={f.talk_ratio:.2f}, "
        f"agent_talk_ratio={f.agent_talk_ratio:.2f}, silence_ratio={f.silence_ratio:.2f}, "
        f"speaking_rate_wps={f.speaking_rate_wps:.2f}"
    )


FRAME_MS = 25.0
HOP_MS = 10.0
VAD_MARGIN_DB = 28.0  # a frame counts as speech if it's within this many dB of the call's peak
MIN_PAUSE_SEC = 0.5  # silence shorter than this doesn't split a turn
ENVELOPE_SMOOTH_MS = 20.0
SYLLABLE_MIN_INTERVAL_SEC = 0.12  # caps the syllable rate at ~8.3/sec
SILENCE_FLOOR_DB = -90.0  # rms_db for an all-zero frame
ABSOLUTE_SILENCE_DB = -60.0  # below this, the whole clip is silence regardless of the relative VAD margin


def _read_mono_pcm16(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sample_width != 2:
        raise ValueError(f"{wav_path}: expected 16-bit PCM WAV, got sampwidth={sample_width}")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    samples /= 32768.0
    return samples, sample_rate


def _frame_rms_db(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int, int]:
    frame_len = max(1, int(sample_rate * FRAME_MS / 1000))
    hop_len = max(1, int(sample_rate * HOP_MS / 1000))
    n_frames = max(0, (len(samples) - frame_len) // hop_len + 1)

    rms_db = np.full(n_frames, SILENCE_FLOOR_DB)
    for i in range(n_frames):
        start = i * hop_len
        frame = samples[start : start + frame_len]
        rms = np.sqrt(np.mean(frame**2))
        if rms > 0:
            rms_db[i] = 20 * np.log10(rms)
    return rms_db, frame_len, hop_len


def _group_into_turns(speech_mask: np.ndarray, hop_sec: float) -> list[tuple[int, int]]:
    """Merge speech frames into (start, end) frame-index turns, closing a
    pause of pause_frames consecutive silent frames into a new turn only if
    it's at least MIN_PAUSE_SEC long."""
    min_pause_frames = max(1, int(round(MIN_PAUSE_SEC / hop_sec)))
    turns: list[tuple[int, int]] = []
    turn_start = None
    silence_run = 0

    for i, is_speech in enumerate(speech_mask):
        if is_speech:
            if turn_start is None:
                turn_start = i
            silence_run = 0
        elif turn_start is not None:
            silence_run += 1
            if silence_run >= min_pause_frames:
                turns.append((turn_start, i - silence_run))
                turn_start = None
                silence_run = 0

    if turn_start is not None:
        last_speech = len(speech_mask) - silence_run
        turns.append((turn_start, last_speech))
    return turns


def _count_syllable_peaks(samples: np.ndarray, sample_rate: int, speech_sample_ranges: list[tuple[int, int]]) -> int:
    if not speech_sample_ranges:
        return 0

    smooth_len = max(1, int(sample_rate * ENVELOPE_SMOOTH_MS / 1000))
    kernel = np.ones(smooth_len) / smooth_len
    min_interval_samples = max(1, int(sample_rate * SYLLABLE_MIN_INTERVAL_SEC))

    total_peaks = 0
    for start, end in speech_sample_ranges:
        segment = samples[start:end]
        if len(segment) < smooth_len:
            continue
        envelope = np.convolve(np.abs(segment), kernel, mode="same")
        peak_threshold = envelope.max() * 0.3 if envelope.max() > 0 else 0
        if peak_threshold <= 0:
            continue

        candidates = np.where(
            (envelope > peak_threshold)
            & (envelope >= np.roll(envelope, 1))
            & (envelope >= np.roll(envelope, -1))
        )[0]
        # Greedy non-max suppression: strongest peaks first, drop anything
        # within min_interval_samples of an already-accepted peak.
        accepted: list[int] = []
        for idx in sorted(candidates, key=lambda i: -envelope[i]):
            if all(abs(idx - a) >= min_interval_samples for a in accepted):
                accepted.append(idx)
        total_peaks += len(accepted)
    return total_peaks


def extract_features(wav_path: Path) -> AudioFeatures:
    samples, sample_rate = _read_mono_pcm16(wav_path)
    duration_sec = len(samples) / sample_rate if sample_rate else 0.0

    if len(samples) == 0:
        return AudioFeatures(duration_sec=0.0, talk_ratio=0.0, agent_talk_ratio=0.0, silence_ratio=1.0)

    rms_db, frame_len, hop_len = _frame_rms_db(samples, sample_rate)
    if len(rms_db) == 0:
        return AudioFeatures(duration_sec=duration_sec, talk_ratio=0.0, agent_talk_ratio=0.0, silence_ratio=1.0)

    if rms_db.max() <= ABSOLUTE_SILENCE_DB:
        speech_mask = np.zeros_like(rms_db, dtype=bool)
    else:
        threshold_db = rms_db.max() - VAD_MARGIN_DB
        speech_mask = rms_db >= threshold_db

    talk_ratio = float(speech_mask.mean())
    silence_ratio = 1.0 - talk_ratio

    hop_sec = hop_len / sample_rate
    turns = _group_into_turns(speech_mask, hop_sec)

    if not turns:
        return AudioFeatures(
            duration_sec=duration_sec,
            talk_ratio=talk_ratio,
            agent_talk_ratio=0.0,
            silence_ratio=silence_ratio,
        )

    # Alternate turns Agent (even index, starting first) / Customer (odd index).
    agent_turns = turns[0::2]
    customer_turns = turns[1::2]

    def speech_frame_count(turn_list: list[tuple[int, int]]) -> int:
        return sum(int(speech_mask[start:end].sum()) for start, end in turn_list)

    agent_speech_frames = speech_frame_count(agent_turns)
    customer_speech_frames = speech_frame_count(customer_turns)
    total_speech_frames = agent_speech_frames + customer_speech_frames
    agent_talk_ratio = agent_speech_frames / total_speech_frames if total_speech_frames else 0.0

    agent_sample_ranges = [
        (start * hop_len, min(len(samples), end * hop_len + frame_len)) for start, end in agent_turns
    ]
    agent_speech_sec = agent_speech_frames * hop_sec
    syllable_peaks = _count_syllable_peaks(samples, sample_rate, agent_sample_ranges)
    speaking_rate_wps = syllable_peaks / agent_speech_sec if agent_speech_sec > 0 else 0.0

    return AudioFeatures(
        duration_sec=duration_sec,
        talk_ratio=talk_ratio,
        agent_talk_ratio=agent_talk_ratio,
        silence_ratio=silence_ratio,
        speaking_rate_wps=speaking_rate_wps,
    )
