import wave
from pathlib import Path

import numpy as np
import pytest

from src.baseline.audio_features import extract_features

SAMPLE_RATE = 16000


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    pcm = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _tone_burst(duration_sec: float, freq_hz: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(duration_sec * sample_rate)) / sample_rate
    return 0.8 * np.sin(2 * np.pi * freq_hz * t)


def _silence(duration_sec: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    return np.zeros(int(duration_sec * sample_rate))


def _pulsed_tone(duration_sec: float, freq_hz: float, pulse_hz: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """A tone amplitude-modulated into separate pulses, to emulate syllable-like peaks."""
    t = np.arange(int(duration_sec * sample_rate)) / sample_rate
    carrier = np.sin(2 * np.pi * freq_hz * t)
    envelope = (np.sin(2 * np.pi * pulse_hz * t) > 0.8).astype(float)
    return 0.8 * carrier * envelope


def test_pure_silence_has_no_talk(tmp_path):
    wav_path = tmp_path / "silence.wav"
    _write_wav(wav_path, _silence(2.0))
    features = extract_features(wav_path)
    assert features.talk_ratio == 0.0
    assert features.silence_ratio == 1.0
    assert features.agent_talk_ratio == 0.0
    assert features.duration_sec == pytest.approx(2.0, abs=0.01)


def test_continuous_tone_is_mostly_talk(tmp_path):
    wav_path = tmp_path / "tone.wav"
    _write_wav(wav_path, _tone_burst(2.0, 200))
    features = extract_features(wav_path)
    assert features.talk_ratio > 0.9
    assert features.silence_ratio < 0.1


def test_alternating_speech_splits_agent_and_customer(tmp_path):
    audio = np.concatenate(
        [
            _tone_burst(1.0, 150),  # agent turn 1
            _silence(1.0),
            _tone_burst(1.0, 300),  # customer turn 1
            _silence(1.0),
            _tone_burst(1.0, 150),  # agent turn 2
        ]
    )
    wav_path = tmp_path / "conversation.wav"
    _write_wav(wav_path, audio)
    features = extract_features(wav_path)
    # Agent turns (1+2) together are twice the speech time of the customer's single turn.
    assert features.agent_talk_ratio > 0.6


def test_pulsed_tone_yields_positive_speaking_rate(tmp_path):
    audio = _pulsed_tone(2.0, freq_hz=200, pulse_hz=4.0)
    wav_path = tmp_path / "pulsed.wav"
    _write_wav(wav_path, audio)
    features = extract_features(wav_path)
    assert features.speaking_rate_wps > 0.0


def test_stereo_input_is_downmixed(tmp_path):
    mono = _tone_burst(1.0, 200)
    stereo = np.stack([mono, mono], axis=1).reshape(-1)
    wav_path = tmp_path / "stereo.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        pcm = np.clip(stereo * 32767, -32768, 32767).astype(np.int16)
        wf.writeframes(pcm.tobytes())
    features = extract_features(wav_path)
    assert features.duration_sec == pytest.approx(1.0, abs=0.01)
    assert features.talk_ratio > 0.9
