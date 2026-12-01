import wave

import numpy as np

from src.audio_prep import normalize_to_wav

SOURCE_SAMPLE_RATE = 44100


def _write_wav(path, samples: np.ndarray, n_channels: int, sample_rate: int = SOURCE_SAMPLE_RATE) -> None:
    pcm = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _tone(duration_sec: float, freq_hz: float = 220.0, sample_rate: int = SOURCE_SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(duration_sec * sample_rate)) / sample_rate
    return 0.5 * np.sin(2 * np.pi * freq_hz * t)


def test_stereo_wav_is_normalized_to_mono_16khz(tmp_path):
    src = tmp_path / "stereo_source.wav"
    mono = _tone(2.0)
    stereo = np.stack([mono, mono], axis=1).reshape(-1)
    _write_wav(src, stereo, n_channels=2)

    out = tmp_path / "normalized.wav"
    result = normalize_to_wav(src, out, min_duration_sec=1.0)

    assert result.ok
    assert result.output_path == out
    assert result.duration_sec == 2.0
    with wave.open(str(out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2


def test_short_recording_is_rejected_below_min_duration(tmp_path):
    src = tmp_path / "short_source.wav"
    _write_wav(src, _tone(1.0), n_channels=1)

    out = tmp_path / "normalized.wav"
    result = normalize_to_wav(src, out, min_duration_sec=20.0)

    assert not result.ok
    assert result.output_path is None
    assert "below minimum" in result.error
    assert not out.exists()


def test_corrupt_file_is_rejected_not_raised(tmp_path):
    src = tmp_path / "garbage.wav"
    src.write_bytes(b"this is not a real audio file" * 20)

    out = tmp_path / "normalized.wav"
    result = normalize_to_wav(src, out, min_duration_sec=1.0)

    assert not result.ok
    assert result.error is not None


def test_missing_file_is_rejected_not_raised(tmp_path):
    out = tmp_path / "normalized.wav"
    result = normalize_to_wav(tmp_path / "does_not_exist.wav", out, min_duration_sec=1.0)

    assert not result.ok
    assert result.error is not None
