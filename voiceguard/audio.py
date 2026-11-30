"""Bounded in-memory WAV decoding and 16 kHz mono conversion."""
import io
import math
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

MAX_BYTES = 20 * 1024 * 1024


def decode_wav(data, minimum=1.0):
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Provide a WAV file no larger than 20 MB.')
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            if f.format not in ('WAV', 'WAVEX'):
                raise ValueError('Only WAV audio is accepted.')
            if f.channels not in (1, 2) or not 8000 <= f.samplerate <= 96000:
                raise ValueError('Use mono/stereo WAV at 8–96 kHz.')
            duration = len(f) / f.samplerate
            if not minimum <= duration <= 30:
                raise ValueError(f'Audio must be {minimum:g}–30 seconds long.')
            rate = f.samplerate
            samples = f.read(dtype='float32', always_2d=True).mean(axis=1)
    except (RuntimeError, sf.LibsndfileError) as exc:
        raise ValueError('Unable to decode this WAV file.') from exc
    if not np.isfinite(samples).all():
        raise ValueError('Audio contains non-finite samples.')
    if np.max(np.abs(samples)) > 1.01:
        raise ValueError('Audio exceeds the valid amplitude range.')
    if float(np.sqrt(np.mean(samples ** 2))) < 0.002:
        raise ValueError('Audio is silent or too quiet. Record closer to the microphone.')
    divisor = math.gcd(rate, 16000)
    samples = resample_poly(samples, 16000 // divisor, rate // divisor).astype('float32')
    return np.clip(samples, -1, 1), duration


def pcm16(samples):
    return (np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes()
