"""One submitted WAV, shared measurements, independently reported mode decisions."""
from datetime import datetime, timezone
import hashlib
import time
import uuid
import json
import math
from .audio import decode_wav
from .core import PRIMARY_THRESHOLD, decide


def run_attempt(data, enrollment, speaker, digits_model=None, challenge=None,
                modes=('baseline',), tuned=None, label='genuine', source='upload',
                spoof_model=None, spoof_threshold=0.0):
    started = time.perf_counter()
    pair_id = uuid.uuid4().hex
    common = dict(pair_id=pair_id, utc=datetime.now(timezone.utc).isoformat(),
                  trial_label=label, source=source,
                  audio_sha256=hashlib.sha256(data).hexdigest(),
                  primary_threshold=PRIMARY_THRESHOLD, tuned_threshold=tuned,
                  challenge_id=challenge.id if challenge else '',
                  expected_digits='', recognized_digits='', challenge_ok=None,
                  cosine=None, duration_s=None, decode_ms=0, speaker_ms=0, asr_ms=0,
                  error='')
    challenge_error = ''
    spoof_error = ''
    spoof_fields = dict(spoof_model='', spoof_score=None, spoof_threshold=None, spoof_ok=None,
                        spoof_windows=None, spoof_window_scores='', spoof_ms=0)
    if 'protected' in modes:
        from .spoof import MODEL_ID
        spoof_fields.update(spoof_model=MODEL_ID, spoof_threshold=spoof_threshold)
    baseline_ms = None
    challenge_ms = None
    needs_challenge = any(m in ('challenge', 'protected') for m in modes)
    if needs_challenge:
        try:
            if challenge is None:
                raise ValueError('Generate a challenge before submitting.')
            common['expected_digits'] = challenge.consume()
        except ValueError as exc:
            challenge_error = str(exc)
    try:
        stamp = time.perf_counter()
        try:
            samples, common['duration_s'] = decode_wav(data)
        finally:
            common['decode_ms'] = (time.perf_counter() - stamp) * 1000
        stamp = time.perf_counter()
        try:
            common['cosine'] = speaker.score(enrollment, samples)
        finally:
            common['speaker_ms'] = (time.perf_counter() - stamp) * 1000
        baseline_ms = (time.perf_counter() - started) * 1000
        if needs_challenge and not challenge_error:
            stamp = time.perf_counter()
            try:
                if digits_model is None:
                    raise ValueError('Vosk model is not loaded.')
                recognized = digits_model.recognize(samples)
                common['recognized_digits'] = recognized or ''
                common['challenge_ok'] = recognized == common['expected_digits']
            except Exception as exc:
                challenge_error = f'Digit recognition failed: {type(exc).__name__}: {exc}'
            finally:
                common['asr_ms'] = (time.perf_counter() - stamp) * 1000
        challenge_ms = (time.perf_counter() - started) * 1000
        if 'protected' in modes:
            stamp = time.perf_counter()
            try:
                if spoof_model is None:
                    raise ValueError('AASIST model is not loaded. Run python setup_spoof_model.py.')
                if not math.isfinite(spoof_threshold):
                    raise ValueError('Invalid spoof threshold')
                analysis = spoof_model.analyze(samples)
                if not math.isfinite(analysis['score']):
                    raise ValueError('Invalid spoof score')
                spoof_fields.update(spoof_score=analysis['score'], spoof_windows=analysis['windows'],
                                    spoof_window_scores=json.dumps(analysis['window_scores']),
                                    spoof_ok=analysis['score'] > spoof_threshold)
            except Exception as exc:
                spoof_error = f'Spoof detection failed: {type(exc).__name__}: {exc}'
            finally:
                spoof_fields['spoof_ms'] = (time.perf_counter() - stamp) * 1000
    except Exception as exc:
        common['error'] = f'{type(exc).__name__}: {exc}'
    rows = []
    for mode in modes:
        row = dict(common, attempt_id=uuid.uuid4().hex, mode=mode)
        if mode in ('challenge', 'protected') and challenge_error:
            row['error'] = '; '.join(filter(None, [row['error'], challenge_error]))
        if mode == 'protected':
            row.update(spoof_fields)
            if spoof_error:
                row['error'] = '; '.join(filter(None, [row['error'], spoof_error]))
        row['primary_accepted'] = False
        row['tuned_accepted'] = None
        if not row['error']:
            try:
                row['primary_accepted'] = decide(row['cosine'], mode, row['challenge_ok'], spoof_ok=row.get('spoof_ok'))
                if tuned is not None:
                    row['tuned_accepted'] = decide(row['cosine'], mode, row['challenge_ok'], tuned, row.get('spoof_ok'))
            except ValueError as exc:
                row['error'] = str(exc)
                row['primary_accepted'] = False
        # Mode cost excludes model loading and user speaking time; paired processing shares embedding.
        row['total_ms'] = baseline_ms if mode == 'baseline' and baseline_ms is not None else (time.perf_counter() - started) * 1000
        if mode == 'challenge' and challenge_ms is not None:
            row['total_ms'] = challenge_ms
        if mode == 'baseline':
            row.update(challenge_id='', expected_digits='', recognized_digits='', challenge_ok=None, asr_ms=0)
        rows.append(row)
    return rows
