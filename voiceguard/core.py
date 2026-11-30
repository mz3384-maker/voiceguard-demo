"""Challenge lifecycle and experimental decisions; no model dependencies."""
from dataclasses import dataclass, field
import csv
import io
import math
import secrets
import time
import uuid

PRIMARY_THRESHOLD = 0.25
WORDS = 'zero one two three four five six seven eight nine'.split()


@dataclass
class Challenge:
    digits: str
    issued_at: float
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    used: bool = False
    ttl: float = 120.0

    @classmethod
    def create(cls):
        return cls(''.join(str(secrets.randbelow(10)) for _ in range(4)), time.monotonic())

    def consume(self, now=None):
        now = time.monotonic() if now is None else now
        if self.used:
            raise ValueError('Challenge already used. Generate a new challenge.')
        self.used = True  # Invalid/expired attempts cannot retry the same challenge.
        if not 0 <= now - self.issued_at < self.ttl:
            raise ValueError('Challenge expired. Generate a new challenge.')
        return self.digits


def parse_digits(text):
    tokens = text.lower().split()
    if len(tokens) != 4:
        return None
    mapping = {w: str(i) for i, w in enumerate(WORDS)}
    mapping.update({str(i): str(i) for i in range(10)})
    if any(t not in mapping for t in tokens):
        return None
    return ''.join(mapping[t] for t in tokens)


def decide(score, mode, challenge_ok=None, threshold=PRIMARY_THRESHOLD, spoof_ok=None):
    if mode not in ('baseline', 'challenge', 'protected'):
        raise ValueError('Unknown mode')
    if not math.isfinite(score) or not -1 <= score <= 1:
        raise ValueError('Invalid cosine score')
    if not math.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError('Invalid threshold')
    return (score >= threshold and (mode == 'baseline' or challenge_ok is True)
            and (mode != 'protected' or spoof_ok is True))


FIELDS = ['attempt_id', 'pair_id', 'utc', 'trial_label', 'mode', 'source',
          'audio_sha256', 'challenge_id', 'expected_digits', 'recognized_digits',
          'challenge_ok', 'cosine', 'primary_threshold', 'primary_accepted',
          'tuned_threshold', 'tuned_accepted', 'duration_s', 'decode_ms',
          'speaker_ms', 'asr_ms', 'total_ms', 'error', 'spoof_model', 'spoof_score',
          'spoof_threshold', 'spoof_ok', 'spoof_windows', 'spoof_window_scores', 'spoof_ms']


def csv_bytes(rows):
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=FIELDS, extrasaction='raise')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode('utf-8-sig')
