"""Offline CPU AASIST inference, covering the complete submitted waveform."""
import hashlib
import json
from pathlib import Path
import threading
import numpy as np

REVISION = 'a04c9863f63d44471dde8a6abcb3b082b07cd1d1'
WEIGHTS_SHA256 = '51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0'
PIPELINE_VERSION = 'full-tail-v2'
MODEL_ID = 'AASIST-ASVspoof2019-LA:' + REVISION + ':' + PIPELINE_VERSION
WINDOW = 64600


def windows(samples):
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError('Spoof detection requires finite mono audio.')
    if len(samples) < WINDOW:
        # Repeat only when the entire recording is shorter than a model window.
        yield np.tile(samples, (WINDOW + len(samples) - 1) // len(samples))[:WINDOW].copy()
        return
    starts = list(range(0, len(samples) - WINDOW + 1, WINDOW))
    if starts[-1] != len(samples) - WINDOW:
        # Anchor a full final window to the end, preserving context around the tail.
        starts.append(len(samples) - WINDOW)
    for offset in starts:
        yield samples[offset:offset + WINDOW].copy()


class SpoofModel:
    def __init__(self, directory):
        import torch
        from .vendor.aasist.AASIST import Model
        path = Path(directory) / 'AASIST.pth'
        if not path.is_file():
            raise FileNotFoundError('AASIST model missing. Run python setup_spoof_model.py.')
        if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA256:
            raise ValueError('AASIST checkpoint checksum mismatch. Run python setup_spoof_model.py.')
        config = json.loads((Path(__file__).parent / 'vendor' / 'aasist' / 'AASIST.conf').read_text())
        torch.set_num_threads(2)
        self.torch = torch
        self.lock = threading.Lock()
        self.model = Model(config['model_config']).cpu().eval()
        self.model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)

    def analyze(self, samples):
        margins = []
        with self.lock, self.torch.inference_mode():
            for window in windows(samples):
                _, logits = self.model(self.torch.from_numpy(window).unsqueeze(0))
                if logits.shape != (1, 2) or not self.torch.isfinite(logits).all():
                    raise ValueError('Invalid AASIST output')
                # Upstream labels: 0 = spoof, 1 = bona fide.
                margins.append(float(logits[0, 1] - logits[0, 0]))
        return {'score': min(margins), 'windows': len(margins), 'window_scores': margins}
