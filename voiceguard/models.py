"""Real SpeechBrain ECAPA and local Vosk adapters (never simulated)."""
import json
from pathlib import Path
import threading
import numpy as np
from .audio import pcm16
from .core import WORDS, parse_digits


class SpeakerModel:
    def __init__(self, directory):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        directory = Path(directory).resolve()
        if not (directory / 'hyperparams.yaml').is_file():
            raise FileNotFoundError('ECAPA model missing. Run python setup_models.py first.')
        torch.set_num_threads(2)
        self.torch = torch
        self.lock = threading.Lock()
        self.model = EncoderClassifier.from_hparams(
            source=str(directory), savedir=str(directory),
            overrides={'pretrained_path': directory.as_posix()},
            run_opts={'device': 'cpu'}, local_strategy=LocalStrategy.COPY)

    def embed(self, samples):
        with self.lock, self.torch.inference_mode():
            tensor = self.torch.from_numpy(samples.copy()).unsqueeze(0)
            vector = self.model.encode_batch(tensor).detach().cpu().numpy().reshape(-1)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(vector).all() or norm <= 0:
            raise ValueError('Invalid speaker embedding')
        return vector / norm

    def score(self, enrollment, samples):
        return float(np.clip(np.dot(enrollment, self.embed(samples)), -1, 1))


class DigitModel:
    def __init__(self, directory):
        from vosk import Model, SetLogLevel
        if not (Path(directory) / 'am' / 'final.mdl').is_file():
            raise FileNotFoundError('Vosk model missing. Run python setup_models.py first.')
        SetLogLevel(-1)
        self.model = Model(str(directory))

    def recognize(self, samples):
        from vosk import KaldiRecognizer
        # All digits, never only the expected answer. Unknown speech can reject.
        recognizer = KaldiRecognizer(self.model, 16000, json.dumps(WORDS + ['[unk]']))
        raw = pcm16(samples)
        parts = []
        for offset in range(0, len(raw), 8000):
            if recognizer.AcceptWaveform(raw[offset:offset + 8000]):
                parts.append(json.loads(recognizer.Result()).get('text', ''))
        parts.append(json.loads(recognizer.FinalResult()).get('text', ''))
        return parse_digits(' '.join(parts))
