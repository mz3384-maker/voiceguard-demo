"""Download only public model files before accepting audio in hosted mode."""
import os
from pathlib import Path
import subprocess
import sys
import threading

_SETUP_LOCK = threading.Lock()


def ensure_cloud_models(root):
    root = Path(root).resolve()
    with _SETUP_LOCK:
        files = [root / 'models' / 'ecapa' / name for name in
                 ('hyperparams.yaml', 'embedding_model.ckpt', 'classifier.ckpt',
                  'mean_var_norm_emb.ckpt', 'label_encoder.txt')]
        files += [root / 'models' / 'vosk-model-small-en-us-0.15' / 'am' / 'final.mdl']
        env = dict(os.environ, HF_HUB_OFFLINE='0', HF_HUB_DISABLE_TELEMETRY='1')
        scripts = []
        if not all(path.is_file() for path in files):
            scripts.append('setup_models.py')
        # This small setup also checks the pinned checkpoint hash on every cold start.
        scripts.append('setup_spoof_model.py')
        for script in scripts:
            try:
                subprocess.run([sys.executable, str(root / script)], cwd=root, env=env,
                               check=True, timeout=900, capture_output=True, text=True)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError('Public model download timed out. Retry setup; an interrupted Vosk download can resume.') from exc
            except subprocess.CalledProcessError as exc:
                # Child setup never reads user audio; detail goes to server logs only.
                print(f'{script} failed: {exc.stderr[-3000:]}', flush=True)
                raise RuntimeError('Public model setup failed. Check the Streamlit server logs and retry.') from exc
