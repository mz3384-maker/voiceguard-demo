"""Explicit network-only setup. No user audio is read or transmitted."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
VOSK_NAME = 'vosk-model-small-en-us-0.15'
ECAPA_REVISION = '0f99f2d0ebe89ac095bcc5903c4dd8f72b367286'


def setup(root):
    os.environ.pop('HF_HUB_OFFLINE', None)
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['HF_HOME'] = str(root / '.hf-cache')
    from huggingface_hub import snapshot_download
    root.mkdir(parents=True, exist_ok=True)
    repo = 'speechbrain/spkrec-ecapa-voxceleb'
    revision = ECAPA_REVISION
    print(f'Downloading ECAPA revision {revision}', flush=True)
    snapshot_download(repo, revision=revision, local_dir=str(root / 'ecapa'),
                      allow_patterns=['hyperparams.yaml', '*.ckpt', 'label_encoder.txt'])
    archive = root / (VOSK_NAME + '.zip')
    if not (root / VOSK_NAME / 'am' / 'final.mdl').is_file():
        print('Downloading small English Vosk model', flush=True)
        for attempt in range(3):
            if archive.exists() and zipfile.is_zipfile(archive):
                break
            offset = archive.stat().st_size if archive.exists() else 0
            request = urllib.request.Request(f'https://alphacephei.com/vosk/models/{VOSK_NAME}.zip',
                                             headers={'Range': f'bytes={offset}-'} if offset else {})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    resumed = response.status == 206 and response.headers.get('Content-Range', '').startswith(f'bytes {offset}-')
                    with archive.open('ab' if resumed else 'wb') as output:
                        received = offset if resumed else 0
                        while chunk := response.read(1024 * 1024):
                            output.write(chunk)
                            received += len(chunk)
                            print(f'Vosk: {received // (1024 * 1024)} MB received', flush=True)
            except (OSError, TimeoutError) as exc:
                print(f'Download interrupted (attempt {attempt+1}/3): {exc}', flush=True)
        if not zipfile.is_zipfile(archive):
            raise RuntimeError('Vosk download is incomplete. Rerun setup_models.py to resume, or download and extract the model manually; see README.')
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                target = (root / member.filename).resolve()
                if not target.is_relative_to(root.resolve()):
                    raise ValueError('Unsafe path in model archive')
            z.extractall(root)
        archive.unlink()
    checksums = {}
    for folder in (root / 'ecapa', root / VOSK_NAME):
        for file in folder.rglob('*'):
            if file.is_file() and '.cache' not in file.parts:
                checksums[str(file.relative_to(root))] = hashlib.sha256(file.read_bytes()).hexdigest()
    (root / 'manifest.json').write_text(json.dumps({'ecapa_revision': revision, 'vosk': VOSK_NAME,
                                                  'sha256': checksums}, indent=2), encoding='utf-8')
    print('Models downloaded. Inference can now run offline.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'models')
    args = parser.parse_args()
    setup(args.directory.resolve())
