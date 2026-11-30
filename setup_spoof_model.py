"""Download only the pinned official AASIST checkpoint; never read user audio."""
import hashlib
import json
from pathlib import Path
import urllib.request
from voiceguard.spoof import REVISION, WEIGHTS_SHA256, MODEL_ID


def setup():
    folder = Path(__file__).resolve().parent / 'models' / 'aasist'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'AASIST.pth'
    url = f'https://raw.githubusercontent.com/clovaai/aasist/{REVISION}/models/weights/AASIST.pth'
    if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        print('Downloading official AASIST checkpoint (approximately 1.3 MB)...', flush=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != WEIGHTS_SHA256:
            raise ValueError('Downloaded AASIST checksum mismatch; model not installed.')
        temporary = folder / 'AASIST.download'
        temporary.write_bytes(data)
        temporary.replace(target)
    (folder / 'manifest.json').write_text(json.dumps(dict(model=MODEL_ID, url=url, sha256=WEIGHTS_SHA256), indent=2))
    print('AASIST is ready for offline CPU inference.')


if __name__ == '__main__':
    setup()
