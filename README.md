# VoiceGuard — Streamlit Community Cloud

Research demonstration of speaker verification, randomized digit challenges and AASIST spoof detection. This is not production authentication; synthetic voices can pass the checks.

## Deploy

Upload the contents of this folder to the root of a GitHub repository. In Streamlit Community Cloud, select the repository and branch, use `cloud_app.py` as the main file, and select **Python 3.12** under Advanced settings. No application secrets are required. Dependencies are pinned to Linux x64 CPU wheels for Python 3.12.

Public models download after the first consent acknowledgement. This may take several minutes. Failed downloads show an error and a retry button; there are no simulated scores. Models can need downloading again after server replacement. If the hosting memory limit is exceeded, reduce concurrent use or choose hosting with more memory. Do not claim deployment success until models have loaded and inference has been tested on the actual host.

## Privacy

This is hosted processing: recordings travel from the visitor's browser to the Streamlit server. Obtain consent specifically covering this processing. The application does not write participant recordings or embeddings to disk and does not call a speech API. Uploaded audio and voice embeddings are held in session memory; browser/platform buffering, operational logs and secure erasure are outside this application's control. Model resources are shared; participant embeddings and measurements are session-specific. Clear the session and close the tab after use. Downloaded CSVs remain on the visitor's device.

This package includes no participant audio, voice embeddings, results CSVs, account credentials or private test reports. Keep those out of the repository. Repository visibility and app access are configured separately in GitHub and Streamlit.

## Research controls

The primary speaker threshold is 0.25 in every mode. Spoof detection is an additional experimental check with its own threshold, default 0.0, not a probability. Keep thresholds fixed within an evaluation batch. AASIST scores the entire waveform with full final overlapping windows (`full-tail-v2`). A sample passes the spoof check only if its lowest bona-fide logit margin is strictly above the selected threshold. Known limitations include genuine rejections and synthetic acceptances.

## Upstream models

- SpeechBrain ECAPA-TDNN: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb
- Vosk small English: https://alphacephei.com/vosk/models
- AASIST: https://github.com/clovaai/aasist

AASIST license, notices and provenance are retained under `voiceguard/vendor/aasist/`. Public model revisions and checkpoint hashes are recorded by the setup scripts.
