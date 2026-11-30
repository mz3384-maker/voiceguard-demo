"""Run with: python -m streamlit run app.py"""
import os
from pathlib import Path
import time

# Application inference must not contact model hubs. Downloads are a separate step.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['DO_NOT_TRACK'] = '1'

import streamlit as st
from voiceguard.audio import decode_wav
from voiceguard.core import Challenge, csv_bytes
from voiceguard.experiment import run_attempt
from voiceguard.explanations import explain_result
from voiceguard.metrics import summarize
from voiceguard.models import SpeakerModel, DigitModel
from voiceguard.spoof import SpoofModel, PIPELINE_VERSION

ROOT = Path(__file__).resolve().parent
CLOUD = os.environ.get('VOICEGUARD_CLOUD') == '1'
st.set_page_config(page_title='VoiceGuard', page_icon='🎙️', layout='wide')
st.title('VoiceGuard')
st.caption(('Hosted' if CLOUD else 'Local') + ' voice authentication lab · CPU · ECAPA-TDNN + Vosk + AASIST')
st.info('Research demo: challenge-response can reduce simple replay attacks. It is not proof of liveness and can accept a matching replay or synthetic voice with the correct digits.')

for key, value in {'rows': [], 'enrollment': None, 'challenge': None, 'generation': 0}.items():
    if key not in st.session_state:
        st.session_state[key] = value

if st.sidebar.button('Clear session and revoke consent'):
    generation = st.session_state.generation + 1
    st.session_state.clear()
    st.session_state.generation = generation
    st.rerun()

consent_text = 'I have written informed consent for all voices used here and any required course/ethics approval.'
if CLOUD:
    st.warning('Cloud processing: microphone recordings and uploads are sent to this Streamlit server. Use only voices whose owners consent to this hosted processing. This research demo is not production authentication.')
    consent_text += ' This consent includes uploading and processing these recordings on Streamlit Community Cloud.'
consent = st.checkbox(consent_text, key='consent')
if CLOUD:
    st.caption('Audio and embeddings are processed in server session memory. The application does not write recordings or embeddings to disk or send them to a speech API. Your browser and the hosting platform may retain buffers or operational logs; secure erasure is not guaranteed. Exported CSVs remain on your device. Clear the session and close the tab when finished.')
else:
    st.caption('Audio and voice embeddings stay in this local session; no recordings are written by the app. Exporting CSV saves measurements only. Close the tab and stop the server to release remaining browser/server buffers.')
if not consent:
    st.session_state.enrollment = None
    st.session_state.challenge = None
    st.stop()


@st.cache_resource
def prepare_hosted_models():
    from voiceguard.cloud_setup import ensure_cloud_models
    ensure_cloud_models(ROOT)
    return True


if CLOUD:
    try:
        with st.spinner('Preparing public models on the server. First startup may take several minutes…'):
            prepare_hosted_models()
    except Exception as exc:
        st.error(str(exc))
        if st.button('Retry model setup'):
            prepare_hosted_models.clear()
            st.rerun()
        st.stop()


@st.cache_resource
def load_speaker():
    return SpeakerModel(ROOT / 'models' / 'ecapa')


@st.cache_resource
def load_digits():
    return DigitModel(ROOT / 'models' / 'vosk-model-small-en-us-0.15')


@st.cache_resource
def load_spoof(pipeline_version=PIPELINE_VERSION):
    return SpoofModel(ROOT / 'models' / 'aasist')


with st.sidebar:
    st.write('Primary speaker threshold: **0.25 in all modes**')
    spoof_threshold = st.number_input('AASIST spoof-check threshold', -50.0, 50.0, 0.0, 0.1)
    st.caption('Protected mode requires an AASIST bona-fide margin above this threshold. Default 0 is an uncalibrated class boundary, not a validated security setting. Higher is stricter; scores are not probabilities.')
    tuned = None
    if st.checkbox('Also report a tuned threshold'):
        tuned = st.number_input('Held-out development threshold', -1.0, 1.0, 0.35, 0.01)
        st.caption('Choose using separate development data. Primary results remain at 0.25.')
    if st.button('Load local models'):
        start = time.perf_counter()
        try:
            load_speaker()
            load_digits()
            load_spoof(PIPELINE_VERSION)
            st.success(f'Models ready ({time.perf_counter()-start:.1f} s).')
        except Exception as exc:
            st.error(f'{type(exc).__name__}: {exc}')
            st.code('python setup_models.py')
            st.code('python setup_spoof_model.py')


def audio_input(prefix, challenge_key=''):
    key = f'{prefix}_{st.session_state.generation}_{challenge_key}'
    method = st.radio('Audio source', ['Record microphone', 'Upload WAV'], key=key+'_source', horizontal=True)
    if method == 'Record microphone':
        file = st.audio_input('Record your voice', key=key+'_mic')
        source = 'microphone'
    else:
        file = st.file_uploader('Choose a WAV (20 MB maximum)', type=['wav'], key=key+'_wav')
        source = 'upload'
    return file.getvalue() if file else None, source


with st.expander('1 · Enroll a voice', expanded=st.session_state.enrollment is None):
    st.write('Record about 10 seconds of natural speech (8–30 seconds accepted). Enrollment is replaced when you enroll again.')
    enrollment_audio, _ = audio_input('enroll')
    if st.button('Enroll voice', disabled=not enrollment_audio):
        try:
            with st.spinner('Computing your voice embedding locally…'):
                samples, duration = decode_wav(enrollment_audio, minimum=8)
                st.session_state.enrollment = load_speaker().embed(samples)
                st.session_state.challenge = None
            st.success(f'Voice enrolled from {duration:.1f} seconds. Only its embedding is retained for verification.')
        except Exception as exc:
            st.error(f'Enrollment failed: {type(exc).__name__}: {exc}')

st.subheader('2 · Run an experiment')
selection = st.radio('Mode', ['Baseline', 'Challenge-response', 'Replay comparison (same WAV, both modes)',
                              'Spoof-protected challenge', 'Three-way comparison (same WAV)'], horizontal=True)
modes = {'Baseline': ('baseline',), 'Challenge-response': ('challenge',),
         'Replay comparison (same WAV, both modes)': ('baseline', 'challenge'),
         'Spoof-protected challenge': ('protected',),
         'Three-way comparison (same WAV)': ('baseline', 'challenge', 'protected')}[selection]
needs_challenge = any(m in ('challenge', 'protected') for m in modes)
if 'protected' in modes:
    st.info('Protected acceptance requires speaker match + correct fresh digits + AASIST spoof check. AASIST can miss synthetic voices and reject genuine voices; passing is not proof of liveness.')
label = st.selectbox('Trial label (for your results)', ['genuine', 'impostor', 'replay', 'synthetic', 'wrong_digits'], index=2 if len(modes) > 1 else 0)
if needs_challenge:
    if st.button('Generate new four-digit challenge'):
        st.session_state.challenge = Challenge.create()
    challenge = st.session_state.challenge
    if challenge:
        st.markdown('### ' + ' · '.join(challenge.digits))
        remaining = max(0, int(challenge.ttl - (time.monotonic()-challenge.issued_at)))
        st.caption('Consumed — generate another.' if challenge.used else f'Single-use · {remaining}s remaining at last refresh. Say each digit separately; say “zero”, not “oh”.')
    else:
        st.caption('Generate a challenge before recording or uploading.')
else:
    challenge = None

if len(modes) > 1:
    st.write('Upload a consented WAV. All selected modes receive the exact same bytes and speaker score. For simple replay, use a recording made before the challenge; label generated speech as synthetic. Acceptance is measured, never forced.')
    replay = st.file_uploader('Prerecorded WAV', type=['wav'], key=f'replay_{st.session_state.generation}')
    attempt_audio, source = (replay.getvalue() if replay else None), 'upload'
else:
    attempt_audio, source = audio_input('attempt', challenge.id if challenge else 'baseline')

ready = st.session_state.enrollment is not None and bool(attempt_audio)
if needs_challenge:
    ready = ready and challenge is not None and not challenge.used
if st.button('Verify / compare', disabled=not ready, type='primary'):
    # Load failures still consume the challenge; no fake fallback scores.
    try:
        speaker = load_speaker()
        digit_model = load_digits() if needs_challenge else None
        spoof_model = None
        if 'protected' in modes:
            try:
                spoof_model = load_spoof(PIPELINE_VERSION)
            except Exception as spoof_exc:
                # Preserve the other comparison results while failing protected mode closed.
                class UnavailableSpoof:
                    def __init__(self, message):
                        self.message = message
                    def analyze(self, samples):
                        raise RuntimeError(self.message)
                spoof_model = UnavailableSpoof(str(spoof_exc))
        with st.spinner('Processing locally…'):
            rows = run_attempt(attempt_audio, st.session_state.enrollment, speaker,
                               digit_model, challenge, modes, tuned, label, source,
                               spoof_model, spoof_threshold)
        st.session_state.rows.extend(rows)
    except Exception as exc:
        message = f'Model loading failed: {type(exc).__name__}: {exc}'
        class UnavailableSpeaker:
            def score(self, enrollment, samples):
                raise RuntimeError(message)
        failed_rows = run_attempt(attempt_audio, st.session_state.enrollment, UnavailableSpeaker(),
                                  None, challenge, modes, tuned, label, source, spoof_threshold=spoof_threshold)
        st.session_state.rows.extend(failed_rows)
        st.error(f'Model loading failed: {type(exc).__name__}: {exc}. Run python setup_models.py; then generate a fresh challenge.')

st.subheader('3 · Results')
st.caption('Latency is server processing time after submission; it excludes recording, upload, model loading and browser rendering. Paired modes share decoding and speaker inference. Errors are counted separately from valid accept/reject trials.')
if st.session_state.rows:
    st.markdown('#### Why was this sample accepted or rejected?')
    # Read the saved attempt, not the currently selected threshold or new challenge.
    pair_ids = list(dict.fromkeys(r.get('pair_id', '') for r in st.session_state.rows))
    selected_pair = st.selectbox('Explain an experiment', list(reversed(pair_ids)),
                                 format_func=lambda p: f"Experiment {pair_ids.index(p) + 1}" + (' (latest)' if p == pair_ids[-1] else ''))
    explained_rows = [r for r in st.session_state.rows if r.get('pair_id', '') == selected_pair]
    if len(explained_rows) > 1:
        st.info('Paired comparison: all modes received the same WAV and speaker score at the same primary threshold. Challenge-response adds digit and freshness checks. Protected mode additionally requires the AASIST spoof check to pass.')
    for row in explained_rows:
        with st.container(border=True):
            name = {'baseline': 'Baseline', 'challenge': 'Challenge-response', 'protected': 'Spoof-protected challenge'}[row['mode']]
            outcome = 'ERROR / NOT ACCEPTED' if row['error'] else ('ACCEPT' if row['primary_accepted'] else 'REJECT')
            st.markdown(f'**{name}: {outcome}**')
            summary, details = explain_result(row)
            if row['error']:
                st.error(summary)
            elif row['primary_accepted']:
                st.success(summary)
            else:
                st.warning(summary)
            for detail in details:
                st.write(detail)
            st.caption(f"Processing time: {row['total_ms']:.0f} ms. Explanation uses the settings saved with this attempt.")
    st.dataframe(summarize(st.session_state.rows), use_container_width=True)
    if any(r['tuned_threshold'] is not None for r in st.session_state.rows):
        st.write('Secondary analysis — tuned threshold')
        st.dataframe(summarize(st.session_state.rows, tuned=True), use_container_width=True)
    st.caption('Wilson 95% intervals are descriptive; repeated trials from the same speakers are not independent. Synthetic speech with few samples should be reported as a case study.')
    with st.expander('Full attempt log'):
        st.dataframe(st.session_state.rows, use_container_width=True)
    st.download_button('Export measurements CSV', csv_bytes(st.session_state.rows), 'voiceguard_results.csv', 'text/csv')
    if st.button('Clear measurements'):
        st.session_state.rows = []
        st.rerun()
else:
    st.write('No attempts yet. Enroll a voice, then run an experiment.')
