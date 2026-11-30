"""Streamlit Community Cloud entry point; local deployments should use app.py."""
import os
from pathlib import Path
import runpy

os.environ['VOICEGUARD_CLOUD'] = '1'
runpy.run_path(str(Path(__file__).with_name('app.py')), run_name='__main__')
