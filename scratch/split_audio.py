import re
import os

with open("audio.py", "r") as f:
    audio_content = f.read()

# Imports for audio files
base_imports = """import sounddevice as sd
import soundfile as sf
import numpy as np

import config
from utils import logger
"""

vad_imports = base_imports + """
# ── Silero model singleton ──────────────────────────────────────────────────
"""

# Extract record()
record_match = re.search(r"# ── Fixed-length recording.*?return output_path\n", audio_content, re.DOTALL)
record_code = base_imports + "\n" + record_match.group(0)
with open("audio/record.py", "w") as f: f.write(record_code)

# Extract play()
play_match = re.search(r"# ── Playback.*?stream\.write\(chunk\)\n", audio_content, re.DOTALL)
play_code = base_imports + "\n" + play_match.group(0)
with open("audio/playback.py", "w") as f: f.write(play_code)

# Extract VAD
vad_code = vad_imports + \
    re.search(r"_silero_model = None.*?return floor\n", audio_content, re.DOTALL).group(0) + "\n\n" + \
    re.search(r"# ── VAD recording.*?return output_path\n", audio_content, re.DOTALL).group(0)
with open("audio/vad.py", "w") as f: f.write(vad_code)

os.remove("audio.py")
print("audio.py split successfully")

