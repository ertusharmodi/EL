import sounddevice as sd
import soundfile as sf
import numpy as np

import config
from utils import logger

# ── Playback ────────────────────────────────────────────────────────────────

def play(wav_path: str) -> None:
    """
    Play a WAV file through the default speaker.
    Blocks until playback is complete.
    """
    data, samplerate = sf.read(wav_path, dtype="float32")
    chunk_size = 1024
    channels = data.shape[1] if data.ndim > 1 else 1
    
    with sd.OutputStream(samplerate=samplerate, channels=channels) as stream:
        for i in range(0, len(data), chunk_size):
            chunk = data[i:i + chunk_size]
            if len(chunk) > 0:
                stream.write(chunk)
