import sounddevice as sd
import soundfile as sf
import numpy as np

import config
from utils import logger

# ── Fixed-length recording (legacy) ────────────────────────────────────────

def record(output_path: str = config.RECORDED_WAV) -> str:
    """
    Record RECORD_SECONDS of audio from the default microphone.
    Saves as a 16kHz mono WAV file. Returns the output path.
    """
    logger.debug(f"  🎙  Listening for {config.RECORD_SECONDS} seconds...")

    frames = sd.rec(
        frames=int(config.RECORD_SECONDS * config.SAMPLE_RATE),
        samplerate=config.SAMPLE_RATE,
        channels=config.CHANNELS,
        dtype="int16",
    )
    sd.wait()

    sf.write(output_path, frames, config.SAMPLE_RATE)
    return output_path
