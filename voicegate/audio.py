"""Audio sources: the microphone, or a file played through the same frame interface."""
import queue

import numpy as np

from .core import FRAME
from .embed import SR


def load_wav(path) -> np.ndarray:
    import soundfile as sf

    wave, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio

        wave = torchaudio.functional.resample(torch.from_numpy(wave), sr, SR).numpy()
    return wave


def file_frames(path):
    wave = load_wav(path)
    for i in range(0, len(wave) - FRAME + 1, FRAME):
        yield wave[i:i + FRAME], (i + FRAME) / SR


def mic_frames(device=None):
    """Yield (frame, t) from the microphone until interrupted."""
    import sounddevice as sd

    q = queue.Queue()

    def cb(indata, frames, time_info, status):
        q.put(indata[:, 0].copy())

    n = 0
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=FRAME,
                        device=device, callback=cb):
        while True:
            frame = q.get()
            n += len(frame)
            yield frame, n / SR


def record(seconds: float, device=None) -> np.ndarray:
    import sounddevice as sd

    wave = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32", device=device)
    sd.wait()
    return wave[:, 0]
