"""Speaker embeddings (ECAPA-TDNN, 192 dims) - loaded once, runs fully offline after the first download."""
import os
from pathlib import Path

import numpy as np

SR = 16000
from .paths import DATA

MODEL_DIR = DATA / "models" / "ecapa"
HF_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"


class Embedder:
    def __init__(self):
        cached = (MODEL_DIR / "hyperparams.yaml").exists()
        if cached:
            # a cached model must never touch the network (slow lines stall the load)
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        torch.set_num_threads(2)
        self._torch = torch
        self._clf = EncoderClassifier.from_hparams(
            source=str(MODEL_DIR) if cached else HF_SOURCE,
            savedir=str(MODEL_DIR),
            run_opts={"device": "cpu"},
        )

    def embed(self, wave: np.ndarray) -> np.ndarray:
        """wave: mono float32 at 16 kHz. Returns an L2-normalised vector."""
        t = self._torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32))[None]
        with self._torch.no_grad():
            e = self._clf.encode_batch(t).squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))
