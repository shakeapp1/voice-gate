"""Target speaker extraction: from a mixture of voices, keep the one enrolled voice.

Runs the VoxLock ONNX models (github.com/arbazsiddiqui/voxlock, Apache-2.0) on onnxruntime. The framing,
padding and overlap-add below follow that project's voxlock/core.py; only the model files are theirs.
A 3 s sample of the target voice goes in once; then audio is pushed in pieces of any size and the
extracted voice comes out 24 ms behind. The extractor is not a gate: it may output sound when the
target is silent, so the identity gate still has to judge what comes out.
"""
import numpy as np

SR, HOP, NFFT, PAD = 16000, 128, 512, 256
WIN2 = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float32) ** 2
GAIN = -0.5          # the network returns the target at about -2x
SAMPLE = 3 * SR


def loudest(wave, n=SAMPLE):
    """The loudest n samples of a recording - the voice sample."""
    w = np.asarray(wave, np.float32)
    if len(w) <= n:
        return np.pad(w, (0, n - len(w)))
    e = np.convolve(w ** 2, np.ones(1600, np.float32), "same")[::160]
    c = np.cumsum(np.concatenate([[0], e]))
    k = n // 160
    st = int((c[k:] - c[:-k]).argmax()) * 160
    return w[st: st + n]


class Extractor:
    def __init__(self, enroll_file, chunk_file, sample, threads=2):
        import onnxruntime as ort   # only the optional extractor needs it (voicegate setup --extract)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.chunk = ort.InferenceSession(str(chunk_file), so, providers=["CPUExecutionProvider"])
        enroll = ort.InferenceSession(str(enroll_file), so, providers=["CPUExecutionProvider"])
        self.voice = dict(zip(("enroll_n", "k", "v"), enroll.run(None, {"enroll": loudest(sample)[None]})))
        shape = tuple(next(i.shape for i in self.chunk.get_inputs() if i.name == "h"))
        self.h, self.c = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        self.head, self.buf = np.zeros(0, np.float32), None
        self.ola, self.env = np.zeros(NFFT, np.float32), np.zeros(NFFT, np.float32)
        self.dropped = 0

    def push(self, x, frames_per_run=100):
        x = np.asarray(x, np.float32)
        if self.buf is None:
            self.head = np.concatenate([self.head, x])
            if len(self.head) <= PAD:
                return np.zeros(0, np.float32)
            self.buf = np.concatenate([self.head[1: PAD + 1][::-1], self.head])   # reflect padding at the start
            self.dropped = PAD
        else:
            self.buf = np.concatenate([self.buf, x])
        out = []
        while len(self.buf) >= NFFT:
            k = min(frames_per_run, 1 + (len(self.buf) - NFFT) // HOP)
            seg = self.buf[: (k - 1) * HOP + NFFT]
            fr, self.h, self.c = self.chunk.run(None, {"wav": seg[None], **self.voice, "h": self.h, "c": self.c})
            ola = np.concatenate([self.ola, np.zeros(k * HOP, np.float32)])
            env = np.concatenate([self.env, np.zeros(k * HOP, np.float32)])
            for j in range(k):
                ola[j * HOP: j * HOP + NFFT] += fr[0, j]
                env[j * HOP: j * HOP + NFFT] += WIN2
            done = k * HOP
            y = ola[:done] / np.where(env[:done] > 1e-11, env[:done], 1.0)
            self.ola, self.env, self.buf = ola[done:], env[done:], self.buf[done:]
            cut = min(self.dropped, len(y))
            self.dropped -= cut
            out.append(y[cut:] * GAIN)
        return np.concatenate(out) if out else np.zeros(0, np.float32)


class Front:
    """Puts an Extractor in front of the gate: microphone frames in, extracted frames of the same size out
    (none for the very first frame, while the extractor fills its look-ahead).

    What the extractor removed is itself evidence: over the last `span` frames, if the microphone carried sound
    and the extractor kept less than `keep_db` of it, the sound was somebody else, and the quiet remainder is
    silenced instead of being passed on. Measured 2026-12: the owner alone keeps about 0 dB, another voice alone
    about -20 dB, both at equal loudness about -3 dB.
    """

    def __init__(self, extractor, frame=512, keep_db=-10.0, span=8, floor=0.002):
        self.ex, self.frame = extractor, frame
        self.keep, self.span, self.floor2 = 10 ** (keep_db / 10), span, floor ** 2
        self._rest = np.zeros(0, np.float32)
        self._raw, self._ext = [], []
        self.removed = False          # the last frame was silenced by the rule above

    def feed(self, x):
        self._raw = (self._raw + [float((x ** 2).mean())])[-self.span:]
        self._rest = np.concatenate([self._rest, self.ex.push(x, frames_per_run=4)])
        out = []
        while len(self._rest) >= self.frame:
            y, self._rest = self._rest[: self.frame], self._rest[self.frame:]
            self._ext = (self._ext + [float((y ** 2).mean())])[-self.span:]
            raw, ext = sum(self._raw), sum(self._ext)
            self.removed = raw > self.floor2 * len(self._raw) and ext < self.keep * raw
            out.append(np.zeros_like(y) if self.removed else y)
        return out
