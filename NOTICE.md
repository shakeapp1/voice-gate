# Third-party components

voice-gate downloads these onto the user's machine at setup; none of them is included in this repository.

| Component | Used for | Licence | Source |
|---|---|---|---|
| SpeechBrain, model `speechbrain/spkrec-ecapa-voxceleb` | speaker embeddings | Apache-2.0 | https://github.com/speechbrain/speechbrain |
| silero-vad | speech detection | MIT | https://github.com/snakers4/silero-vad |
| PyTorch, torchaudio | running the models | BSD-3-Clause | https://pytorch.org |
| sounddevice / PortAudio | audio input and output | MIT | https://python-sounddevice.readthedocs.io |
| VoxLock model files (optional, `setup --extract`) | pulling one voice out of several | Apache-2.0 | https://github.com/arbazsiddiqui/voxlock |
| ONNX Runtime (optional, `setup --extract`) | running VoxLock | MIT | https://onnxruntime.ai |
| BlackHole (installed by the user) | virtual microphone | GPL-3.0 | https://existential.audio/blackhole/ |

`voicegate/extract.py` follows the framing and overlap-add of VoxLock's `voxlock/core.py` (Apache-2.0, © its authors).
