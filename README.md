# voice-gate

[עברית](README.he.md)

A local speaker gate for voice calls with an AI assistant on macOS. It learns the owner's voice
and lets only that voice through to the microphone the call hears, so words said by other people
in the room stop reaching the assistant.

Everything runs on your own Mac. No audio and no voice data are sent anywhere.

## Install as a Claude plugin

```
/plugin install voice-gate --marketplace shakeapp1/voice-gate
```

Then ask Claude: "set up the voice gate". The plugin's skill walks through the steps below.

## With clicks: the menu-bar app

```
voicegate app
```

builds `VoiceGate.app` (needs Apple's compiler, `xcode-select --install`) and opens it. A microphone icon
appears in the menu bar. From its menu: install, record your voice, turn the gate on and off, choose echo
removal and voice extraction, add another person, and see what the gate did. It runs the same commands as
the terminal, in English or Hebrew by the Mac's language.

## What it does on your machine

- **Downloads (once, on `voicegate setup`)**: about 550 MB of Python packages from PyPI (PyTorch,
  torchaudio, SpeechBrain, silero-vad, sounddevice) and the speaker model
  `speechbrain/spkrec-ecapa-voxceleb` (83 MB) from Hugging Face, into `~/.voicegate`.
- **Runs**: one background Python process while the gate is on. It reads the real microphone and
  writes the gated audio to the virtual microphone.
- **Changes**: while the gate is on, the Mac's default input device is the virtual microphone;
  `voicegate stop` (and any exit of the gate) puts the previous one back.
- **Stores** in `~/.voicegate`: your voice profile (192 numbers, not audio), settings, logs of
  scores. Raw audio is kept only when you run `record` or `run_gate.py --record` yourself.
- **Needs from you**: [BlackHole 2ch](https://existential.audio/blackhole/) (a free virtual audio
  driver; its installer asks for your admin password), [uv](https://docs.astral.sh/uv/), and the
  macOS microphone permission.

## Use without Claude

```bash
bin/voicegate setup      # environment and models
bin/voicegate enroll     # 5 clips of 7 s of your normal speech
bin/voicegate start      # gate on; default input becomes BlackHole
bin/voicegate status
bin/voicegate stop       # previous microphone back, gate off
```

A voice call that is already open keeps its old microphone: start a new call after `start`.

More than one allowed voice: `bin/voicegate enroll --name dana` for each extra person. Every enrolled
voice passes. The call receives only audio, so the assistant hears them all but is not told who spoke.

## Who spoke (side channel)

The audio that reaches a call carries no labels. So the gate also writes one line per turn of speech
to `~/.voicegate/state/turns.jsonl` (time, length, who, passed or muted - no audio, no words), and
the plugin's `UserPromptSubmit` hook gives the assistant's session a one-line summary of who spoke
since the previous message. Enrolled voices appear by name; other voices are grouped as
`speaker 1`, `speaker 2`... for the length of one run. The hook prints nothing when the gate is off.

## How it works

Speech is cut into 32 ms frames. A voice-activity detector finds speech; the last 0.8 s of speech
is turned into a speaker embedding (ECAPA-TDNN) and compared with your profile. The audio itself
is delayed by about 0.4 s, so the decision "this is not the owner" can still mute the beginning
of what was said. While it runs, the gate adds stretches it is sure about to your profile; a
stretch is accepted only if it matches the original enrolment, so the profile cannot drift to
another voice.

## Measured so far

One household, one room, one Mac (December 2026) - a starting point, not a benchmark:

- Recordings of the owner and of others, spliced into alternating turns of 1-6 s, settings chosen
  on one half and measured on the other: depending on the thresholds, 3-6% of other people's speech passed
  and 2-5% of the owner's speech was muted.
- Live voice call: the assistant heard the owner and not a family member, including when both
  spoke at once (one short session).
- After learning from 13 stretches, the owner's median score rose from 0.45 to 0.56 while other
  voices stayed where they were (same recording session, so optimistic).

Not measured: other households, other microphones, similar voices such as siblings, long sessions.

## Calibrating to your voice

The built-in thresholds come from the measurements above. To tune them to you:

```bash
bin/voicegate record --name me --seconds 90      # only you talk
bin/voicegate record --name other --seconds 90   # only others talk
bin/voicegate evaluate --name owner --me ~/.voicegate/recordings/me.wav --other ~/.voicegate/recordings/other.wav --write
```

## Optional: echo cancelling, voice extraction, threshold tuning

All three are off unless you ask for them.

- `voicegate start --extract` - **people talking at the same time.** A second model (VoxLock) first pulls
  the owner's voice out of the mix, then the gate judges what came out. Install it once with
  `voicegate setup --extract` (78 MB from Hugging Face plus ONNX Runtime). Works for one enrolled voice.
  It uses a 3 s sample of the owner's voice that `enroll` keeps in `profiles/<name>.sample.wav`.
- `voicegate start --aec` - capture the microphone through macOS's own echo cancelling, so the assistant's
  voice from the Mac's speakers is removed before the gate listens. Needs the helper `helper/vgmic`,
  which `setup` builds when Apple's command line tools are installed. In one live test it removed the
  assistant's voice but the owner was still cut when talking over it; headphones remain the sure way.
- `voicegate start --tune` - start from thresholds computed from what earlier runs measured.
  `voicegate status` shows the evidence and the suggested pair.

Measured with `--extract` (one household, 45 s per voice, Hebrew, December 2026):

| | plain gate | with extraction |
|---|---|---|
| owner and another person at once, equal loudness: owner's speech kept | 23% | 88% |
| taking turns: owner's speech kept | 95% | 95% |
| taking turns: other people's speech kept | 4% | 4% |
| processing a 40 ms piece (Apple M5 Pro, 2 threads) | - | 12 ms |

Not measured: three people at once, the assistant's own voice as the interfering one, a real room
with two people talking together (the test mixed two separate recordings).

## Language

Messages of `start`, `stop` and `status` are in English or Hebrew, following the Mac's preferred language;
`VOICEGATE_LANG=en` or `he` overrides. Hebrew documentation: [README.he.md](README.he.md).

## Limits

- Adds about 0.4 s of delay to your voice (about 0.06 s more with extraction).
- Voices very close to yours are the hard case; people talking at once need `--extract`.
- macOS only; tested on Apple Silicon.
- With extraction on, the gate does not learn the voice further and the "who spoke" record lists fewer other speakers.

## Licence

MIT - see [LICENSE](LICENSE). Third-party components: [NOTICE.md](NOTICE.md).
