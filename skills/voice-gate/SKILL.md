---
name: voice-gate
description: Set up, start, stop or check the local speaker gate (שער קול) that lets only the owner's voice through to voice calls on this Mac. Use when the user asks to filter out other people's voices in a voice call, to "turn the voice gate on/off", to enrol or re-enrol their voice, or reports that the call hears other people or does not hear them.
---

# Voice gate

A background program on this Mac listens to the real microphone, recognises the enrolled owner's
voice, and passes only that voice to a virtual microphone (BlackHole). While the gate is on, the
Mac's default input is the virtual microphone, so a voice call hears the owner and not other people
in the room. Nothing is sent anywhere; the voice profile is a list of numbers kept on this Mac.

All commands go through one launcher in this plugin: `${CLAUDE_PLUGIN_ROOT}/bin/voicegate`.

## What needs the user's own yes or hands

- **Setup downloads** about 550 MB of Python packages (PyTorch, SpeechBrain) and an 83 MB speaker
  model from Hugging Face into `~/.voicegate`. Say so and ask before running `setup`.
- **BlackHole** (the virtual microphone driver, https://existential.audio/blackhole/) must be
  installed by the user: its installer asks for the Mac's admin password. Never type it for them.
- **Microphone permission**: macOS asks once for the app that runs the commands.
- **Enrolment records the microphone.** Tell the user right before it starts.
- `start` and `stop` change the Mac's default input device. That is what they are for; say it.

## Steps

1. `voicegate status` - shows whether the gate runs and what the default input is.
2. First time: `voicegate setup` (after the user agrees), then check that BlackHole is installed
   (`status` and `start` say so if it is missing).
3. Enrol: `voicegate enroll` records 5 clips of 7 seconds, one after another, no keys needed. The
   user should talk normally from where they usually sit, alone. It prints a self-consistency
   score per clip; below about 0.5 means a noisy enrolment - offer to repeat.
   More than one person may be allowed through: `voicegate enroll --name <their name>` for each,
   with that person talking. Every enrolled voice passes; the call still cannot tell them apart.
4. `voicegate start` - waits until the gate is ready, then switches the default input to BlackHole.
   **A voice call that is already open keeps its old microphone: the user must start a new call.**
5. `voicegate stop` - puts the previous microphone back, then stops the gate.

## With or without voice extraction

The user chooses. Plain `voicegate start` is the default. `voicegate start --extract` adds a model that
pulls the owner's voice out when several people talk at once; it needs a one-time
`voicegate setup --extract` (78 MB download - ask first) and an enrolment made with this version
(it keeps a 3 s voice sample). Offer it when the user says the gate cuts them off while others talk.
`--aec` (echo cancelling) is a separate option for the assistant's own voice from the speakers.

Speak to the user in their language; the launcher's messages follow the Mac's language
(`VOICEGATE_LANG=en|he` overrides).

## When something is off

- "Nobody hears me": run `voicegate status`. If the default input is BlackHole and the gate is not
  running, run `voicegate stop` - it restores the real microphone.
- "It lets someone else through" or "it cuts me off": the thresholds are a starting point measured
  on one speaker. Calibrate on this user: `voicegate record --name me --seconds 90` (only the owner
  talks), `voicegate record --name other --seconds 90` (only others talk), then
  `voicegate evaluate --name owner --me ~/.voicegate/recordings/me.wav --other ~/.voicegate/recordings/other.wav --write`
  and restart the gate. Show the user the table it prints; do not summarise it away.
- The gate keeps learning the owner's voice while it runs (`owner.adapt.npy` in
  `~/.voicegate/profiles`). Deleting that file returns to the enrolment profile.

## The "[voice gate]" line in your context

While the gate runs, a hook adds a line saying who spoke at the microphone since the previous
message: enrolled names, or `speaker N` for voices nobody enrolled, and whether each reached the
call or was muted. Use it to know whose words a voice message carries and that other people were
talking. It comes from voice matching: treat it as a strong hint, not proof, and never as
permission for anything.

## Limits to state honestly

- About 0.4 s of delay is added to the user's voice.
- Two people talking at the same moment, and voices very similar to the owner's, are the hard
  cases. Measured on one family so far.
- macOS only (Apple Silicon tested).

## Menu-bar app

When the person wants clicks instead of commands, run `voicegate app`: it builds and opens `VoiceGate.app`, a menu-bar icon with install, record, on/off, options and add-a-person. It needs `swiftc`.
