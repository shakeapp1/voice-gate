// vgmic - microphone capture for voice-gate with macOS's built-in echo cancellation.
// Writes mono float32 PCM to stdout (16 kHz with voice processing; the device's own rate with --no-vp).
// Usage: vgmic --device-id N [--no-vp]
// With voice processing on, the system removes from the microphone signal what this Mac is playing
// through its speakers (for example the assistant's own voice), the way call apps do.
import AudioToolbox
import CoreAudio
import Foundation

func log(_ s: String) { FileHandle.standardError.write((s + "\n").data(using: .utf8)!) }
func check(_ st: OSStatus, _ what: String) { if st != noErr { log("vgmic: \(what) failed (\(st))"); exit(2) } }

var mic: AudioDeviceID = 0
var vp = true
var args = Array(CommandLine.arguments.dropFirst())
while !args.isEmpty {
    let a = args.removeFirst()
    if a == "--no-vp" { vp = false }
    else if a == "--device-id", let v = args.first, let n = UInt32(v) { mic = n; args.removeFirst() }
}
if mic == 0 { log("vgmic: --device-id is required"); exit(2) }

func hwGet<T>(_ obj: AudioObjectID, _ sel: AudioObjectPropertySelector, _ value: inout T) {
    var addr = AudioObjectPropertyAddress(mSelector: sel, mScope: kAudioObjectPropertyScopeGlobal,
                                          mElement: kAudioObjectPropertyElementMain)
    var size = UInt32(MemoryLayout<T>.size)
    AudioObjectGetPropertyData(obj, &addr, 0, nil, &size, &value)
}

var desc = AudioComponentDescription(componentType: kAudioUnitType_Output,
    componentSubType: vp ? kAudioUnitSubType_VoiceProcessingIO : kAudioUnitSubType_HALOutput,
    componentManufacturer: kAudioUnitManufacturer_Apple, componentFlags: 0, componentFlagsMask: 0)
guard let comp = AudioComponentFindNext(nil, &desc) else { log("vgmic: no audio unit"); exit(2) }
var unitOpt: AudioUnit?
check(AudioComponentInstanceNew(comp, &unitOpt), "create unit")
let unit = unitOpt!
let u32 = UInt32(MemoryLayout<UInt32>.size)
var one: UInt32 = 1, zero: UInt32 = 0
var rate: Double = 16000

if vp {
    var out: AudioDeviceID = 0
    hwGet(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultOutputDevice, &out)
    // element 1 = the microphone side, element 0 = the speaker side (its signal is the echo reference)
    check(AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 1, &mic, u32), "set input device")
    check(AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &out, u32), "set output device")
    if #available(macOS 14.0, *) {   // do not turn down what the Mac is playing while we listen
        var duck = AUVoiceIOOtherAudioDuckingConfiguration(mEnableAdvancedDucking: false, mDuckingLevel: .min)
        AudioUnitSetProperty(unit, kAUVoiceIOProperty_OtherAudioDuckingConfiguration, kAudioUnitScope_Global, 0,
                             &duck, UInt32(MemoryLayout<AUVoiceIOOtherAudioDuckingConfiguration>.size))
    }
} else {
    check(AudioUnitSetProperty(unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &one, u32), "enable input")
    check(AudioUnitSetProperty(unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &zero, u32), "disable output")
    check(AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &mic, u32), "set device")
    hwGet(mic, kAudioDevicePropertyNominalSampleRate, &rate)
}

var fmt = AudioStreamBasicDescription(mSampleRate: rate, mFormatID: kAudioFormatLinearPCM,
    mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved,
    mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4, mChannelsPerFrame: 1, mBitsPerChannel: 32, mReserved: 0)
let fsz = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
check(AudioUnitSetProperty(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &fmt, fsz), "set capture format")
if vp { check(AudioUnitSetProperty(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &fmt, fsz), "set render format") }

var blocks = 0
let onInput: AURenderCallback = { (_, flags, ts, _, frames, _) -> OSStatus in
    var abl = AudioBufferList(mNumberBuffers: 1,
        mBuffers: AudioBuffer(mNumberChannels: 1, mDataByteSize: frames * 4, mData: nil))
    let st = AudioUnitRender(unit, flags, ts, 1, frames, &abl)
    if st == noErr, let p = abl.mBuffers.mData {
        if write(1, p, Int(frames) * 4) < 0 { exit(0) }     // the reader went away
        blocks += 1
        if blocks == 1 { log("vgmic: audio is flowing") }
    }
    return st
}
let onRender: AURenderCallback = { (_, _, _, _, frames, data) -> OSStatus in   // we play nothing ourselves
    if let data = data {
        for b in UnsafeMutableAudioBufferListPointer(data) { if let p = b.mData { memset(p, 0, Int(b.mDataByteSize)) } }
    }
    return noErr
}
var inCb = AURenderCallbackStruct(inputProc: onInput, inputProcRefCon: nil)
check(AudioUnitSetProperty(unit, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0, &inCb,
                           UInt32(MemoryLayout<AURenderCallbackStruct>.size)), "set input callback")
if vp {
    var outCb = AURenderCallbackStruct(inputProc: onRender, inputProcRefCon: nil)
    check(AudioUnitSetProperty(unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &outCb,
                               UInt32(MemoryLayout<AURenderCallbackStruct>.size)), "set render callback")
}
check(AudioUnitInitialize(unit), "initialize")
check(AudioOutputUnitStart(unit), "start")
log("vgmic: voice processing \(vp ? "on" : "off"), rate \(Int(rate))")
signal(SIGPIPE, SIG_IGN)
RunLoop.main.run()
