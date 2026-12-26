// Voice Gate in the menu bar: turn the gate on and off, pick its options and enrol a voice with clicks.
// It only runs bin/voicegate, the same commands the terminal uses. Built into VoiceGate.app by `voicegate app`.
import Cocoa
import AVFoundation

let he: Bool = {
    if let l = ProcessInfo.processInfo.environment["VOICEGATE_LANG"] { return l.hasPrefix("he") }
    return (Locale.preferredLanguages.first ?? "en").hasPrefix("he")
}()
func t(_ en: String, _ heb: String) -> String { he ? heb : en }

let code: String = {
    if let p = Bundle.main.path(forResource: "code-path", ofType: nil),
       let s = try? String(contentsOfFile: p, encoding: .utf8) { return s.trimmingCharacters(in: .whitespacesAndNewlines) }
    return URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().deletingLastPathComponent().path
}()
let home: String = {
    if let h = ProcessInfo.processInfo.environment["VOICEGATE_HOME"] { return h }
    if FileManager.default.isExecutableFile(atPath: code + "/.venv/bin/python") { return code }
    return NSHomeDirectory() + "/.voicegate"
}()

func gatePid() -> Int32? {
    guard let s = try? String(contentsOfFile: home + "/state/gate.pid", encoding: .utf8),
          let pid = Int32(s.trimmingCharacters(in: .whitespacesAndNewlines)), kill(pid, 0) == 0 else { return nil }
    return pid
}
func exists(_ rel: String) -> Bool { FileManager.default.fileExists(atPath: home + "/" + rel) }
func enrolled() -> [String] {
    let files = (try? FileManager.default.contentsOfDirectory(atPath: home + "/profiles")) ?? []
    return files.filter { $0.hasSuffix(".npy") && $0.split(separator: ".").count == 2 && $0 != "synth.npy" }
        .map { String($0.dropLast(4)) }.sorted()
}

/// Runs `voicegate <args>`; each output line goes to `line`, the exit code to `done` (both on the main thread).
@discardableResult
func voicegate(_ args: [String], line: @escaping (String) -> Void, done: @escaping (Int32) -> Void) -> Process {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: code + "/bin/voicegate")
    p.arguments = args
    var env = ProcessInfo.processInfo.environment
    env["VOICEGATE_LANG"] = he ? "he" : "en"
    env["PATH"] = (env["PATH"] ?? "/usr/bin:/bin") + ":" + NSHomeDirectory() + "/.local/bin:" + NSHomeDirectory() + "/.cargo/bin"
    p.environment = env
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = pipe
    var rest = ""
    pipe.fileHandleForReading.readabilityHandler = { h in
        guard let s = String(data: h.availableData, encoding: .utf8), !s.isEmpty else { return }
        DispatchQueue.main.async {
            rest += s
            while let r = rest.range(of: "\n") {
                let l = String(rest[..<r.lowerBound]).trimmingCharacters(in: .whitespaces)
                rest = String(rest[r.upperBound...])
                if !l.isEmpty { line(l) }
            }
        }
    }
    p.terminationHandler = { p in
        DispatchQueue.main.async {
            pipe.fileHandleForReading.readabilityHandler = nil
            done(p.terminationStatus)
        }
    }
    do { try p.run() } catch { line("\(error.localizedDescription)"); done(127) }
    return p
}

final class App: NSObject, NSApplicationDelegate, NSMenuDelegate {
    let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    let menu = NSMenu()
    let defaults = UserDefaults.standard
    var busy: String?          // what is running now, shown as the first line of the menu
    var last = ""              // the last thing the gate said
    var window: NSWindow?
    var big = NSTextField(labelWithString: "")
    var small = NSTextField(wrappingLabelWithString: "")

    func applicationDidFinishLaunching(_ n: Notification) {
        menu.delegate = self
        menu.autoenablesItems = false
        item.menu = menu
        Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { _ in self.icon() }
        icon()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { self.popUp() }
    }

    // Opening the app again shows the menu at the pointer: for a Mac whose menu bar hides the icon.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        popUp()
        return false
    }
    func popUp() { showMain() }

    // The main window: the same actions as the menu, as buttons. Opening the app shows it.
    var main: NSWindow?
    let mState = NSTextField(labelWithString: ""), mNote = NSTextField(wrappingLabelWithString: "")
    lazy var mPrimary = NSButton(title: "", target: self, action: #selector(primary))
    lazy var mAec = NSButton(checkboxWithTitle: t("Remove the Mac's own sound (echo)", "להסיר את הקול שהמק משמיע (הד)"), target: self, action: #selector(toggleAec))
    lazy var mExtract = NSButton(checkboxWithTitle: t("Pull my voice out when people talk at once", "לחלץ את הקול שלי כשמדברים יחד"), target: self, action: #selector(toggleExtract))
    lazy var mAddExtract = NSButton(title: t("Add voice extraction (downloads 78 MB)…", "להוסיף חילוץ קול (מוריד 78 מ\"ב)…"), target: self, action: #selector(setupExtract))
    lazy var mEnrol = NSButton(title: t("Record my voice again…", "להקליט את הקול שלי מחדש…"), target: self, action: #selector(enrol))
    lazy var mOther = NSButton(title: t("Add another person…", "להוסיף אדם נוסף…"), target: self, action: #selector(enrolOther))
    lazy var mLog = NSButton(title: t("Show what the gate did", "להראות מה השער עשה"), target: self, action: #selector(showLog))

    func showMain() {
        if main == nil {
            let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 380, height: 380),
                             styleMask: [.titled, .closable], backing: .buffered, defer: false)
            w.isReleasedWhenClosed = false
            w.title = t("Voice Gate", "שער קול")
            mState.font = .systemFont(ofSize: 22, weight: .semibold)
            mNote.textColor = .secondaryLabelColor
            mNote.alignment = .center
            mPrimary.controlSize = .large
            mPrimary.keyEquivalent = "\r"
            let line = NSBox(); line.boxType = .separator
            let stack = NSStackView(views: [mState, mNote, mPrimary, line, mAec, mExtract, mAddExtract, mEnrol, mOther, mLog])
            stack.orientation = .vertical
            stack.spacing = 12
            stack.edgeInsets = NSEdgeInsets(top: 22, left: 26, bottom: 22, right: 26)
            w.contentView = stack
            line.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -52).isActive = true
            mNote.widthAnchor.constraint(equalToConstant: 320).isActive = true
            w.center()
            main = w
        }
        refreshMain()
        NSApp.activate(ignoringOtherApps: true)
        main?.makeKeyAndOrderFront(nil)
    }

    func refreshMain() {
        guard main != nil else { return }
        let on = gatePid() != nil, names = enrolled(), ready = exists(".venv/bin/python"), free = busy == nil
        let hasModel = exists("models/voxlock/chunk_int8.onnx")
        mState.stringValue = busy ?? (on ? t("The gate is on", "השער פועל") : t("The gate is off", "השער כבוי"))
        mNote.stringValue = !ready ? t("Not installed yet.", "עוד לא הותקן.")
            : names.isEmpty ? t("No voice is recorded yet.", "עוד לא הוקלט קול.")
            : t("Voices allowed through: ", "קולות שעוברים: ") + names.joined(separator: ", ")
              + (on ? t("\nA change restarts the gate (about a minute).", "\nשינוי מפעיל את השער מחדש (כדקה).") : "")
        mPrimary.title = !ready ? t("Install (downloads about 550 MB)", "התקנה (מורידה כ-550 מ\"ב)")
            : names.isEmpty ? t("Record my voice", "להקליט את הקול שלי") : on ? t("Turn off", "לכבות") : t("Turn on", "להפעיל")
        mPrimary.isEnabled = free
        let set = ready && !names.isEmpty
        for b in [mAec, mExtract, mAddExtract, mEnrol, mOther, mLog] { b.isHidden = !set }
        mAec.state = defaults.bool(forKey: "aec") ? .on : .off
        mAec.isEnabled = free && FileManager.default.isExecutableFile(atPath: code + "/helper/vgmic")
        mExtract.isHidden = !set || !hasModel
        mAddExtract.isHidden = !set || hasModel
        mExtract.state = defaults.bool(forKey: "extract") ? .on : .off
        mExtract.isEnabled = free && names.count == 1
        for b in [mAddExtract, mEnrol, mOther] { b.isEnabled = free }
        mLog.isEnabled = exists("state/gate.log")
    }

    @objc func primary() {
        if !exists(".venv/bin/python") { setup() }
        else if enrolled().isEmpty { enrol() }
        else if gatePid() != nil { stop() }
        else { start() }
    }

    /// Asks for the microphone before any window that needs it opens, so the system's question cannot cover it.
    func withMic(_ work: @escaping () -> Void) {
        AVCaptureDevice.requestAccess(for: .audio) { ok in
            DispatchQueue.main.async {
                if ok { work() } else {
                    self.alert(t("The microphone is not allowed", "אין הרשאה למיקרופון"),
                               t("Allow Voice Gate in System Settings > Privacy & Security > Microphone, then try again.",
                                 "צריך לאשר את Voice Gate בהגדרות המערכת > פרטיות ואבטחה > מיקרופון, ואז לנסות שוב."))
                }
            }
        }
    }

    func icon() {
        let name = busy != nil ? "hourglass" : gatePid() != nil ? "mic.fill" : "mic.slash"
        let img = NSImage(systemSymbolName: name, accessibilityDescription: "Voice Gate")
        img?.isTemplate = true
        item.button?.image = img
        refreshMain()
    }

    func add(_ title: String, _ action: Selector?, on: Bool? = nil, enabled: Bool = true) {
        let m = NSMenuItem(title: title, action: action, keyEquivalent: "")
        m.target = self
        m.isEnabled = enabled && action != nil
        if let on = on { m.state = on ? .on : .off }
        menu.addItem(m)
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        let on = gatePid() != nil, names = enrolled(), ready = exists(".venv/bin/python")
        let free = busy == nil
        add(busy ?? (on ? t("The gate is on", "השער פועל") : t("The gate is off", "השער כבוי")), nil)
        if !last.isEmpty { add(last, nil) }
        menu.addItem(.separator())
        if !ready {
            add(t("Install (downloads about 550 MB)…", "התקנה (מורידה כ-550 מ\"ב)…"), #selector(setup), enabled: free)
        } else if names.isEmpty {
            add(t("Record my voice…", "להקליט את הקול שלי…"), #selector(enrol), enabled: free)
        } else {
            add(on ? t("Turn off", "לכבות") : t("Turn on", "להפעיל"), on ? #selector(stop) : #selector(start), enabled: free)
            menu.addItem(.separator())
            add(t("Remove the Mac's own sound (echo)", "להסיר את הקול שהמק משמיע (הד)"), #selector(toggleAec),
                on: defaults.bool(forKey: "aec"), enabled: free && FileManager.default.isExecutableFile(atPath: code + "/helper/vgmic"))
            if exists("models/voxlock/chunk_int8.onnx") {
                add(t("Pull my voice out when people talk at once", "לחלץ את הקול שלי כשמדברים יחד"), #selector(toggleExtract),
                    on: defaults.bool(forKey: "extract"), enabled: free && names.count == 1)
            } else {
                add(t("Add voice extraction (downloads 78 MB)…", "להוסיף חילוץ קול (מוריד 78 מ\"ב)…"), #selector(setupExtract), enabled: free)
            }
            if on { add(t("A change restarts the gate (about a minute)", "שינוי מפעיל את השער מחדש (כדקה)"), nil) }
            menu.addItem(.separator())
            add(t("Voices allowed through: ", "קולות שעוברים: ") + names.joined(separator: ", "), nil)
            add(t("Record my voice again…", "להקליט את הקול שלי מחדש…"), #selector(enrol), enabled: free)
            add(t("Add another person…", "להוסיף אדם נוסף…"), #selector(enrolOther), enabled: free)
            add(t("Show what the gate did", "להראות מה השער עשה"), #selector(showLog), enabled: exists("state/gate.log"))
        }
        menu.addItem(.separator())
        add(t("Quit this menu (the gate keeps its state)", "לסגור את התפריט (השער נשאר כמו שהוא)"), #selector(quit))
    }

    func run(_ what: String, _ args: [String], show: Bool = false, then: (() -> Void)? = nil) {
        busy = what
        last = ""
        icon()
        if show { panel(what) }
        voicegate(args, line: { l in
            self.last = l.count > 70 ? String(l.prefix(70)) + "…" : l
            self.refreshMain()
            if show { self.progress(l) }
        }, done: { code in
            self.busy = nil
            self.icon()
            if code != 0 { self.alert(t("It did not work", "זה לא הצליח"), self.last) }
            else if show { self.big.stringValue = t("Done", "בוצע") }
            then?()
        })
    }

    @objc func start() { withMic { self.startNow() } }
    func startNow() {
        var args = ["start"]
        if defaults.bool(forKey: "aec") { args.append("--aec") }
        if defaults.bool(forKey: "extract") && enrolled().count == 1 { args.append("--extract") }
        run(t("Turning on… (up to a minute)", "מפעיל… (עד דקה)"), args) {
            if gatePid() != nil {
                self.alert(t("The gate is on", "השער פועל"),
                           t("A voice call that is already open keeps its old microphone: start a new call.",
                             "שיחת קול שכבר פתוחה נשארת על המיקרופון הקודם: צריך לפתוח שיחה חדשה."))
            }
        }
    }
    @objc func stop() { run(t("Turning off…", "מכבה…"), ["stop"]) }
    /// Does `work` with the gate off; a gate that was on is turned off first and back on afterwards.
    func gateOff(_ work: @escaping (_ after: @escaping () -> Void) -> Void) {
        guard gatePid() != nil else { return work({}) }
        run(t("Turning off…", "מכבה…"), ["stop"]) { work({ self.startNow() }) }
    }
    func toggle(_ key: String) {
        defaults.set(!defaults.bool(forKey: key), forKey: key)
        refreshMain()
        gateOff { after in after() }
    }
    @objc func toggleAec() { toggle("aec") }
    @objc func toggleExtract() { toggle("extract") }
    @objc func setup() { run(t("Installing…", "מתקין…"), ["setup"], show: true) }
    @objc func setupExtract() { run(t("Adding voice extraction…", "מוסיף חילוץ קול…"), ["setup", "--extract"], show: true) }
    @objc func enrol() { withMic { self.enrolNow() } }
    func enrolNow() {
        gateOff { after in self.run(t("Recording your voice", "מקליט את הקול שלך"), ["enroll"], show: true, then: after) }
    }
    @objc func enrolOther() {
        let a = NSAlert()
        a.messageText = t("Add another person", "להוסיף אדם נוסף")
        a.informativeText = t("A short name in English letters. That person should be the one talking now.",
                              "שם קצר באותיות אנגליות. האדם הזה הוא שצריך לדבר עכשיו.")
        let f = NSTextField(frame: NSRect(x: 0, y: 0, width: 220, height: 24))
        a.accessoryView = f
        a.addButton(withTitle: t("Record", "להקליט"))
        a.addButton(withTitle: t("Cancel", "ביטול"))
        NSApp.activate(ignoringOtherApps: true)
        guard a.runModal() == .alertFirstButtonReturn else { return }
        let name = f.stringValue.lowercased().filter { $0.isASCII && ($0.isLetter || $0.isNumber) }
        guard !name.isEmpty else { return alert(t("That name cannot be used", "אי אפשר להשתמש בשם הזה"), "") }
        withMic { self.gateOff { after in self.run(t("Recording ", "מקליט את ") + name, ["enroll", "--name", name], show: true, then: after) } }
    }
    @objc func showLog() { NSWorkspace.shared.open(URL(fileURLWithPath: home + "/state/gate.log")) }
    @objc func quit() { NSApp.terminate(nil) }

    // A small window for the steps that need the person's attention (recording, installing).
    func panel(_ title: String) {
        if window == nil {
            let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 460, height: 190),
                             styleMask: [.titled, .closable], backing: .buffered, defer: false)
            w.isReleasedWhenClosed = false
            w.level = .floating          // stays in front while the person is talking
            big.font = .systemFont(ofSize: 22, weight: .semibold)
            big.alignment = .center
            small.alignment = .center
            small.textColor = .secondaryLabelColor
            let stack = NSStackView(views: [big, small])
            stack.orientation = .vertical
            stack.spacing = 14
            stack.edgeInsets = NSEdgeInsets(top: 24, left: 24, bottom: 24, right: 24)
            w.contentView = stack
            window = w
        }
        window?.title = title
        big.stringValue = t("Getting ready…", "מתכונן…")
        small.stringValue = ""
        window?.center()
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }

    func progress(_ l: String) {
        small.stringValue = l
        if l.hasPrefix("["), let tag = l.split(separator: "]").first {
            big.stringValue = t("Talk now ", "לדבר עכשיו ") + tag.dropFirst()
        } else if l == "recorded" || l == "הוקלט" {
            big.stringValue = t("Pause…", "הפסקה…")
        } else if l.hasPrefix("saved") || l.hasPrefix("נשמר") {
            big.stringValue = t("Your voice is saved", "הקול נשמר")
        }
    }

    func alert(_ title: String, _ text: String) {
        let a = NSAlert()
        a.messageText = title
        a.informativeText = text
        NSApp.activate(ignoringOtherApps: true)
        a.runModal()
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let delegate = App()
app.delegate = delegate
app.run()
