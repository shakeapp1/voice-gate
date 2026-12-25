"""Read and set the macOS default input device (CoreAudio through ctypes; no extra packages)."""
import ctypes
import ctypes.util
import struct

_ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
_cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
_cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
_cf.CFRelease.argtypes = [ctypes.c_void_p]


def _cc(s):
    return struct.unpack(">I", s.encode())[0]


class _Addr(ctypes.Structure):
    _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]


SYSTEM, GLOBAL, INPUT = 1, _cc("glob"), _cc("inpt")


def _get(obj, sel, ctype, scope=GLOBAL, count=1):
    addr, size = _Addr(_cc(sel), scope, 0), ctypes.c_uint32(ctypes.sizeof(ctype) * count)
    buf = (ctype * count)()
    if _ca.AudioObjectGetPropertyData(obj, ctypes.byref(addr), 0, None, ctypes.byref(size), buf):
        return None
    return buf


def _name(dev):
    ref = _get(dev, "lnam", ctypes.c_void_p)
    if not ref or not ref[0]:
        return ""
    out = ctypes.create_string_buffer(512)
    _cf.CFStringGetCString(ref[0], out, 512, 0x08000100)  # UTF-8
    _cf.CFRelease(ref[0])
    return out.value.decode("utf-8", "replace")


def devices():
    addr, size = _Addr(_cc("dev#"), GLOBAL, 0), ctypes.c_uint32(0)
    _ca.AudioObjectGetPropertyDataSize(SYSTEM, ctypes.byref(addr), 0, None, ctypes.byref(size))
    ids = _get(SYSTEM, "dev#", ctypes.c_uint32, count=size.value // 4)
    out = []
    for d in ids or []:
        can = _get(d, "dflt", ctypes.c_uint32, scope=INPUT)
        out.append({"id": int(d), "name": _name(d), "can_be_default_input": bool(can and can[0])})
    return out


def default_input():
    d = _get(SYSTEM, "dIn ", ctypes.c_uint32)
    return _name(d[0]) if d else ""


def set_default_input(name_part):
    """Make the first input-capable device whose name contains name_part the default input."""
    for d in devices():
        if d["can_be_default_input"] and name_part.lower() in d["name"].lower():
            addr, val = _Addr(_cc("dIn "), GLOBAL, 0), ctypes.c_uint32(d["id"])
            err = _ca.AudioObjectSetPropertyData(SYSTEM, ctypes.byref(addr), 0, None, 4, ctypes.byref(val))
            if err:
                raise OSError(f"CoreAudio refused to set the default input (error {err})")
            return d["name"]
    raise LookupError(f"no input device matching {name_part!r} can be the default input")
