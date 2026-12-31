"""Detect a bare Option–Command chord on release, ignoring other shortcuts."""
import time
import Quartz as Q


class ModifierChord:
    def __init__(self):
        self.armed = False
        self.started = 0
        self.previous = 0
        self.cancelled = False

    def released(self):
        state = Q.kCGEventSourceStateCombinedSessionState
        mask = Q.kCGEventFlagMaskAlternate | Q.kCGEventFlagMaskCommand
        flags = Q.CGEventSourceFlagsState(state) & (mask | Q.kCGEventFlagMaskControl | Q.kCGEventFlagMaskShift)
        if flags & ~mask:
            self.cancelled = True
        if not flags:
            self.cancelled = False
        if not self.cancelled and flags == mask and self.previous != mask:
            self.armed = True
            self.started = time.monotonic()
        if flags & ~mask or Q.CGEventSourceSecondsSinceLastEventType(state, Q.kCGEventKeyDown) < time.monotonic() - self.started:
            self.armed = False
        self.previous = flags
        if not flags and self.armed:
            self.armed = False
            return True
        return False


class Hotkey:
    """Carbon reservation for one key. Install the event handler once."""
    def __init__(self, keycode, modifiers, tag):
        self.keycode = keycode
        self.modifiers = modifiers
        import ctypes as c
        self.requested = False
        self.registered = False
        self.ref = c.c_void_p()
        self.handler = c.c_void_p()
        carbon = c.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
        self.carbon = carbon
        ptr, uint, status = c.c_void_p, c.c_uint32, c.c_int32

        class Pair(c.Structure):
            _fields_ = [("code", uint), ("number", uint)]

        callback_type = c.CFUNCTYPE(status, ptr, ptr, ptr)
        carbon.GetApplicationEventTarget.restype = ptr
        target = carbon.GetApplicationEventTarget()
        carbon.RegisterEventHotKey.argtypes = [uint,uint,Pair,ptr,uint,c.POINTER(ptr)]
        carbon.InstallEventHandler.argtypes = [ptr,callback_type,uint,c.POINTER(Pair),ptr,c.POINTER(ptr)]
        carbon.GetEventParameter.argtypes = [ptr,uint,uint,ptr,uint,ptr,ptr]
        carbon.UnregisterEventHotKey.argtypes = [ptr]
        code = lambda tag:int.from_bytes(tag.encode("ascii"),"big")
        signature = code(tag)
        self.key_id = Pair(signature,1)
        event = Pair(code("keyb"), 5)  # kEventHotKeyPressed
        def receive(_next, event_ref, _context):
            key = Pair()
            err = carbon.GetEventParameter(event_ref,code("----"),code("hkid"),None,
                                           c.sizeof(key),None,c.byref(key))
            if err or key.code != signature or key.number != 1:
                return -9874  # eventNotHandledErr
            self.requested = True
            return 0
        self.callback = callback_type(receive)
        self.target = target
        self.ready = not carbon.InstallEventHandler(target, self.callback, 1, c.byref(event),
                                                    None, c.byref(self.handler))

    def enable(self, active):
        import ctypes as c
        if not self.ready or self.registered == active:
            return
        self.requested = False
        if active:
            self.registered = not self.carbon.RegisterEventHotKey(
                self.keycode, self.modifiers, self.key_id, self.target, 0, c.byref(self.ref))
        elif not self.carbon.UnregisterEventHotKey(self.ref):
            self.registered = False


class InsertLastHotkey(Hotkey):
    def __init__(self):
        super().__init__(9, (1<<8)|(1<<11)|(1<<12), "LDiV")
        self.enable(True)


class EscapeHotkey(Hotkey):
    def __init__(self):
        super().__init__(53, 0, "LDEs")
