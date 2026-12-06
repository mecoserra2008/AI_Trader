"""Opt the current process out of Windows EcoQoS execution-speed throttling.

The governor runs research jobs at below-normal priority; Windows 11 then throttles them, measured 10-66x slower while the
machine was mostly idle (NNE, 2026-12-05). The priority class stays below normal, so the desk and the user's apps still win
any contention. Called from ai_trader/__init__.py when the governor sets AT_NO_POWER_THROTTLE=1.
"""

from __future__ import annotations

import sys


def no_power_throttling() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes
    import ctypes.wintypes as wt

    class PPT(ctypes.Structure):
        _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]

    s = PPT(1, 0x1, 0x0)  # PROCESS_POWER_THROTTLING_CURRENT_VERSION, EXECUTION_SPEED, off
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wt.HANDLE
    k.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k.SetProcessInformation.restype = wt.BOOL
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))
