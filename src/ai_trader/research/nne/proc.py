"""Per-process execution QoS for NNE jobs (Windows).

The governor starts jobs at below-normal priority; Windows 11 then applies EcoQoS power throttling to the process, which
measured 66x slower on a small torch loop (152 s vs 2.3 s, 2026-12-05) while the machine was 84% idle. NNE jobs opt their
OWN process out of execution-speed throttling (SetProcessInformation, ProcessPowerThrottling, state off). The priority
class stays below normal, so the desk and the user's applications still win any contention; nothing else is changed.
"""

from __future__ import annotations

import ctypes
import sys


def no_power_throttling() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes.wintypes as wt

    class PPT(ctypes.Structure):
        _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]

    s = PPT(1, 0x1, 0x0)  # PROCESS_POWER_THROTTLING_CURRENT_VERSION, EXECUTION_SPEED, off
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wt.HANDLE
    k.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k.SetProcessInformation.restype = wt.BOOL
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))
