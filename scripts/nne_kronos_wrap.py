"""NNE wrapper for NNX's Kronos runner (runs in the isolated nnx_venv, stdlib only): opts this process out of Windows
EcoQoS execution-speed throttling (see src/ai_trader/research/nne/proc.py), then runs scripts/nnx_kronos_runner.py unchanged
with the same arguments. NNX's runner file is not modified."""

import ctypes
import ctypes.wintypes as wt
import runpy
import sys
from pathlib import Path


class PPT(ctypes.Structure):
    _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]


if sys.platform == "win32":
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wt.HANDLE
    k.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    s = PPT(1, 0x1, 0x0)
    k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s))
runner = Path(__file__).resolve().parent / "nnx_kronos_runner.py"
sys.argv = [str(runner), *sys.argv[1:]]
runpy.run_path(str(runner), run_name="__main__")
