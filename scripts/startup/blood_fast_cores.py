# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Lets Blender use all cores when it runs without a window on Windows.

Many processors have fast and slow cores. Windows may keep programs without a window on the slow ones, and then
rendering takes about twice as long. This asks Windows not to do that, for this Blender only,
like `--qos high` does. If somebody sets `--qos`, that decides.
"""

import sys

import bpy


@bpy.app.handlers.persistent  # Stays when a file is loaded.
def use_fast_cores(*_args):
    import ctypes
    from ctypes import wintypes

    # `PROCESS_POWER_THROTTLING_STATE`: version 1, control the execution speed (1), and don't throttle it (0).
    state = (wintypes.ULONG * 3)(1, 1, 0)
    try:
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        # 4 is `ProcessPowerThrottling`. Windows versions that don't know it return an error, which changes nothing.
        kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, state, ctypes.sizeof(state))
    except (AttributeError, OSError):
        pass  # A Windows without this function.


def register():
    if sys.platform != "win32" or not bpy.app.background or bpy.app.module:
        return
    end = sys.argv.index("--") if "--" in sys.argv else None  # What follows is for scripts, not for Blender.
    if "--qos" not in sys.argv[:end]:
        use_fast_cores()
        # Blender takes the request back when it runs a bake as a job, so ask again before each render.
        bpy.app.handlers.render_init.append(use_fast_cores)


def unregister():
    if use_fast_cores in bpy.app.handlers.render_init:
        bpy.app.handlers.render_init.remove(use_fast_cores)
