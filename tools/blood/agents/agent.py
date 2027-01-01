# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
What an AI agent's program starts: one Blender without a window, and the official MCP server connected to it.

The server talks over stdin and stdout, so nothing else may print there. Blender ends when this does,
even if this is killed.
"""

import ctypes
import os
import site
import socket
import subprocess
import sys
import time
from ctypes import wintypes

ROOT = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.path.join(ROOT, "blender", "blender.exe")
START_SECONDS = 60


def end_with_this_program(process):
    """Windows ends every program in a job when the last handle to the job closes, so when this program ends."""
    class Limits(ctypes.Structure):  # `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`
        _fields_ = [
            ("times", ctypes.c_int64 * 2), ("flags", wintypes.DWORD), ("sizes", ctypes.c_size_t * 2),
            ("active", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("classes", wintypes.DWORD * 2),
            ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    job = kernel.CreateJobObjectW(None, None)
    limits = Limits(flags=0x2000)  # `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`
    if not (job and kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)) and
            kernel.AssignProcessToJobObject(job, int(process._handle))):
        process.kill()
        raise ctypes.WinError(ctypes.get_last_error())
    return job


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    port = free_port()
    # Blender asks for `--online-mode` before it opens any port, also one that only this computer can reach.
    blender = subprocess.Popen(
        [BLENDER, "--background", "--online-mode", "--command", "blender_mcp", "--host", "127.0.0.1", "--port", str(port)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    job = end_with_this_program(blender)  # Keep it: closing it ends Blender.

    # Loading the server takes about as long as starting Blender, so do it while that starts.
    packages = os.path.join(ROOT, "mcp")
    sys.path.insert(0, packages)  # Before the packages that come with Blender.
    site.addsitedir(packages)  # Also reads the `.pth` file that `pywin32` needs.
    from blmcp import main as serve

    end = time.monotonic() + START_SECONDS
    while True:
        try:
            socket.create_connection(("127.0.0.1", port), 1).close()
            break
        except OSError:
            if blender.poll() is not None or time.monotonic() > end:
                sys.exit("Blender did not start. Run blender\\blender.exe once to see why.")
            time.sleep(0.02)

    os.environ.update(BLENDER_MCP_HOST="127.0.0.1", BLENDER_MCP_PORT=str(port), BLENDER_PATH=BLENDER)
    try:
        return serve()
    finally:
        blender.kill()
        del job


if __name__ == "__main__":
    sys.exit(main())
