# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
What an AI agent's program starts: one Blender without a window, and the MCP server connected to it.

The server talks over stdin and stdout, so nothing else may print there. Blender and the server end when this does,
even if this is killed.
"""

import ctypes
import os
import socket
import subprocess
import sys
import time
from ctypes import wintypes

ROOT = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.path.join(ROOT, "blender", "blender.exe")
SERVER = os.path.join(ROOT, "server", "blender-mcp.exe")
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
    end_with_this_program(blender)

    end = time.monotonic() + START_SECONDS
    while True:
        try:
            # Windows keeps trying a closed port, but only every 0.5 s. So give up early and try again.
            socket.create_connection(("127.0.0.1", port), 0.05).close()
            break
        except OSError:
            if blender.poll() is not None or time.monotonic() > end:
                sys.exit("Blender did not start. Run blender\\blender.exe once to see why.")
            time.sleep(0.02)

    os.environ.update(BLENDER_MCP_HOST="127.0.0.1", BLENDER_MCP_PORT=str(port), BLENDER_PATH=BLENDER)
    try:
        server = subprocess.Popen([SERVER], stdin=sys.stdin, stdout=sys.stdout)
        end_with_this_program(server)
        return server.wait()
    finally:
        blender.kill()


if __name__ == "__main__":
    sys.exit(main())
