"""Stop a managed process and the children remaining in its process group."""

import os
import signal
import subprocess


def stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    # A parent may exit before its descendants, including children that ignore
    # SIGTERM. Kill the group even when waiting for the parent already succeeded.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)
