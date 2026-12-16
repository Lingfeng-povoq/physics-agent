"""Bound local native worker groups and retain one cost record per invocation."""

import os
import subprocess
import time

from physics_agent.state.records import now, write_json
from physics_agent.workflows.processes import stop_process_group
from physics_agent.workflows.recovery import process_identity


def launch(argv, *, cwd, env, log, limits, lock_fd, cancel):
    import psutil

    path = log.with_suffix(".worker.json")
    info = {
        "started": now(),
        "argv": argv,
        "peak_sampled_rss": 0,
        "cpu_seconds": None,
        "exit_code": None,
        "stop_reason": None,
        "monitor_errors": [],
    }
    start = time.monotonic()
    process = None
    try:
        with log.open("xb") as stream:
            process = subprocess.Popen(
                argv,
                cwd=cwd,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock_fd,),
            )
        info["process"] = process_identity(process.pid)
        write_json(path, info)
        while True:
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                info.update(exit_code=process.returncode, cpu_seconds=usage.ru_utime + usage.ru_stime)
                break
            try:
                parent = psutil.Process(process.pid)
                rss = sum(p.memory_info().rss for p in [parent, *parent.children(recursive=True)])
                info["peak_sampled_rss"] = max(info["peak_sampled_rss"], rss)
                if rss > limits["worker_rss_mib"] * 2**20:
                    info["stop_reason"] = "worker_rss_limit"
            except psutil.NoSuchProcess:
                pass  # A child can finish during sampling. wait4 owns the exit result.
            except (psutil.Error, OSError) as exc:
                if not info["monitor_errors"]:
                    info["monitor_errors"].append(str(exc))
            if cancel.is_set():
                info["stop_reason"] = "cancelled"
            elif time.monotonic() - start > limits["stage_seconds"]:
                info["stop_reason"] = "timeout"
            if info["stop_reason"]:
                stop_process_group(process)
                info["exit_code"] = process.returncode
                raise RuntimeError(info["stop_reason"])
            time.sleep(0.2)
        return process.returncode
    finally:
        if process is not None and process.returncode is None:
            stop_process_group(process)
        info.update(ended=now(), seconds=time.monotonic() - start)
        write_json(path, info)
