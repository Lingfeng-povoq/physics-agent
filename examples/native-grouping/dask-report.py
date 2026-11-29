"""Execute a validphys card on an explicit, one-worker loopback Dask scheduler."""

import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
import logging
import sys
from pathlib import Path
from time import monotonic

from distributed import Client, LocalCluster
from reportengine import resourcebuilder
from validphys.app import App


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    # reportengine 0.32 uses an API removed from the tested distributed release.
    # Limit the alias and client ownership to the executor in this short-lived process.
    needs_alias = not hasattr(Client, "register_worker_plugin")
    if needs_alias and version("reportengine") != "0.32":
        parser.error("review the worker-plugin compatibility for this reportengine release")

    class ScopedClient(Client):
        if needs_alias:
            def register_worker_plugin(self, plugin):
                return self.register_plugin(plugin)

    start = monotonic()
    native_client = resourcebuilder.Client
    with ExitStack() as resources:
        cluster = resources.enter_context(LocalCluster(
            host="127.0.0.1", protocol="tcp", scheduler_port=0, dashboard_address=None,
            scheduler_kwargs={"dashboard_address": "127.0.0.1:0"},
            n_workers=1, threads_per_worker=1, processes=False, memory_limit="1 GiB",
            silence_logs=logging.WARNING,
        ))

        def connect(address):
            if address != cluster.scheduler_address:
                raise ValueError("Expected the scheduler created by this invocation")
            client = resources.enter_context(ScopedClient(address, timeout="10s"))
            client.wait_for_workers(1, timeout=10)
            workers = client.scheduler_info()["workers"]
            if len(workers) != 1 or next(iter(workers.values()))["nthreads"] != 1:
                raise RuntimeError("Expected one Dask worker with one task thread")
            print(json.dumps({"scheduler": address, "workers": {
                key: {field: info[field] for field in ("nthreads", "memory_limit")}
                for key, info in workers.items()
            }, "processes": False, "client_count": 1, "scoped_plugin_alias": needs_alias,
                "cluster_and_client_startup_seconds": monotonic() - start}), flush=True)
            return client

        resourcebuilder.Client = connect
        original_argv = sys.argv
        sys.argv = [original_argv[0], str(args.card), "--no-net", "-o", str(args.output), "--parallel",
                    "--scheduler", cluster.scheduler_address, "-x", "physics_agent.tools.native_grouping"]
        try:
            App().main()
        finally:
            sys.argv = original_argv
            resourcebuilder.Client = native_client
    print(json.dumps({"cluster_status_after_cleanup": cluster.status.name,
                      "wall_seconds": monotonic() - start}), flush=True)


if __name__ == "__main__":
    main()
