"""Fresh process per mode, single local client, one worker, no request cache."""

import argparse
import json
import platform
import socket
import subprocess
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time, sleep

import psutil
import uvicorn

from search.api import create_app
from search.catalog import Catalog
from search.config import MODEL
from search.engine import Engine
from search.model import WEIGHTS

from .run import cases

MODES = ("lexical", "semantic", "previous", "hybrid")


def describe(samples):
    ordered = sorted(samples)
    return {
        f"p{q}": round(ordered[ceil(q * len(samples) / 100) - 1], 4) for q in (50, 95)
    }


def measure(mode, repeats):
    start = perf_counter()
    catalog = Catalog.load()
    read = perf_counter()
    engine = Engine(catalog, lexical_only=mode == "lexical")
    indexed = perf_counter()
    if mode != "lexical" and engine.dense is None:
        raise RuntimeError("Run python -m search.model first")
    requests = [case.request() for case in cases(catalog)]
    first, _ = engine.search(requests[0], mode)
    rss = psutil.Process().memory_info().rss / 2**20
    samples = defaultdict(list)
    for req in requests:
        engine.search(req, mode)
    for req in requests * repeats:
        result, stages = engine.search(req, mode)
        samples["engine"].append(result.latency_ms)
        for key, value in vars(stages).items():
            samples[key].append(value)
    # Windows process_time can tick more slowly than a whole lexical pass.
    # Measure CPU separately for at least one second of wall time.
    cpu_count = 0
    deadline = perf_counter() + 1
    cpu = process_time()
    while perf_counter() < deadline:
        for req in requests:
            engine.search(req, mode)
            cpu_count += 1
    cpu_ms = 1000 * (process_time() - cpu) / cpu_count
    http, concurrent, qps = http_samples(engine, mode, requests, repeats)
    return {
        "read_validate_ms": round(1000 * (read - start), 3),
        "index_ms": round(1000 * (indexed - read), 3),
        "first_engine_ms": first.latency_ms,
        "rss_mib": round(rss, 2),
        "vector_bytes": engine.dense.matrix.nbytes if engine.dense else 0,
        "model_files_bytes": sum(
            (MODEL / f).stat().st_size for f in (WEIGHTS, "tokenizer.json")
        )
        if engine.dense
        else 0,
        "engine_cpu_ms_per_query": round(cpu_ms, 5),
        "cpu_sample_count": cpu_count,
        "warm_ms": {
            k: describe(v)
            for k, v in {
                **samples,
                "http": http,
                "http_four_clients": concurrent,
            }.items()
        },
        "four_client_http_qps": round(qps, 2),
        "serial_http_qps": round(1000 / mean(http), 2),
    }


def http_samples(engine, mode, requests, repeats):
    config = uvicorn.Config(
        create_app(engine, mode), log_level="warning", access_log=False
    )
    server = uvicorn.Server(config)
    payloads = [r.model_dump_json().encode() for r in requests]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        address = sock.getsockname()

        def replay(batch):
            connection = HTTPConnection(*address, timeout=10)
            samples = []
            try:
                for body in batch:
                    start = perf_counter()
                    connection.request(
                        "POST", "/search", body, {"Content-Type": "application/json"}
                    )
                    response = connection.getresponse()
                    data = response.read()
                    elapsed = 1000 * (perf_counter() - start)
                    result = json.loads(data)
                    if (
                        response.status != 200
                        or result["mode"] != mode
                        or result["query"] != json.loads(body)["query"]
                    ):
                        raise RuntimeError(data)
                    samples.append((elapsed, [hit["id"] for hit in result["results"]]))
            finally:
                connection.close()
            return samples

        try:
            deadline = perf_counter() + 10
            while not server.started:
                if not thread.is_alive() or perf_counter() > deadline:
                    raise RuntimeError("Local HTTP server failed to start")
                sleep(0.01)
            serial = replay(payloads * (repeats + 1))[len(payloads) :]
            batches = [(payloads * repeats)[i::4] for i in range(4)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                started = perf_counter()
                runs = list(pool.map(replay, batches))
                qps = len(serial) / (perf_counter() - started)
            for i, run in enumerate(runs):
                if [ids for _, ids in run] != [ids for _, ids in serial[i::4]]:
                    raise RuntimeError("Concurrent ranking differs from serial ranking")
        finally:
            server.should_exit = True
            thread.join(10)
    return [ms for ms, _ in serial], [ms for run in runs for ms, _ in run], qps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use a positive repeat count")
    if args.mode:
        print(json.dumps(measure(args.mode, args.repeats)))
        return
    catalog = Catalog.load()
    report = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu": psutil.cpu_count(),
        "memory_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(),
        "products": len(catalog.products),
        "posts": len(catalog.posts),
        "warm_samples_per_mode_per_path": len(cases(catalog)) * args.repeats,
    }
    for mode in MODES:
        cmd = [
            sys.executable,
            "-m",
            "evaluation.benchmark",
            "--mode",
            mode,
            "--repeats",
            str(args.repeats),
        ]
        report[mode] = json.loads(subprocess.check_output(cmd, text=True, timeout=180))
    output = json.dumps(report, indent=2)
    print(output)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
