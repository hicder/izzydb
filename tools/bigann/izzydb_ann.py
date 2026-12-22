"""BIGANN benchmark adapter for IzzyDB.

Kept in the IzzyDB repo under tools/bigann and copied into the Big ANN
Benchmarks checkout by tools/bigann/run.sh. Runs the Rust helper
(izzydb_runner) as a persistent query server, so index loading happens once
and per-query timing only measures search + pipe/IPC overhead.
"""

from __future__ import absolute_import

import json
import os
import re
import shutil
import struct
import subprocess

import numpy as np
import psutil

from benchmark.algorithms.base import BaseANN
from benchmark.datasets import DATASETS

METRIC_MAP = {
    "euclidean": "l2",
    "l2": "l2",
    "angular": "cosine",
    "cosine": "cosine",
    "ip": "dot",
    "dot": "dot",
}

DTYPE_MAP = {
    "float32": "f32",
    "f32": "f32",
    "uint8": "u8",
    "u8": "u8",
}


def _runner_bin():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if os.environ.get("IZZYDB_RUNNER_BIN"):
        candidates.append(os.environ["IZZYDB_RUNNER_BIN"])
    if os.environ.get("IZZYDB_ROOT"):
        candidates.append(
            os.path.join(
                os.environ["IZZYDB_ROOT"], "target", "release", "izzydb_runner"
            )
        )
    # If run directly from the IzzyDB checkout (tools/bigann/izzydb_ann.py).
    candidates.append(
        os.path.abspath(
            os.path.join(here, "..", "..", "target", "release", "izzydb_runner")
        )
    )
    candidates.append(os.path.join(here, "bin", "izzydb_runner"))
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise RuntimeError(
        "IzzyDB runner binary not found. Build it with "
        "tools/bigann/build_runner.sh or set IZZYDB_RUNNER_BIN. Tried: "
        + ", ".join(str(p) for p in candidates)
    )


class IzzydbANN(BaseANN):
    """IzzyDB adapter implementing the BIGANN BaseANN interface."""

    def __init__(self, metric, index_params):
        self._dataset_metric = metric
        self._metric = METRIC_MAP.get(metric)
        if self._metric is None:
            raise ValueError(f"unsupported metric for IzzyDB: {metric}")
        self._index_params = dict(index_params or {})
        self._query_params = {}
        self.name = self._index_params.get("identifier", "izzydb")
        self._proc = None
        self._dataset = None
        self.res = None

    # ------------------------------------------------------------------
    # BaseANN interface
    # ------------------------------------------------------------------
    def track(self):
        return "T1"

    def __str__(self):
        return self.name

    def _index_dir(self, dataset):
        ds = DATASETS[dataset]()
        params = {k: v for k, v in self._index_params.items() if k != "identifier"}
        key = re.sub(r"\W+", "_", json.dumps(params, sort_keys=True)).strip("_")
        if len(key) > 120:
            key = key[-120:]
        if not key:
            key = "default"
        root = os.environ.get("IZZYDB_INDEX_DIR")
        if root:
            root = os.path.abspath(os.path.expanduser(root))
        else:
            root = os.path.join(os.getcwd(), "data", "indices", "izzydb")
        return os.path.join(root, ds.short_name(), key)

    def _dim(self, dataset):
        return DATASETS[dataset]().d

    def _common_runner_args(self, dataset):
        ds = DATASETS[dataset]()
        dtype = DTYPE_MAP.get(str(ds.dtype))
        if dtype is None:
            raise ValueError(f"unsupported dataset dtype for IzzyDB: {ds.dtype}")
        if self._metric is None:
            self._metric = METRIC_MAP[ds.distance()]
        return ds, dtype

    def _start_server(self, dataset):
        if self._proc is not None and self._proc.poll() is None:
            return
        ds, dtype = self._common_runner_args(dataset)
        index_dir = self._index_dir(dataset)
        cmd = [
            _runner_bin(),
            "serve",
            "--db",
            index_dir,
            "--dim",
            str(ds.d),
            "--dtype",
            dtype,
            "--metric",
            self._metric,
            "--max-leaf-size",
            str(self._index_params.get("max_leaf_size", 160)),
            "--min-leaf-size",
            str(self._index_params.get("min_leaf_size", 32)),
        ]
        if "enable_lire" in self._index_params:
            cmd += [
                "--enable-lire",
                str(bool(self._index_params["enable_lire"])).lower(),
            ]
        if "large_scale" in self._index_params:
            cmd += [
                "--large-scale",
                str(bool(self._index_params["large_scale"])).lower(),
            ]
        for flag, key in [
            ("--max-replicas", "max_replicas"),
            ("--boundary-epsilon", "boundary_epsilon"),
            ("--soar-lambda", "soar_lambda"),
        ]:
            if key in self._index_params:
                cmd += [flag, str(self._index_params[key])]
        if "enable_rng_pruning" in self._index_params:
            cmd += [
                "--enable-rng-pruning",
                str(bool(self._index_params["enable_rng_pruning"])).lower(),
            ]
        if "centroid_graph" in self._index_params:
            cmd += [
                "--centroid-graph",
                str(bool(self._index_params["centroid_graph"])).lower(),
            ]
        print("Starting IzzyDB query server:", " ".join(cmd))
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self._dataset = dataset
        # Ping with an empty request so startup/index load finishes before the
        # benchmark starts timing queries.
        self._proc.stdin.write(
            struct.pack("<IIIififIffi", 0, 0, 1, 0, 2.0, -1, 0.5, 256, float("nan"), 0, 0)
        )
        self._proc.stdin.flush()
        hdr = self._read_exact(8)
        nq, k = struct.unpack("<II", hdr)
        if nq != 0 or k != 0:
            raise RuntimeError("unexpected ping response from IzzyDB server")

    def _read_exact(self, n):
        chunks = []
        remaining = n
        while remaining > 0:
            chunk = self._proc.stdout.read(remaining)
            if not chunk:
                code = self._proc.poll()
                raise RuntimeError(
                    f"IzzyDB server closed stdout unexpectedly (exit={code})"
                )
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def fit(self, dataset):
        ds, dtype = self._common_runner_args(dataset)
        index_dir = self._index_dir(dataset)
        os.makedirs(os.path.dirname(index_dir), exist_ok=True)
        if os.path.exists(index_dir):
            shutil.rmtree(index_dir)

        parquet_path = self._index_params.get("parquet") or os.environ.get(
            "IZZYDB_PARQUET"
        )
        cmd = [_runner_bin(), "build", "--db", index_dir]
        if parquet_path:
            parquet_path = os.path.abspath(os.path.expanduser(str(parquet_path)))
            if not os.path.exists(parquet_path):
                raise FileNotFoundError(
                    f"IZZYDB_PARQUET/parquet does not exist: {parquet_path}"
                )
            cmd += ["--parquet", parquet_path]
        else:
            cmd += ["--input", ds.get_dataset_fn()]
        cmd += [
            "--dim",
            str(ds.d),
            "--dtype",
            dtype,
            "--metric",
            self._metric,
            "--fill-factor",
            str(self._index_params.get("fill_factor", 0.75)),
            "--train-sample",
            str(self._index_params.get("train_sample", 1_000_000)),
            "--memory-mb",
            str(self._index_params.get("memory_mb", 2048)),
        ]
        if "threads" in self._index_params:
            cmd += ["--threads", str(self._index_params["threads"])]
        if "max_leaf_size" in self._index_params:
            cmd += ["--max-leaf-size", str(self._index_params["max_leaf_size"])]
        if "min_leaf_size" in self._index_params:
            cmd += ["--min-leaf-size", str(self._index_params["min_leaf_size"])]
        if "enable_lire" in self._index_params:
            cmd += [
                "--enable-lire",
                str(bool(self._index_params["enable_lire"])).lower(),
            ]
        if "large_scale" in self._index_params:
            cmd += [
                "--large-scale",
                str(bool(self._index_params["large_scale"])).lower(),
            ]
        for flag, key in [
            ("--max-replicas", "max_replicas"),
            ("--boundary-epsilon", "boundary_epsilon"),
            ("--soar-lambda", "soar_lambda"),
        ]:
            if key in self._index_params:
                cmd += [flag, str(self._index_params[key])]
        if "enable_rng_pruning" in self._index_params:
            cmd += [
                "--enable-rng-pruning",
                str(bool(self._index_params["enable_rng_pruning"])).lower(),
            ]
        if "centroid_graph" in self._index_params:
            cmd += [
                "--centroid-graph",
                str(bool(self._index_params["centroid_graph"])).lower(),
            ]
        print("Building IzzyDB index:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        self._start_server(dataset)

    def load_index(self, dataset):
        index_dir = self._index_dir(dataset)
        if not os.path.exists(os.path.join(index_dir, "CURRENT")):
            return False
        print(f"Loading IzzyDB index from {index_dir}")
        self._start_server(dataset)
        return True

    def index_files_to_store(self, dataset):
        return [self._index_dir(dataset), "", []]

    def set_query_arguments(self, query_args):
        if query_args is None:
            query_args = {}
        elif isinstance(query_args, str):
            query_args = json.loads(query_args)
        self._query_params = dict(query_args)
        print("IzzyDB query parameters:", self._query_params)

    def query(self, X, k):
        if self._proc is None or self._proc.poll() is not None:
            if self._dataset is None:
                raise RuntimeError("query() called before fit/load_index")
            self._start_server(self._dataset)
        X = np.ascontiguousarray(X, dtype=np.float32)
        nq, dim = X.shape
        expected_dim = self._dim(self._dataset)
        if dim != expected_dim:
            raise ValueError(f"query dim {dim} != collection dim {expected_dim}")

        beam_width = int(self._query_params.get("beam_width", 8))
        rerank = int(
            self._query_params.get(
                "rerank", self._query_params.get("rerank_candidates", 100)
            )
        )
        routing_probe_expand = float(
            self._query_params.get("routing_probe_expand", 2.0)
        )
        nprobe = int(self._query_params.get("nprobe", -1))
        centroid_beam_scale = float(
            self._query_params.get("centroid_beam_scale", 0.5)
        )
        max_extra = int(
            self._query_params.get("routing_probe_expand_max_extra", 256)
        )
        prune_eps_raw = self._query_params.get("centroid_prune_eps", None)
        prune_eps = float("nan") if prune_eps_raw is None else float(prune_eps_raw)
        adaptive = 1 if self._query_params.get("adaptive_probing", False) else 0
        use_graph = 1 if self._query_params.get("centroid_graph", False) else 0

        header = struct.pack(
            "<IIIififIffi",
            nq,
            k,
            beam_width,
            rerank,
            routing_probe_expand,
            nprobe,
            centroid_beam_scale,
            max_extra,
            prune_eps,
            adaptive,
            use_graph,
        )
        proc = self._proc
        proc.stdin.write(header)
        proc.stdin.write(X.tobytes())
        proc.stdin.flush()

        resp_hdr = self._read_exact(8)
        rnq, rk = struct.unpack("<II", resp_hdr)
        if rnq != nq or rk != k:
            raise RuntimeError(
                f"unexpected response shape ({rnq}, {rk}), expected ({nq}, {k})"
            )
        body = self._read_exact(nq * k * 8)
        res = np.frombuffer(body, dtype="<i8").reshape(nq, k)
        self.res = res.astype(np.int32)

    def range_query(self, X, radius):
        raise NotImplementedError("range search is not supported by IzzydbANN")

    def get_results(self):
        return self.res

    def get_additional(self):
        return {}

    def get_memory_usage(self):
        rss = psutil.Process().memory_info().rss
        if self._proc is not None and self._proc.poll() is None:
            try:
                rss += psutil.Process(self._proc.pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return rss / 1024

    def done(self):
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                self._proc.wait()
            self._proc = None
