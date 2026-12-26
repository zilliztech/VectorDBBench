"""Wrapper around the YellowPhoenixOne engine (crown family).

Single-core 2-bit quantized Vamana-class walk with exact f32 re-rank.
Data path: insert_embeddings accumulates train.f32 + ids.i64 (dataset-id
order) -> optimize() runs fit_prep (ITQ/codebook) + pq_vamana (champion
recipe, env-dial pinned) + optional coloc_build fold (opt-in; OFF by default
because 6.6KB colocated rows at 768-d saturate memory bandwidth on multi-core
VMs: measured 26.43 vs 15.73 QPS serial, 22.64 vs 4.96 QPS @ conc-80) ->
glove_engine serve-socket
subprocess: ONE engine process per (data_dir, ef, k), shared by ALL harness
worker processes over a unix socket (2026-12-09 OOM fix — the old per-process
pipe mode spawned N full engine copies and OOM-killed the box at concurrency).

Id contract: the engine returns internal row positions; the harness ground
truth lives in dataset-id space (VectorDBBench shuffles the corpus), so
search results are mapped row -> dataset id via ids.i64 before returning.
"""

import fcntl
import hashlib
import logging
import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterable
from contextlib import contextmanager

import numpy as np

from ..api import MetricType, VectorDB
from .config import YellowPhoenixOneIndexConfig

log = logging.getLogger(__name__)


class YellowPhoenixOne(VectorDB):
    def __init__(
        self,
        dim: int,
        db_config: dict,
        db_case_config: YellowPhoenixOneIndexConfig,
        collection_name: str = "ypc",
        drop_old: bool = False,
        name: str = "YellowPhoenixOne",
        **kwargs,
    ):
        self.name = name
        self.dim = dim
        self.db_config = db_config
        self.case_config = db_case_config
        self.search_parameter = self.case_config.search_param()
        self.collection_name = collection_name

        if self.case_config.metric_type not in (MetricType.COSINE, MetricType.IP):
            raise RuntimeError(
                f"{self.name}: this adapter release supports COSINE/IP datasets "
                f"(metric={self.case_config.metric_type}); the runner normalizes "
                f"cosine data to unit vectors before insert."
            )

        self.data_dir = os.path.join(self.db_config["workdir"], collection_name)
        self.train_f32 = os.path.join(self.data_dir, "train.f32")
        self.ids_i64 = os.path.join(self.data_dir, "ids.i64")
        self._srv = None  # (proc_or_None, sock_path, ef, k); proc None = adopted shared server
        self._ids = None  # lazy row -> dataset-id map, per-process

        if drop_old and os.path.isdir(self.data_dir):
            log.info(f"{self.name} drop_old data dir: {self.data_dir}")
            shutil.rmtree(self.data_dir, ignore_errors=True)
        os.makedirs(self.data_dir, exist_ok=True)

        log.info(f"Case config: {self.case_config.index_param()}")
        log.info(f"Search parameter: {self.search_parameter}")

    def need_normalize_cosine(self) -> bool:
        return True

    @contextmanager
    def init(self):
        yield

    def _kill_server(self):
        if self._srv is not None:
            p = self._srv[0]
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except Exception:
                    p.kill()
            self._srv = None

    def _sock_alive(self, sock_path: str) -> bool:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(2)
                s.connect(sock_path)
            return True
        except OSError:
            return False

    def _ensure_server(self, k: int):
        """One shared serve-socket engine per (data_dir, ef, k) across ALL
        worker processes. A spawn flock serializes first-start; everyone else
        adopts the live socket. Server self-reaps after GLOVE_IDLE_EXIT idle
        seconds, so strays from a finished run die on their own."""
        ef = int(self.search_parameter.get("ef", 5120))
        if self._srv is not None and self._srv[2] == ef and self._srv[3] == k:
            if self._sock_alive(self._srv[1]):
                return
            self._srv = None
        # Turbo arm (2026-12-13; default OFF 2026-12-21): arm CLOC colocation only
        # when db_config['coloc'] is True AND coloc2bit.bin exists. Include coloc in
        # the socket key so a coloc server and a non-coloc server never share /tmp/ypsock_*.
        coloc_path = os.path.join(self.data_dir, "coloc2bit.bin")
        use_coloc = bool(self.db_config.get("coloc", False)) and os.path.exists(coloc_path)
        key = hashlib.md5(
            f"{self.db_config['engine_bin']}|{self.data_dir}|{ef}|{k}|coloc={int(use_coloc)}".encode()
        ).hexdigest()[:16]
        sock_path = f"/tmp/ypsock_{key}.sock"
        lock_path = f"/tmp/ypsock_{key}.spawnlock"
        with open(lock_path, "w") as lockf:
            fcntl.flock(lockf, fcntl.LOCK_EX)
            try:
                if self._sock_alive(sock_path):
                    self._srv = (None, sock_path, ef, k)
                    return
                env = dict(
                    os.environ,
                    EF=str(ef),
                    RERANK="1",
                    K_OUT=str(k),
                    GLOVE_SOCK=sock_path,
                    GLOVE_IDLE_EXIT="600",
                )
                if use_coloc:
                    env.setdefault("GLOVE_COLOC", coloc_path)
                else:
                    env.pop("GLOVE_COLOC", None)
                proc = subprocess.Popen(
                    [self.db_config["engine_bin"], "serve-socket", self.data_dir],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                deadline = time.time() + 180
                while time.time() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(
                            f"{self.name}: serve-socket exited early (rc={proc.returncode})"
                        )
                    if os.path.exists(sock_path) and self._sock_alive(sock_path):
                        self._srv = (proc, sock_path, ef, k)
                        log.info(f"{self.name} serve-socket ready (coloc={use_coloc}, sock={sock_path})")
                        return
                    time.sleep(0.5)
                proc.kill()
                raise RuntimeError(f"{self.name}: serve-socket did not become ready in 180s")
            finally:
                fcntl.flock(lockf, fcntl.LOCK_UN)

    def _load_ids(self) -> np.ndarray | None:
        """row -> dataset-id map written during insert (lazy, per-process)."""
        if self._ids is not None:
            return self._ids
        if not os.path.exists(self.ids_i64):
            log.warning(f"{self.name}: {self.ids_i64} missing; returning raw row ids")
            return None
        self._ids = np.fromfile(self.ids_i64, dtype=np.int64)
        return self._ids

    def insert_embeddings(
        self,
        embeddings: Iterable[list[float]],
        metadata: list[int],
        **kwargs,
    ) -> tuple[int, Exception]:
        try:
            arr = np.asarray(list(embeddings), dtype=np.float32)
            n = len(arr)
            with open(self.train_f32, "ab") as f:
                arr.tofile(f)
            # persist dataset ids in row order (search maps row -> id)
            with open(self.ids_i64, "ab") as f:
                np.asarray(metadata, dtype=np.int64).tofile(f)
            self._ids = None  # invalidate lazy id cache if rows were appended
            return n, None
        except Exception as e:
            log.warning(f"{self.name} insert failed: {e}")
            return 0, e

    def optimize(self, data_size: int | None = None):
        """Build the champion graph from the accumulated train vectors."""
        train = np.memmap(self.train_f32, dtype=np.float32, mode="r")
        if train.size % self.dim != 0:
            raise RuntimeError(f"{self.name}: train.f32 size {train.size} not divisible by dim {self.dim}")
        n = train.size // self.dim
        del train
        log.info(f"{self.name} building champion graph: n={n} d={self.dim} (hours at 1M scale)")

        env = dict(os.environ, YP_ENCODER="itq")
        subprocess.run(
            [sys.executable, self.db_config["fit_prep"], self.train_f32, self.data_dir, str(n), str(self.dim)],
            check=True, env=env,
        )
        bp = self.case_config.index_param()
        benv = dict(
            os.environ,
            YP_R=str(bp["R"]), YP_L=str(bp["L"]), YP_ALPHA_MILLI=str(bp["alpha_milli"]),
            YP_GF_PASSES=str(bp["passes"]), YP_PRUNE_MODE=bp["prune_mode"],
            YP_GF_SELECT=bp["select"], YP_GF_SSG=str(bp["ssg"]),
        )
        graph = os.path.join(self.data_dir, "graph.ypfl")
        subprocess.run(
            [self.db_config["builder_bin"], os.path.join(self.data_dir, "pq_codes.u8"),
             os.path.join(self.data_dir, "pq_meta.json"), self.train_f32, graph],
            check=True, env=benv,
        )
        # coloc fold (opt-in speed arm; non-fatal — engine arms coloc only when
        # coloc=True and coloc2bit.bin exists). Always drop any stale artifact
        # from an earlier build so a failed/disabled fold never arms old bytes.
        coloc_out = os.path.join(self.data_dir, "coloc2bit.bin")
        if os.path.exists(coloc_out):
            os.remove(coloc_out)
        coloc_bin = self.db_config.get("coloc_bin", "")
        if not self.db_config.get("coloc", False):
            log.info(f"{self.name} coloc disabled (default) — serving without the coloc arm")
        elif coloc_bin and os.path.exists(coloc_bin):
            try:
                subprocess.run(
                    [coloc_bin, graph,
                     os.path.join(self.data_dir, "codes2bit.u8"),
                     os.path.join(self.data_dir, "dec_norm2.f32"),
                     coloc_out],
                    check=True, env=dict(os.environ),
                )
                log.info(f"{self.name} coloc fold complete")
            except Exception as ex:
                log.warning(f"{self.name} coloc_build failed ({ex}) — serving without the coloc arm")
        else:
            log.info(f"{self.name} coloc_bin not configured — serving without the coloc arm")
        payload = os.path.join(self.data_dir, "payload.f32")
        if not os.path.exists(payload):
            os.symlink(self.train_f32, payload)
        log.info(f"{self.name} graph build complete")

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        **kwargs,
    ) -> list[int]:
        self._ensure_server(k)
        sock_path = self._srv[1]
        qv = np.asarray(query, dtype=np.float32)
        if self.case_config.metric_type == MetricType.COSINE:
            nrm = float(np.linalg.norm(qv))
            if nrm > 0:
                qv = (qv / nrm).astype(np.float32)
        raw = b""
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(600)
            s.connect(sock_path)
            s.sendall(np.ascontiguousarray(qv).tobytes())
            need = 4 * k
            while len(raw) < need:
                chunk = s.recv(need - len(raw))
                if not chunk:
                    break
                raw += chunk
            s.close()
        except OSError as e:
            self._srv = None  # force re-adopt/re-spawn on next query
            raise RuntimeError(f"{self.name}: socket query failed ({e})")
        if len(raw) < 4 * k:
            raise RuntimeError(f"{self.name}: short read from engine ({len(raw)}/{4*k} bytes)")
        rows = np.frombuffer(raw, dtype=np.uint32).astype(np.int64)
        rows = rows[rows != 0xFFFFFFFF]  # drop engine sentinel padding
        ids = self._load_ids()
        if ids is None:
            raise RuntimeError(f"{self.name}: {self.ids_i64} missing; cannot map rows to dataset ids")
        valid = rows < len(ids)
        return ids[rows[valid]].tolist()

    def __del__(self):
        try:
            self._kill_server()
        except Exception:
            pass
