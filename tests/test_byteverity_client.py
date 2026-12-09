"""Offline unit tests for the ByteVerity VectorDB v0.3 client."""

from __future__ import annotations

import json
import pickle
import socket
import struct
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from click.testing import CliRunner

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType, MetricType
from vectordb_bench.backend.clients.byteverity.byteverity import ByteVerity, encode_str_label
from vectordb_bench.backend.clients.byteverity.config import (
    ByteVerityConfig,
    ByteVerityExactConfig,
    ByteVerityGraphRaBitQ4Config,
    ByteVerityRaBitQ1Config,
    ByteVerityRaBitQ4Config,
)
from vectordb_bench.backend.filter import FilterOp
from vectordb_bench.cli.vectordbbench import cli


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


class _StubByteVerityServer:
    """Minimal in-process TCP stub speaking the bv-vectordb-server framed RPC protocol."""

    def __init__(
        self,
        *,
        stats_dim: int = 4,
        stats_metric: str = "L2",
        stats_loaded_flags: int = 8,
        truncate_search: bool = False,
    ) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(4)
        self._stop = threading.Event()
        self.commands: list[dict] = []
        self._inserted = 0
        self._stats_dim = stats_dim
        self._stats_metric = stats_metric
        self._stats_loaded_flags = stats_loaded_flags
        self._truncate_search = truncate_search
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                while not self._stop.is_set():
                    hdr_len_bytes = _recv_exact(conn, 8)
                    if len(hdr_len_bytes) < 8:
                        break
                    hl, bl = struct.unpack("<II", hdr_len_bytes)
                    req = json.loads(_recv_exact(conn, hl).decode("utf-8"))
                    if bl:
                        _recv_exact(conn, bl)
                    self.commands.append(req)
                    cmd = req.get("cmd")
                    payload = b""
                    if cmd == "insert":
                        self._inserted += int(req["count"])
                        resp = {"ok": True, "n": self._inserted}
                    elif cmd == "build":
                        resp = {"ok": True, "n": self._inserted}
                    elif cmd == "stats":
                        resp = {
                            "ok": True,
                            "n": self._inserted,
                            "dim": self._stats_dim,
                            "metric": self._stats_metric,
                            "loaded_flags": self._stats_loaded_flags,
                        }
                    elif cmd == "search":
                        nq, k = int(req["nq"]), int(req["k"])
                        ids = np.arange(nq * k, dtype=np.int32)
                        payload = ids.tobytes()[:2] if self._truncate_search else ids.tobytes()
                        resp = {"ok": True}
                    elif cmd == "filtered_search":
                        nq, k = int(req["nq"]), int(req["k"])
                        ids = np.full((nq, k), 7, dtype=np.int32)
                        scores = np.zeros((nq, k), dtype=np.float32)
                        cnts = np.full(nq, k, dtype=np.uint32)
                        payload = ids.tobytes() + scores.tobytes() + cnts.tobytes()
                        resp = {"ok": True}
                    else:
                        resp = {"ok": True, "ready": True, "version": "0.3.0-stub"}
                    hb = json.dumps(resp).encode("utf-8")
                    conn.sendall(struct.pack("<II", len(hb), len(payload)) + hb + payload)

    def close(self) -> None:
        self._stop.set()
        self._sock.close()
        self._thread.join(timeout=2.0)


def test_db_enum_and_cli_registration() -> None:
    assert DB.ByteVerity.init_cls is ByteVerity
    assert DB.ByteVerity.config_cls is ByteVerityConfig
    assert DB.ByteVerity.case_config_cls(IndexType.HNSW) is ByteVerityGraphRaBitQ4Config
    assert DB.ByteVerity.case_config_cls(IndexType.IVF_RABITQ) is ByteVerityRaBitQ4Config
    assert DB.ByteVerity.case_config_cls(IndexType.IVFSQ8) is ByteVerityExactConfig
    assert "byteverity" in cli.commands


def test_config_and_filter_preparation() -> None:
    cfg = ByteVerityGraphRaBitQ4Config(metric_type=MetricType.COSINE, ef_search=128, rerank_k=128)
    assert cfg.index_param()["mode"] == "graph_rabitq4"
    assert cfg.index_param()["metric_type"] == "COSINE"
    assert cfg.search_param()["ef_search"] == 128

    code = encode_str_label("tenant-alpha")
    assert code == encode_str_label("tenant-alpha")
    assert -(2**31) <= code < 2**31


def test_reject_unsupported_metric_and_mode() -> None:
    bad_metric = ByteVerityGraphRaBitQ4Config(metric_type=MetricType.HAMMING)
    with pytest.raises(ValueError, match="Unsupported metric_type"):
        bad_metric.index_param()

    bad_mode = ByteVerityGraphRaBitQ4Config(metric_type=MetricType.L2, mode="bogus")
    with pytest.raises(ValueError, match="Unsupported ByteVerity mode"):
        bad_mode.index_param()


def test_cli_preserves_mode_specific_defaults() -> None:
    runner = CliRunner()
    with patch("vectordb_bench.backend.clients.byteverity.cli.run") as mock_run:
        res = runner.invoke(cli, ["byteverity", "--case-type", "Performance1536D50K", "--mode", "rabitq1"])
        assert res.exit_code == 0, res.output
        cfg = mock_run.call_args.kwargs["db_case_config"]
        assert isinstance(cfg, ByteVerityRaBitQ1Config)
        assert cfg.nprobe == 128
        assert cfg.rerank_k == 512

    with patch("vectordb_bench.backend.clients.byteverity.cli.run") as mock_run:
        res = runner.invoke(
            cli,
            ["byteverity", "--case-type", "Performance1536D50K", "--mode", "rabitq4", "--rerank-k", "0"],
        )
        assert res.exit_code == 0, res.output
        cfg = mock_run.call_args.kwargs["db_case_config"]
        assert isinstance(cfg, ByteVerityRaBitQ4Config)
        assert cfg.nprobe == 64
        assert cfg.rerank_k == 0


def test_search_window_input_and_drop_old_reuse_validation() -> None:
    server = _StubByteVerityServer(stats_dim=4, stats_metric="L2", stats_loaded_flags=8)
    try:
        # drop_old=False validates existing index dim, metric, and loaded_flags
        with pytest.raises(RuntimeError, match="dim=4, expected dim=8"):
            ByteVerity(
                dim=8,
                db_config=ByteVerityConfig(host="127.0.0.1", port=server.port, db_label="stub"),
                db_case_config=ByteVerityGraphRaBitQ4Config(metric_type=MetricType.L2),
                drop_old=False,
            )

        with pytest.raises(RuntimeError, match="metric='L2', expected 'COSINE'"):
            ByteVerity(
                dim=4,
                db_config=ByteVerityConfig(host="127.0.0.1", port=server.port, db_label="stub"),
                db_case_config=ByteVerityGraphRaBitQ4Config(metric_type=MetricType.COSINE),
                drop_old=False,
            )

        with pytest.raises(RuntimeError, match="missing required mode flag"):
            ByteVerity(
                dim=4,
                db_config=ByteVerityConfig(host="127.0.0.1", port=server.port, db_label="stub"),
                db_case_config=ByteVerityExactConfig(metric_type=MetricType.L2),
                drop_old=False,
            )

        # Valid reuse succeeds and enforces search window >= k, dim match, and int32 ID bounds
        client = ByteVerity(
            dim=4,
            db_config=ByteVerityConfig(host="127.0.0.1", port=server.port, db_label="stub"),
            db_case_config=ByteVerityGraphRaBitQ4Config(metric_type=MetricType.L2, ef_search=16, rerank_k=32),
            drop_old=False,
        )
        with client.init():
            with pytest.raises(ValueError, match="exceeds ef_search=16"):
                client.search_embedding([1.0, 0.0, 0.0, 0.0], k=20)
            with pytest.raises(ValueError, match="Expected query shape"):
                client.search_embedding([1.0, 0.0], k=4)
            with pytest.raises(ValueError, match="k must be > 0"):
                client.search_embedding([1.0, 0.0, 0.0, 0.0], k=0)
            cnt, err = client.insert_embeddings([[1.0, 0.0, 0.0, 0.0]], metadata=[2**32])
            assert cnt == 0
            assert isinstance(err, ValueError)
    finally:
        server.close()

    # Truncated binary payload fails closed
    bad_server = _StubByteVerityServer(truncate_search=True)
    try:
        client = ByteVerity(
            dim=4,
            db_config=ByteVerityConfig(host="127.0.0.1", port=bad_server.port, db_label="stub"),
            db_case_config=ByteVerityGraphRaBitQ4Config(metric_type=MetricType.L2),
            drop_old=True,
        )
        with client.init(), pytest.raises(RuntimeError, match="truncated payload"):
            client.search_embedding([1.0, 0.0, 0.0, 0.0], k=4)
    finally:
        bad_server.close()


def test_end_to_end_socket_rpc_and_pickling() -> None:
    server = _StubByteVerityServer()
    try:
        client = ByteVerity(
            dim=4,
            db_config=ByteVerityConfig(host="127.0.0.1", port=server.port, db_label="stub"),
            db_case_config=ByteVerityGraphRaBitQ4Config(metric_type=MetricType.L2),
            drop_old=True,
        )
        restored = pickle.loads(pickle.dumps(client))  # noqa: S301
        assert restored._port == server.port
        cloned = client.copy_for_thread()
        assert cloned._conn is not client._conn

        with client.init():
            cnt, err = client.insert_embeddings(
                embeddings=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                metadata=[10, 20],
                labels_data=["a", "b"],
            )
            assert err is None
            assert cnt == 2
            client.optimize(data_size=2)

            res = client.search_embedding([1.0, 0.0, 0.0, 0.0], k=2)
            assert res == [0, 1]

            batch = client.search_embeddings([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], k=2)
            assert batch == [[0, 1], [2, 3]]

            client.prepare_filter(SimpleNamespace(type=FilterOp.NumGE, int_value=10))
            filtered = client.search_embedding([1.0, 0.0, 0.0, 0.0], k=2)
            assert filtered == [7, 7]

            client.prepare_filter(SimpleNamespace(type=FilterOp.StrEqual, label_value="a"))
            filtered_batch = client.search_embeddings([[1.0, 0.0, 0.0, 0.0]], k=2)
            assert filtered_batch == [[7, 7]]
    finally:
        server.close()
