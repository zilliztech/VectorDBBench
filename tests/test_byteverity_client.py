"""Offline unit tests for the ByteVerity VectorDB v0.3 client."""

from __future__ import annotations

import json
import pickle
import socket
import struct
import threading
from types import SimpleNamespace

import numpy as np

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType, MetricType
from vectordb_bench.backend.clients.byteverity.byteverity import ByteVerity, encode_str_label
from vectordb_bench.backend.clients.byteverity.config import (
    ByteVerityConfig,
    ByteVerityExactConfig,
    ByteVerityGraphRaBitQ4Config,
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

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(4)
        self._stop = threading.Event()
        self.commands: list[dict] = []
        self._inserted = 0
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
                    elif cmd == "search":
                        nq, k = int(req["nq"]), int(req["k"])
                        ids = np.arange(nq * k, dtype=np.int32)
                        payload = ids.tobytes()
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
    cfg = ByteVerityGraphRaBitQ4Config(metric_type=MetricType.COSINE, ef_search=96, rerank_k=64)
    assert cfg.index_param()["mode"] == "graph_rabitq4"
    assert cfg.index_param()["metric_type"] == "COSINE"
    assert cfg.search_param()["ef_search"] == 96

    code = encode_str_label("tenant-alpha")
    assert code == encode_str_label("tenant-alpha")
    assert -(2**31) <= code < 2**31


def test_end_to_end_socket_rpc_and_pickling() -> None:
    server = _StubByteVerityServer()
    try:
        client = ByteVerity(
            dim=4,
            db_config=ByteVerityConfig(host="127.0.0.1", port=server.port, db_label="stub"),
            db_case_config=ByteVerityGraphRaBitQ4Config(metric_type=MetricType.L2),
            drop_old=True,
        )
        restored = pickle.loads(pickle.dumps(client))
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
