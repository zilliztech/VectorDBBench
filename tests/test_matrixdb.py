import copy
import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType, MetricType
from vectordb_bench.backend.clients.matrixdb.config import MatrixDBConfig, MatrixDBIndexConfig
from vectordb_bench.backend.clients.matrixdb.matrixdb import (
    MatrixDB,
    _encode_label,
    build_load_chunk_envelope,
    build_search_batch_raw_envelope,
)
from vectordb_bench.backend.filter import FilterOp, IntFilter, LabelFilter, non_filter


def _unpack_envelope(body: bytes) -> tuple[dict, bytes]:
    (jlen,) = struct.unpack("<I", body[:4])
    header = json.loads(body[4 : 4 + jlen].decode("utf-8"))
    return header, body[4 + jlen :]


class _MockState:
    def __init__(self) -> None:
        self.drops: list[str] = []
        self.chunks: list[tuple[dict, bytes]] = []
        self.row_ids: list[int] = []
        self.ivf_calls: list[tuple[str, dict]] = []
        self.single_searches: list[tuple[str, dict]] = []
        self.batch_searches: list[tuple[str, dict, np.ndarray]] = []
        self.auth_headers: list[str | None] = []


def _build_search_batch_resp(state: _MockState, hdr: dict, raw: bytes) -> bytes:
    batch, dim, k = int(hdr["batch"]), int(hdr["dim"]), int(hdr["k"])
    _ = np.frombuffer(raw, dtype="<f4").reshape(batch, dim)
    use_i64 = hdr.get("return_id_col") == "id" and bool(state.row_ids)
    resp_obj: dict[str, object] = {
        "ok": True,
        "B": batch,
        "k": k,
        "cold_borrows": 0,
        "counts": [min(k, 2) for _ in range(batch)],
    }
    if use_i64:
        resp_obj["id_bytes"] = 8
        ids_out = np.full((batch, k), -1, dtype="<i8")
        ids_out[:, 0], ids_out[:, 1] = state.row_ids[2], state.row_ids[0]
    else:
        ids_out = np.full((batch, k), 0xFFFFFFFF, dtype="<u4")
        ids_out[:, 0], ids_out[:, 1] = 2, 0
    resp_hdr = json.dumps(resp_obj).encode("utf-8")
    scores_out = np.zeros((batch, k), dtype="<f4")
    scores_out[:, 0], scores_out[:, 1] = 0.99, 0.88
    return struct.pack("<I", len(resp_hdr)) + resp_hdr + ids_out.tobytes() + scores_out.tobytes()


def _make_handler(state: _MockState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, code: int, payload: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _handle_load_chunk(self, body: bytes) -> None:
            hdr, raw = _unpack_envelope(body)
            state.chunks.append((hdr, raw))
            for col in hdr["columns"]:
                if col["name"] == "id":
                    id_arr = np.frombuffer(raw[col["offset"] : col["offset"] + col["bytes"]], dtype="<i8")
                    state.row_ids.extend(id_arr.tolist())
            self._send_json(200, {"ok": True, "rows": len(state.row_ids) or hdr["rows"], "cold_borrows": 0})

        def _handle_vector_search(self, table: str, body: bytes) -> None:
            req = json.loads(body.decode("utf-8"))
            state.single_searches.append((table, req))
            k = int(req["k"])
            raw_rows = list(range(k - 1, -1, -1))
            ids = (
                [state.row_ids[r] for r in raw_rows if r < len(state.row_ids)]
                if req.get("return_id_col") == "id" and state.row_ids
                else raw_rows
            )
            scores = [1.0 - 0.01 * i for i in range(len(ids))]
            self._send_json(200, {"ok": True, "ids": ids, "scores": scores})

        def do_GET(self) -> None:
            state.auth_headers.append(self.headers.get("Authorization"))
            if self.path == "/health":
                self._send_json(200, {"ok": True, "status": "ok"})
                return
            self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            state.auth_headers.append(self.headers.get("Authorization"))
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            parts = self.path.strip("/").split("/")
            if len(parts) != 3 or parts[0] != "tables":
                self._send_json(404, {"ok": False, "error": "bad path"})
                return
            _, table, action = parts
            if action == "drop":
                state.drops.append(table)
                state.row_ids.clear()
                self._send_json(200, {"ok": True, "dropped": True})
            elif action == "load_chunk":
                self._handle_load_chunk(body)
            elif action == "build_ivf":
                req = json.loads(body.decode("utf-8"))
                state.ivf_calls.append((table, req))
                self._send_json(200, {"ok": True, "nlist": req["nlist"]})
            elif action == "vector_search":
                self._handle_vector_search(table, body)
            elif action == "search_batch_raw":
                hdr, raw = _unpack_envelope(body)
                batch, dim = int(hdr["batch"]), int(hdr["dim"])
                state.batch_searches.append((table, hdr, np.frombuffer(raw, dtype="<f4").reshape(batch, dim)))
                self._send_bytes(200, _build_search_batch_resp(state, hdr, raw))
            else:
                self._send_json(404, {"ok": False, "error": "unknown action"})

    return Handler


def test_config_validation_and_to_dict() -> None:
    cfg = MatrixDBConfig(uri="http://127.0.0.1:7070/")
    d = cfg.to_dict()
    assert d["uri"] == "http://127.0.0.1:7070"
    assert d["api_key"] == ""
    assert d["verify_tls"] is True

    case_cfg = MatrixDBIndexConfig(metric_type=MetricType.COSINE, quant="int8", nlist=128, nprobe=32)
    assert case_cfg.index_param()["quant"] == "int8"
    assert case_cfg.index_param()["cosine"] is True
    assert case_cfg.search_param()["nprobe"] == 32

    bf_cfg = MatrixDBIndexConfig(metric_type=MetricType.IP, index=IndexType.GPU_BRUTE_FORCE, nprobe=64)
    assert bf_cfg.search_param()["cosine"] is False
    assert bf_cfg.search_param()["nprobe"] == 0


def test_unsupported_metric_raises() -> None:
    bad = MatrixDBIndexConfig(metric_type=MetricType.HAMMING)
    with pytest.raises(ValueError, match="does not support metric_type"):
        bad.index_param()


def test_registry_entries() -> None:
    assert DB.MatrixDB.init_cls is MatrixDB
    assert DB.MatrixDB.config_cls is MatrixDBConfig
    assert DB.MatrixDB.case_config_cls() is MatrixDBIndexConfig
    assert DB.MatrixDB.case_config_cls(IndexType.GPU_IVF_FLAT) is MatrixDBIndexConfig
    assert DB.MatrixDB.case_config_cls(IndexType.GPU_BRUTE_FORCE) is MatrixDBIndexConfig


def test_binary_envelopes() -> None:
    env = build_load_chunk_envelope(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        np.array([101, 202], dtype=np.int64),
        dim=2,
        dtype_wire="FP16",
        cosine=True,
        row_offset=0,
        label_codes=np.array([1, 2], dtype=np.uint32),
        total_rows=4,
    )
    hdr, raw = _unpack_envelope(env)
    assert hdr["rows"] == 2
    assert hdr["row_offset"] == 0
    assert hdr["total_rows"] == 4
    assert hdr["finalize"] is False
    assert [c["name"] for c in hdr["columns"]] == ["v", "id", "label"]
    assert len(raw) == sum(c["bytes"] for c in hdr["columns"])

    batch_env = build_search_batch_raw_envelope(
        np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
        k=5,
        quant="int8",
        cosine=True,
        nprobe=16,
        filters=[{"col": "id", "op": "gte", "value": 100}],
    )
    bhdr, braw = _unpack_envelope(batch_env)
    assert bhdr["batch"] == 2
    assert bhdr["nprobe"] == 16
    assert bhdr["return_id_col"] == "id"
    assert len(braw) == 2 * 2 * 4

    auto_env = build_load_chunk_envelope(
        np.array([[1.0, 2.0]], dtype=np.float32),
        np.array([42], dtype=np.int64),
        dim=2,
        dtype_wire="FP16",
        cosine=True,
    )
    ahdr, _ = _unpack_envelope(auto_env)
    assert "row_offset" not in ahdr
    assert ahdr["append"] is True


def test_end_to_end_mock_server_with_shuffled_ids_and_filters() -> None:
    state = _MockState()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        db_cfg = MatrixDBConfig(uri=f"http://127.0.0.1:{port}", api_key="secret-token").to_dict()
        case_cfg = MatrixDBIndexConfig(
            metric_type=MetricType.COSINE,
            index=IndexType.GPU_IVF_FLAT,
            quant="fp16",
            nlist=128,
            nprobe=16,
            total_rows=4,
        )
        client = MatrixDB(
            dim=4,
            db_config=db_cfg,
            db_case_config=case_cfg,
            collection_name="test-table",
            drop_old=True,
            with_scalar_labels=True,
        )
        assert client.table_name == "test_table"
        assert MatrixDB.supported_filter_types == [FilterOp.NonFilter, FilterOp.NumGE, FilterOp.StrEqual]

        with client.init():
            c1, err1 = client.insert_embeddings(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                [500, 100],
                labels_data=["label_1p", "other"],
            )
            assert err1 is None
            assert c1 == 2

            c2, err2 = client.insert_embeddings(
                [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                [900, 300],
                labels_data=["label_1p", "label_1p"],
            )
            assert err2 is None
            assert c2 == 2
            client.optimize(data_size=4)

            got_single = client.search_embedding([1.0, 0.0, 0.0, 0.0], k=3)
            assert got_single == [900, 100, 500]

            client.prepare_filter(IntFilter(filter_rate=0.01, int_value=250))
            client.search_embedding([1.0, 0.0, 0.0, 0.0], k=2)
            assert state.single_searches[-1][1]["filters"] == [{"col": "id", "op": "gte", "value": 250}]

            client.prepare_filter(LabelFilter(label_percentage=0.01))
            client.search_embedding([1.0, 0.0, 0.0, 0.0], k=2)
            assert state.single_searches[-1][1]["filters"] == [
                {"col": "label", "op": "eq", "value": _encode_label("label_1p")},
            ]

            client.prepare_filter(non_filter)
            batch_res = client.search_embeddings([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], k=4)
            assert batch_res == [[900, 500], [900, 500]]

        cloned = client.copy_for_thread()
        assert cloned._conn is None
        with cloned.init():
            assert cloned.search_embedding([0.0, 1.0, 0.0, 0.0], k=2) == [100, 500]

        assert state.drops == ["test_table"]
        assert len(state.chunks) == 2
        assert "row_offset" not in state.chunks[0][0]
        assert "row_offset" not in state.chunks[1][0]
        assert state.ivf_calls == [("test_table", {"nlist": 4})]
        assert all(h == "Bearer secret-token" for h in state.auth_headers)
    finally:
        srv.shutdown()
        srv.server_close()


def test_stateless_cross_process_client() -> None:
    state = _MockState()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        db_cfg = MatrixDBConfig(uri=f"http://127.0.0.1:{port}", api_key="secret-token").to_dict()
        case_cfg = MatrixDBIndexConfig(
            metric_type=MetricType.COSINE,
            index=IndexType.GPU_IVF_FLAT,
            quant="fp16",
            nlist=128,
            nprobe=16,
            total_rows=4,
        )
        loader = MatrixDB(
            dim=4,
            db_config=db_cfg,
            db_case_config=case_cfg,
            collection_name="proc_table",
            drop_old=True,
            with_scalar_labels=True,
        )
        with loader.init():
            loader.insert_embeddings(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                [500, 100, 900],
                labels_data=["label_1p", "other", "label_1p"],
            )

        worker_opt = MatrixDB.__new__(MatrixDB)
        worker_opt.__dict__.update(copy.deepcopy(loader.__getstate__()))
        with worker_opt.init():
            worker_opt.optimize(data_size=3)

        worker_search = MatrixDB.__new__(MatrixDB)
        worker_search.__dict__.update(copy.deepcopy(loader.__getstate__()))
        with worker_search.init():
            assert worker_search.search_embedding([1.0, 0.0, 0.0, 0.0], k=3) == [900, 100, 500]
            assert state.single_searches[-1][1]["nprobe"] == 16
            worker_search.prepare_filter(LabelFilter(label_percentage=0.01))
            assert worker_search.search_embeddings([[1.0, 0.0, 0.0, 0.0]], k=2) == [[900, 500]]
            expected_code = zlib.crc32(b"label_1p") & 0xFFFFFFFF
            assert state.batch_searches[-1][1]["filters"] == [{"col": "label", "op": "eq", "value": expected_code}]
        assert state.ivf_calls == [("proc_table", {"nlist": 3})]
    finally:
        srv.shutdown()
        srv.server_close()
