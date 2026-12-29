"""VectorDBBench client for the embedded indexes of RaBitQ-Library (``rabitqlib``).

The library runs in-process, while VectorDBBench loads, optimizes and searches in
separate processes, so all state lives in files under ``db_config["path"]``:

- load: ``insert_embeddings`` appends each batch to a raw buffer
  (``<index type>.buffer.vectors.f32`` and ``<index type>.buffer.ids.i64``,
  row-aligned under one lock, since up to four insert threads share the client);
- optimize: the index type's config builds the buffer into one index in a single
  ``add``, which also trains any centroids, on a sample of the data. The client saves
  it with the map from library point IDs to dataset IDs and a manifest of the
  build parameters, all named after the index type (``rabitqlib_hnsw.*``), so
  index types can share a path;
- search: every search process loads the saved index when it receives the
  client, before the concurrent-search timer starts.

Only unfiltered static performance cases are supported: the indexes cannot
filter on scalars, and vectors arriving after the build are rejected rather
than lost.
"""

from __future__ import annotations

import array
import json
import logging
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import rabitqlib

from vectordb_bench.backend.filter import Filter, FilterOp
from vectordb_bench.backend.payload import PayloadProfile

from ..api import NonRetryableInsertError, VectorDB

if TYPE_CHECKING:
    from .config import RaBitQLibIndexConfig

log = logging.getLogger(__name__)

# Library point ID for an empty result slot (k above the number of points).
# The rabitqlib indexes reject smaller dimensions.
MIN_DIM = 64
MANIFEST_VERSION = 1


# Dataset fields that only pick queries, ground truth or filter labels; the built index never depends on them.
QUERY_ONLY_FIELDS = frozenset(
    {
        "with_gt",
        "test_file",
        "test_id_field",
        "test_vector_field",
        "gt_file",
        "gt_id_field",
        "gt_neighbors_field",
        "with_scalar_labels",
        "scalar_labels_file_separated",
        "scalar_labels_file",
        "scalar_label_percentages",
        "scalar_int_rates",
        "label_percentages",
    }
)


def _training_identity(dataset_identity: dict) -> dict:
    """The dataset fields a built index depends on, plus custom training-file stats."""
    identity = {key: value for key, value in dataset_identity.items() if key not in QUERY_ONLY_FIELDS}
    if identity.get("is_custom"):
        identity["train_files"] = _train_file_stats(dataset_identity)
    # Round-trip through JSON so it compares equal to the copy read back from the manifest.
    return json.loads(json.dumps(identity))


def _train_file_stats(dataset_identity: dict) -> dict:
    """Size and mtime of each custom training file, so files replaced in place are caught.

    shortcut: a copy that keeps size and mtime (cp -p, rsync -a) is not detected; hash contents if that matters.
    """
    from vectordb_bench import config
    from vectordb_bench.backend.dataset import CustomDataset

    data = CustomDataset.model_validate(dataset_identity)
    # Same location the dataset manager reads from (DatasetManager.data_dir).
    data_dir = Path(config.DATASET_LOCAL_DIR, data.name.lower(), data.dir_name)
    stats = {}
    for name in data.train_files:
        try:
            st = (data_dir / name).stat()
        except FileNotFoundError:
            msg = f"RaBitQLib: custom training file {data_dir / name} is missing, so the index cannot be checked"
            raise ValueError(msg) from None
        stats[name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return stats


def _describe(key: str, value: Any) -> str:
    """A short form of a manifest value for error messages; dataset dumps are long."""
    if key == "dataset":
        if not isinstance(value, dict):
            return "no recorded dataset"
        return f"the {value.get('name')} dataset of {value.get('size')} vectors"
    return str(value)


class RaBitQLib(VectorDB):
    supported_filter_types: list[FilterOp] = [FilterOp.NonFilter]
    supports_batch_search: bool = True
    # Insert threads share one client; appends are serialized by self._lock.
    thread_safe: bool = True

    def __init__(
        self,
        dim: int,
        db_config: dict,
        db_case_config: RaBitQLibIndexConfig,
        collection_name: str = "",
        drop_old: bool = False,
        dataset_identity: dict | None = None,
        **kwargs,
    ):
        self.name = "RaBitQLib"
        if not dataset_identity:
            msg = f"{self.name} requires a dataset identity to validate saved-index reuse"
            raise ValueError(msg)
        if dim < MIN_DIM:
            msg = f"{self.name} requires dim >= {MIN_DIM}, got {dim}"
            raise ValueError(msg)
        self.dim = dim
        self.case_config = db_case_config
        self.index_type = db_case_config.index.value
        self.index_param = db_case_config.index_param()
        # COSINE and IP both build an "ip" index, but COSINE vectors are normalized first.
        self.metric_type = db_case_config.metric_type.value
        self.dataset_identity = _training_identity(dataset_identity)
        self.path = Path(db_config["path"])
        self.path.mkdir(parents=True, exist_ok=True)
        # Every file is named after the index type, so index types can share a path.
        self.vectors_file = f"{self.index_type}.buffer.vectors.f32"
        self.ids_file = f"{self.index_type}.buffer.ids.i64"
        self.buffer_files = (self.vectors_file, self.ids_file)
        self.index_file = f"{self.index_type}.index"
        self.id_map_file = f"{self.index_type}.id_map.npy"
        self.manifest_file = f"{self.index_type}.manifest.json"

        # Runtime state, created per process and never pickled.
        self._lock: threading.Lock | None = None
        self._writers: tuple | None = None
        self._index: Any = None
        self._id_map: np.ndarray | None = None

        if drop_old:
            # Remove only this index type's files: the path may hold other data.
            for name in (*self.buffer_files, self.index_file, self.id_map_file, self.manifest_file):
                self._file(name).unlink(missing_ok=True)
            log.info(f"{self.name}: cleared {self.index_type} files under {self.path}")
        elif self._file(self.manifest_file).exists():
            self._check_manifest()
        elif any(self._file(name).exists() for name in self.buffer_files):
            msg = (
                f"{self.name}: {self.path} holds an unbuilt load buffer from an earlier run; "
                "rerun with drop_old so it is not loaded twice"
            )
            raise RuntimeError(msg)

    def _file(self, name: str) -> Path:
        return self.path / name

    def _built(self) -> bool:
        return self._file(self.manifest_file).exists()

    def __getstate__(self) -> dict:
        """Drop per-process handles: the client is pickled into spawned processes."""
        state = self.__dict__.copy()
        for key in ("_lock", "_writers", "_index", "_id_map"):
            state[key] = None
        return state

    def __setstate__(self, state: dict) -> None:
        """Load a built index as soon as a spawned process receives the client.

        The concurrent search runner calls ``init`` only after its start barrier, so
        loading there would count every process's index load (seconds per GB, all
        processes reading at once) as search time and understate QPS. Unpickling
        happens before the barrier: ``MultiProcessingSearchRunner`` submits its bound
        ``search`` method to a ``ProcessPoolExecutor`` (mp_runner.py), which pickles
        the runner and this client into each worker, and the barrier is inside
        ``search``. Load and optimize processes find no built index and skip this.

        A failed load is left for ``init`` to retry and raise: an error raised while
        unpickling kills the worker before the barrier, and the runner then waits out
        its whole concurrency timeout instead of reporting it.
        """
        self.__dict__.update(state)
        if self._built():
            try:
                self._load_index()
            except Exception:
                log.exception(f"{self.name}: loading the {self.index_type} index failed; init will raise it")
                self._index = self._id_map = None

    def _load_index(self) -> None:
        self._index = self.case_config.load(str(self._file(self.index_file)))
        self._id_map = np.load(self._file(self.id_map_file))

    def _build_identity(self) -> dict:
        """What a reused index must match; search parameters such as ef may differ."""
        return {
            "dataset": self.dataset_identity,
            "dim": self.dim,
            "metric_type": self.metric_type,
            "index_param": self.index_param,
            # Saved indexes are only known to load in the version that wrote them.
            "rabitqlib_version": rabitqlib.__version__,
        }

    def _check_manifest(self) -> None:
        """Refuse to reuse an index built from another dataset or with other parameters, dim or metric."""
        try:
            manifest = json.loads(self._file(self.manifest_file).read_text())
        except (OSError, ValueError):
            manifest = None
        if not isinstance(manifest, dict):
            msg = f"{self.name}: the {self.index_type} manifest under {self.path} is unreadable. Rerun with drop_old."
            raise ValueError(msg)  # noqa: TRY004 - same error as every other unusable manifest
        if manifest.get("version") != MANIFEST_VERSION:
            msg = (
                f"{self.name}: the {self.index_type} manifest under {self.path} has version "
                f"{manifest.get('version')}, this client writes {MANIFEST_VERSION}. Rerun with drop_old to rebuild."
            )
            raise ValueError(msg)
        expected = self._build_identity()
        found = {key: manifest.get(key) for key in expected}
        mismatches = []
        for key, needed in expected.items():
            if found[key] == needed:
                continue
            built, wanted = _describe(key, found[key]), _describe(key, needed)
            if built == wanted:
                # Same name and size, but other fields differ.
                same_settings = isinstance(found[key], dict) and {
                    k: v for k, v in found[key].items() if k != "train_files"
                } == {k: v for k, v in needed.items() if k != "train_files"}
                built += " whose training files changed since" if same_settings else " with other settings"
            mismatches.append(f"{key}: built with {built}, this case needs {wanted}")
        if mismatches:
            msg = (
                f"{self.name}: the {self.index_type} index under {self.path} does not match this case "
                f"({'; '.join(mismatches)}). Rerun with drop_old to rebuild."
            )
            raise ValueError(msg)
        missing = [name for name in (self.index_file, self.id_map_file) if not self._file(name).exists()]
        if missing:
            msg = f"{self.name}: {', '.join(missing)} missing under {self.path}. Rerun with drop_old to rebuild."
            raise ValueError(msg)
        log.info(f"{self.name}: reusing {self.index_type} index under {self.path} ({manifest.get('count')} vectors)")

    @contextmanager
    def init(self):
        self._lock = threading.Lock()
        if self._index is None and self._built():
            self._load_index()
        try:
            yield
        finally:
            self._close_writers()
            self._index = None
            self._id_map = None
            self._lock = None

    def _close_writers(self) -> None:
        if self._writers is not None:
            for f in self._writers:
                f.close()
            self._writers = None

    def need_normalize_cosine(self) -> bool:
        # The library has no cosine metric: cosine runs as IP on unit vectors.
        return True

    def prepare_filter(self, filters: Filter):
        if filters.type != FilterOp.NonFilter:
            msg = f"{self.name} does not support filtered search ({filters.type})"
            raise ValueError(msg)

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        tenant_labels_data: list[str] | None = None,
        **kwargs,
    ) -> tuple[int, Exception | None]:
        if self._built():
            msg = (
                f"{self.name} builds its index once, in optimize; vectors inserted after the build "
                "are not supported (static performance cases only)"
            )
            return 0, NonRetryableInsertError(msg)
        try:
            vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
            ids = np.asarray(metadata, dtype=np.int64)
        except ValueError as e:
            return 0, NonRetryableInsertError(f"{self.name}: batch is not a float matrix: {e}")
        if vectors.ndim != 2 or vectors.shape != (len(ids), self.dim):
            msg = f"{self.name}: expected {len(ids)} vectors of dim {self.dim}, got shape {vectors.shape}"
            return 0, NonRetryableInsertError(msg)
        try:
            with self._lock:
                if self._writers is None:
                    self._writers = (
                        self._file(self.vectors_file).open("ab"),
                        self._file(self.ids_file).open("ab"),
                    )
                vectors_out, ids_out = self._writers
                vectors_out.write(vectors.tobytes())
                ids_out.write(ids.tobytes())
        except Exception as e:
            # A failed write may have appended part of a batch; retrying would duplicate it.
            log.warning(f"{self.name}: failed to buffer {len(metadata)} vectors: {e}")
            return 0, NonRetryableInsertError(str(e))
        return len(ids), None

    def optimize(self, data_size: int | None = None):
        self._close_writers()
        if self._built():
            log.info(f"{self.name}: {self.index_type} index already built under {self.path}")
            return

        if not all(self._file(name).exists() for name in self.buffer_files):
            msg = f"{self.name}: no load buffer under {self.path}; load vectors before optimize"
            raise RuntimeError(msg)
        ids = np.fromfile(self._file(self.ids_file), dtype=np.int64)
        n = len(ids)
        vectors_bytes = self._file(self.vectors_file).stat().st_size
        if n == 0 or vectors_bytes != n * self.dim * 4:
            msg = f"{self.name}: load buffer holds {n} ids but {vectors_bytes} vector bytes (dim {self.dim})"
            raise RuntimeError(msg)
        if len(np.unique(ids)) != n:
            msg = f"{self.name}: load buffer holds duplicate ids"
            raise RuntimeError(msg)
        vectors = np.memmap(self._file(self.vectors_file), dtype=np.float32, mode="r", shape=(n, self.dim))

        build_threads = self.case_config.build_threads or None
        log.info(
            f"{self.name}: building {self.index_type} over {n} vectors, {self.index_param}, "
            f"build_threads={build_threads or 'auto'}"
        )
        start = time.perf_counter()
        index, point_ids = self.case_config.build(self.dim, vectors, self.index_param, build_threads)
        build_seconds = time.perf_counter() - start
        del vectors  # Windows refuses to delete the buffer file while it is memory-mapped.

        # Library point IDs index id_map; each maps to the dataset ID of its row.
        id_map = np.empty(n, dtype=np.int64)
        id_map[point_ids] = ids
        index.save(str(self._file(self.index_file)))
        np.save(self._file(self.id_map_file), id_map)
        index_bytes = self._file(self.index_file).stat().st_size
        manifest = {
            "version": MANIFEST_VERSION,
            "index_type": self.index_type,
            **self._build_identity(),
            "count": n,
            # The library resolves "auto" itself (CPUs available, capped by OMP_NUM_THREADS).
            "build_threads": build_threads or "auto",
            "build_seconds": round(build_seconds, 3),
            "index_bytes": index_bytes,
        }
        # Written last: its presence marks a complete build.
        self._file(self.manifest_file).write_text(json.dumps(manifest, indent=2))
        for name in self.buffer_files:
            self._file(name).unlink(missing_ok=True)
        log.info(
            f"{self.name}: built {self.index_type} in {build_seconds:.1f}s; "
            f"index file {index_bytes / 2**20:.1f} MiB, loaded once per search process"
        )

    def _require_index(self) -> Any:
        if self._index is None:
            msg = f"{self.name}: no built {self.index_type} index under {self.path}; run the load stage first"
            raise RuntimeError(msg)
        return self._index

    def _ids(self, row: np.ndarray) -> list[int]:
        # Unfilled slots are uint32 max in rabitqlib 0.8 and -1 in 0.9; both fall outside id_map.
        return self._id_map[row[(row >= 0) & (row < len(self._id_map))]].tolist()

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        payload_profile: PayloadProfile = PayloadProfile.IDS_ONLY,
        tenant: str | None = None,
    ) -> list[int]:
        index = self._require_index()
        # array.array converts a list of floats to float32 faster than np.asarray,
        # which shows at sub-millisecond latencies.
        point_ids, _ = index.search(
            np.frombuffer(array.array("f", query), dtype=np.float32).reshape(1, -1),
            k,
            *self.case_config.search_args(k),
            # One thread per query: concurrency comes from the runner's processes.
            num_threads=1,
        )
        return self._ids(point_ids[0])

    def search_embeddings(
        self,
        queries: list[list[float]],
        k: int = 100,
        payload_profile: PayloadProfile = PayloadProfile.IDS_ONLY,
        tenant: str | None = None,
    ) -> list[list[int]]:
        index = self._require_index()
        point_ids, _ = index.search(
            np.asarray(queries, dtype=np.float32), k, *self.case_config.search_args(k), num_threads=1
        )
        return [self._ids(row) for row in point_ids]
