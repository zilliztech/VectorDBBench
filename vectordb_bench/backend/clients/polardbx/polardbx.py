import concurrent.futures
import logging
import math
import queue
import re
import time
from contextlib import contextmanager
from copy import copy

import mysql.connector as mysql
import numpy as np

from ..api import Filter, FilterOp, VectorDB
from .config import (
    CACHE_PAGE_BYTES,
    PolarDBXConfigDict,
    PolarDBXHNSWConfig,
)

log = logging.getLogger(__name__)

DEFAULT_READ_TIMEOUT_SECONDS = 21600
MAX_LABEL_LENGTH = 64
ER_DUP_KEYNAME = 1061
ER_PARSE_ERROR = 1064
ER_NO_SUCH_TABLE = 1146
ER_SPECIFIC_ACCESS_DENIED_ERROR = 1227
ER_TDDL_PARSER = 4500
ER_TDDL_SERVER = 4700
CURRENT_PRELOAD_COLUMNS = frozenset({"Index_name", "Total_nodes", "Estimated_bytes", "Apply_result"})


def _mysql_errno(error: Exception) -> int | None:
    return getattr(error, "errno", None)


def _is_dup_keyname_error(error: Exception) -> bool:
    errno = _mysql_errno(error)
    if errno == ER_DUP_KEYNAME:
        return True
    msg = str(error)
    return errno == ER_TDDL_SERVER and ("Duplicate key name" in msg or "TDDL-4664" in msg)


def _is_ef_construction_unsupported_error(error: Exception) -> bool:
    return _mysql_errno(error) in {ER_PARSE_ERROR, ER_TDDL_PARSER} and "ef_construction" in str(error).lower()


def _as_text(value: object) -> str:
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace")
    return str(value)


def _quote_identifier(name: str) -> str:
    if not isinstance(name, str) or not name or len(name) > 64 or "\x00" in name:
        raise ValueError("Database and table names must contain 1 to 64 characters without NUL")
    return "`" + name.replace("`", "``") + "`"


class PolarDBX(VectorDB):
    supported_filter_types: list[FilterOp] = [
        FilterOp.NonFilter,
        FilterOp.NumGE,
        FilterOp.StrEqual,
    ]
    # mysql.connector connections cannot be shared concurrently across threads.
    # Each worker initializes its own connection.
    thread_safe: bool = False

    def __init__(
        self,
        dim: int,
        db_config: PolarDBXConfigDict,
        db_case_config: PolarDBXHNSWConfig,
        collection_name: str = "vec_collection",
        drop_old: bool = False,
        with_scalar_labels: bool = False,
        **kwargs,
    ):
        self.name = "PolarDBX"
        self.db_config = db_config
        self.case_config = db_case_config
        self.table_name = collection_name
        self.dim = dim
        self.with_scalar_labels = with_scalar_labels
        self._filter_id: int | None = None
        self._filter_label: str | None = None
        self.table_sql = f"{_quote_identifier(db_config['database'])}.{_quote_identifier(collection_name)}"
        self.conn = None
        self.cursor = None
        self._is_cn: bool | None = None
        self._insert_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._insert_conn_pool: queue.SimpleQueue | None = None

        if drop_old:
            try:
                self.conn, self.cursor = self._create_connection()
                self._detect_deployment_mode()
                self.cursor.execute(f"CREATE DATABASE IF NOT EXISTS {_quote_identifier(db_config['database'])}")
                effective_pool_limit = self._prepare_instance()
                self._drop_table()
                self._create_db_table(dim, effective_pool_limit=effective_pool_limit)
            finally:
                self._disconnect()

    def __getstate__(self):
        """Exclude live connections, pools and executors when spawned across processes."""
        state = self.__dict__.copy()
        state["conn"] = None
        state["cursor"] = None
        state["_insert_executor"] = None
        state["_insert_conn_pool"] = None
        return state

    def copy_for_thread(self):
        """Return an isolated per-thread copy with single-connection writes for streaming runners."""
        db_copy = copy(self)
        db_copy.conn = None
        db_copy.cursor = None
        db_copy._insert_executor = None
        db_copy._insert_conn_pool = None
        db_copy.case_config = self.case_config.model_copy(update={"insert_workers": 1})
        return db_copy

    @staticmethod
    def _close_conn_pair(conn: object, cursor: object) -> None:
        try:
            if cursor is not None:
                cursor.close()
        finally:
            if conn is not None:
                conn.close()

    def _create_connection(self):
        connect_kwargs = {
            "user": self.db_config["user"],
            "password": self.db_config["password"],
            "buffered": True,
            "ssl_disabled": self.db_config.get("ssl_disabled", True),
            "connection_timeout": 10,
            "read_timeout": DEFAULT_READ_TIMEOUT_SECONDS,
        }
        if self.db_config.get("unix_socket"):
            connect_kwargs["unix_socket"] = self.db_config["unix_socket"]
        else:
            connect_kwargs["host"] = self.db_config["host"]
            connect_kwargs["port"] = self.db_config["port"]

        conn = mysql.connect(**connect_kwargs)
        try:
            conn.autocommit = True
            return conn, conn.cursor()
        except Exception:
            conn.close()
            raise

    def _detect_deployment_mode(self) -> bool:
        """Detect whether the target endpoint is a PolarDB-X Enterprise CN or Standard DN."""
        if self._is_cn is not None:
            return self._is_cn
        assert self.cursor is not None
        self.cursor.execute("SELECT VERSION()")
        row = self.cursor.fetchone()
        version = _as_text(row[0]) if row else ""
        self._is_cn = "tddl" in version.lower()
        log.info(f"{self.name} detected {'enterprise CN' if self._is_cn else 'standard DN'} node: {version}")
        return self._is_cn

    def _drain_cursor(self) -> None:
        if self.cursor is None:
            return
        if self.cursor.description:
            self.cursor.fetchall()
        while self.cursor.nextset():
            if self.cursor.description:
                self.cursor.fetchall()

    def _drop_table(self) -> None:
        log.info(f"{self.name} drop table: {self.table_sql}")
        self.cursor.execute(f"DROP TABLE IF EXISTS {self.table_sql}")

    def _create_db_table(self, dim: int, effective_pool_limit: int | None = None) -> None:
        is_cn = self._detect_deployment_mode()
        partition_clause = ""
        if self.case_config.partitions is not None:
            if is_cn:
                partition_clause = f" PARTITION BY HASH(id) PARTITIONS {self.case_config.partitions}"
            else:
                log.warning(f"{self.name}: --partitions is only supported on enterprise CN nodes; ignoring on DN")

        if self.with_scalar_labels:
            create_sql = f"""
              CREATE TABLE {self.table_sql} (
                id BIGINT PRIMARY KEY,
                v VECTOR({dim}) NOT NULL,
                labels VARCHAR({MAX_LABEL_LENGTH}) DEFAULT NULL,
                KEY idx_labels (labels)
              ) ENGINE=InnoDB{partition_clause}
            """
        else:
            create_sql = f"""
              CREATE TABLE {self.table_sql} (
                id BIGINT PRIMARY KEY,
                v VECTOR({dim}) NOT NULL
              ) ENGINE=InnoDB{partition_clause}
            """
        log.info(f"{self.name} create table: {self.table_name}")
        self.cursor.execute(create_sql)

        if not self.case_config.post_load_index:
            self._create_vector_index(effective_pool_limit=effective_pool_limit)

    @contextmanager
    def init(self):
        self.conn, self.cursor = self._create_connection()
        self._insert_conn_pool = queue.SimpleQueue()

        try:
            is_cn = self._detect_deployment_mode()
            search_param = self.case_config.search_param()
            self.cursor.execute("SET SESSION vidx_hnsw_ef_search = %s", (search_param["ef_search"],))
            if not is_cn:
                self.cursor.execute("SET SESSION vidx_hnsw_filtered_ann = %s", ("ON",))
            metric = search_param["metric_type"]

            # Stable-ID upserts allow whole-batch retries after partial shard commits.
            if self.with_scalar_labels:
                self.insert_sql = (
                    f"INSERT INTO {self.table_sql} (id, v, labels) VALUES (%s, _binary %s, %s) "
                    "ON DUPLICATE KEY UPDATE v=VALUES(v), labels=VALUES(labels)"
                )
            else:
                self.insert_sql = (
                    f"INSERT INTO {self.table_sql} (id, v) VALUES (%s, _binary %s) "
                    "ON DUPLICATE KEY UPDATE v=VALUES(v)"
                )

            order_sql = f"ORDER BY vec_distance_{metric}(v, _binary %s) LIMIT %s"
            self.select_sql = f"SELECT id FROM {self.table_sql} {order_sql}"
            self.select_sql_int_filter = f"SELECT id FROM {self.table_sql} WHERE id >= %s {order_sql}"
            self.select_sql_label_filter = f"SELECT id FROM {self.table_sql} WHERE labels = %s {order_sql}"
            yield
        finally:
            self._disconnect()

    def optimize(self, data_size: int | None = None) -> None:
        assert self.conn is not None
        assert self.cursor is not None

        is_cn = self._detect_deployment_mode()
        if self.case_config.post_load_index:
            self._create_vector_index()

        if not is_cn:
            start = time.monotonic()
            self._wait_index_catchup(data_size)
            log.info(f"{self.name} CATCHUP_ELAPSED_S={time.monotonic() - start:.1f}")
            self._verify_cache_budget()

        self.cursor.execute(f"ANALYZE TABLE {self.table_sql}")
        analyze_rows = self.cursor.fetchall()
        if any(_as_text(row[-2]).lower() == "error" for row in analyze_rows):
            msg = f"ANALYZE TABLE failed: {analyze_rows}"
            raise RuntimeError(msg)

        if self.case_config.preload:
            if is_cn:
                log.warning(f"{self.name}: enterprise CN does not support dbms_vidx.preload; skipping preload")
            else:
                rows = self._call_proc_rows(
                    "CALL dbms_vidx.preload(%s, %s, %s, %s)",
                    (self.db_config["database"], self.table_name, "v", self.case_config.wait_timeout),
                )
                if not rows or any(_as_text(row.get("Apply_result")) != "OK" for row in rows):
                    msg = f"PolarDBX preload failed: {rows}"
                    raise RuntimeError(msg)
                log.info(f"{self.name} preload results: {rows}")
                if any(row.get("Truncated") for row in rows):
                    log.warning("PolarDBX preload truncated: shared cache capacity is insufficient for a full preload")

    @staticmethod
    def vector_to_bytes(v: list[float] | np.ndarray) -> bytes:
        return np.asarray(v, dtype="<f4").tobytes()

    def _get_insert_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._insert_executor is None:
            self._insert_executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.case_config.insert_workers)
        return self._insert_executor

    def _insert_batch(self, batch_data: list[tuple]) -> None:
        """Commit one shard on a dedicated worker connection, reusing pooled connections within init()."""
        pool = self._insert_conn_pool
        if pool is not None:
            try:
                conn, cursor = pool.get_nowait()
            except queue.Empty:
                conn, cursor = self._create_connection()
            try:
                cursor.executemany(self.insert_sql, batch_data)
            except Exception:
                self._close_conn_pair(conn, cursor)
                raise
            else:
                pool.put((conn, cursor))
            return

        conn, cursor = self._create_connection()
        try:
            cursor.executemany(self.insert_sql, batch_data)
        finally:
            self._close_conn_pair(conn, cursor)

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        **kwargs,
    ) -> tuple[int, Exception | None]:
        assert self.conn is not None
        assert self.cursor is not None

        try:
            rows = self._prepare_insert_rows(embeddings, metadata, labels_data)
            total = len(rows)
            if not total:
                return 0, None
            workers = min(self.case_config.insert_workers, total)
            if workers == 1:
                self.cursor.executemany(self.insert_sql, rows)
            else:
                batch_size = math.ceil(total / workers)
                executor = self._get_insert_executor()
                futures = [
                    executor.submit(self._insert_batch, rows[i : i + batch_size]) for i in range(0, total, batch_size)
                ]
                concurrent.futures.wait(futures)
                for future in futures:
                    future.result()
        except Exception as e:
            log.warning(f"Failed to insert data into {self.table_name}, error: {e}")
            return 0, e
        else:
            return total, None

    def prepare_filter(self, filters: Filter):
        self._filter_id = None
        self._filter_label = None

        if filters.type == FilterOp.NonFilter:
            pass
        elif filters.type == FilterOp.NumGE:
            self._filter_id = filters.int_value
        elif filters.type == FilterOp.StrEqual:
            self._filter_label = filters.label_value
        else:
            msg = f"Unsupported filter type for PolarDBX: {filters.type}"
            raise ValueError(msg)

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        timeout: int | None = None,
        **kwargs,
    ) -> list[int]:
        assert self.conn is not None
        assert self.cursor is not None

        try:
            vec_bytes = self.vector_to_bytes(query)

            if self._filter_label is not None:
                self.cursor.execute(
                    self.select_sql_label_filter,
                    (self._filter_label, vec_bytes, k),
                )
            elif self._filter_id is not None:
                self.cursor.execute(
                    self.select_sql_int_filter,
                    (self._filter_id, vec_bytes, k),
                )
            else:
                self.cursor.execute(self.select_sql, (vec_bytes, k))

            return [row[0] for row in self.cursor.fetchall()]
        except mysql.Error:
            log.exception("Failed to execute search query")
            raise

    def _has_vector_index(self) -> bool:
        try:
            self.cursor.execute(f"SHOW CREATE TABLE {self.table_sql}")
        except mysql.Error as error:
            if _mysql_errno(error) == ER_NO_SUCH_TABLE:
                return False
            raise
        row = self.cursor.fetchone()
        if not row or len(row) < 2 or not row[1]:
            return False
        create_table = _as_text(row[1])
        return bool(re.search(r'\bVECTOR\s+(?:KEY|INDEX)\s+(?:`v`|"v"|\bv\b)', create_table, re.IGNORECASE))

    def _create_vector_index(self, effective_pool_limit: int | None = None) -> None:
        """Create the HNSW vector index using session-only DDL settings.

        An existing index is not created again. On standard DN nodes, omitting
        `ddl_buffer_size` defaults the session buffer to the effective shared
        graph cache limit. On enterprise CN nodes, DN-only session settings are
        skipped and older CN releases fall back cleanly if `EF_CONSTRUCTION` is
        not yet accepted by the DDL parser.
        """
        assert self.cursor is not None

        if self._has_vector_index():
            log.info(f"{self.name} vector index v already exists, skip ALTER")
            return

        is_cn = self._detect_deployment_mode()
        if not is_cn:
            if effective_pool_limit is None:
                effective_pool_limit = self._prepare_instance()
            if self.case_config.ddl_threads is not None:
                self.cursor.execute("SET SESSION vidx_ddl_threads = %s", (self.case_config.ddl_threads,))
            ddl_buffer = (
                self.case_config.ddl_buffer_size
                if self.case_config.ddl_buffer_size is not None
                else effective_pool_limit
            )
            if ddl_buffer is not None:
                self.cursor.execute("SET SESSION vidx_hnsw_ddl_buffer_size = %s", (ddl_buffer,))
        elif self.case_config.ddl_threads is not None or self.case_config.ddl_buffer_size is not None:
            log.warning(
                f"{self.name}: --ddl-threads and --ddl-buffer-size are DN-only session settings; ignoring on CN"
            )

        params = self.case_config.index_param()
        metric = params["metric_type"].upper() if is_cn else params["metric_type"]
        base_options = f"DISTANCE={metric} M={params['M']}"
        full_options = f"{base_options} EF_CONSTRUCTION={params['ef_construction']}"
        log.info(f"{self.name} creating vector index: {full_options}")

        def _retry_cn_without_ef_construction() -> None:
            log.warning(f"{self.name}: CN did not accept EF_CONSTRUCTION in ALTER TABLE; retrying with {base_options}")
            try:
                self.cursor.execute(f"ALTER TABLE {self.table_sql} ADD VECTOR INDEX v(v) {base_options}")
                self._drain_cursor()
            except mysql.Error as retry_error:
                if _is_dup_keyname_error(retry_error):
                    log.warning(f"{self.name}: vector index v already exists, treated as created")
                    return
                raise

        try:
            self.cursor.execute(f"ALTER TABLE {self.table_sql} ADD VECTOR INDEX v(v) {full_options}")
            had_result_set = bool(self.cursor.description)
            self._drain_cursor()
        except mysql.Error as e:
            if _is_dup_keyname_error(e):
                log.warning(f"{self.name}: vector index v already exists, treated as created")
                return
            if is_cn and _is_ef_construction_unsupported_error(e):
                _retry_cn_without_ef_construction()
                return
            raise

        if is_cn and had_result_set and not self._has_vector_index():
            _retry_cn_without_ef_construction()

    def _call_proc_rows(self, sql: str, params: tuple | None = None) -> list[dict]:
        """Read the first procedure result by column name and drain remaining result sets."""
        self.cursor.execute(sql, params)
        names = [d[0] for d in self.cursor.description or []]
        rows = [dict(zip(names, r, strict=True)) for r in self.cursor.fetchall()] if names else []
        while self.cursor.nextset():
            if self.cursor.description:
                self.cursor.fetchall()
        return rows

    def _wait_index_catchup(self, data_size: int | None) -> None:
        """Drain the asynchronous apply queue within `wait_timeout`; every row must report OK."""
        log.info(f"{self.name} waiting for applied graph (expected rows={data_size})")
        deadline = time.monotonic() + self.case_config.wait_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                msg = f"PolarDBX apply did not finish within {self.case_config.wait_timeout}s"
                raise TimeoutError(msg)
            rows = self._call_proc_rows(
                "CALL dbms_vidx.wait_for_apply(%s, %s, %s, %s)",
                (self.db_config["database"], self.table_name, "v", min(60, math.ceil(remaining))),
            )
            results = [_as_text(r) if r is not None else None for r in (row.get("Apply_result") for row in rows)]
            if not results or any(result not in {"OK", "TIMEOUT"} for result in results):
                msg = f"PolarDBX wait_for_apply failed: {rows}"
                raise RuntimeError(msg)
            if all(result == "OK" for result in results):
                log.info(f"{self.name} apply barrier results: {rows}")
                return
            log.info(f"{self.name} apply still draining: {rows}")
            time.sleep(0.05)

    def _prepare_instance(self) -> int | None:
        """Enable vidx if disabled and, on DN nodes, grow the shared graph cache pool."""
        is_cn = self._detect_deployment_mode()
        self.cursor.execute("SELECT @@GLOBAL.vidx_disabled")
        if self.cursor.fetchone()[0]:
            try:
                self.cursor.execute("SET GLOBAL vidx_disabled = OFF")
            except mysql.Error as error:
                if _mysql_errno(error) != ER_SPECIFIC_ACCESS_DENIED_ERROR:
                    raise
                raise RuntimeError(
                    "Enable vidx_disabled=OFF with SYSTEM_VARIABLES_ADMIN or SUPER before loading"
                ) from error
            self.cursor.execute("SELECT @@GLOBAL.vidx_disabled")
            if self.cursor.fetchone()[0]:
                raise RuntimeError("vidx is still disabled after configuration")

        if is_cn:
            return None

        requested = self.case_config.hnsw_cache_size
        required = (requested + CACHE_PAGE_BYTES - 1) // CACHE_PAGE_BYTES * CACHE_PAGE_BYTES
        limit = self._cache_stat("Vidx_cache_pool_limit_bytes")
        if limit is None:
            raise RuntimeError("DN does not expose the required shared-cache status")
        if limit < required:
            try:
                self.cursor.execute("SET GLOBAL vidx_hnsw_cache_size = %s", (required,))
            except mysql.Error as error:
                if _mysql_errno(error) != ER_SPECIFIC_ACCESS_DENIED_ERROR:
                    raise
                raise RuntimeError(
                    "Increase vidx_hnsw_cache_size with SYSTEM_VARIABLES_ADMIN or SUPER before loading"
                ) from error
            limit = self._cache_stat("Vidx_cache_pool_limit_bytes")
        if limit is None or limit < required:
            raise RuntimeError("DN shared-cache resize did not apply the required limit")
        log.info(f"{self.name} cache: requested={required}, effective_pool_limit={limit}")
        return limit

    def _cache_stat(self, name: str) -> int | None:
        self.cursor.execute("SHOW GLOBAL STATUS LIKE %s", (name,))
        row = self.cursor.fetchone()
        if not row or len(row) != 2 or _as_text(row[0]).lower() != name.lower():
            return None
        value = int(row[1])
        if value < 0:
            raise RuntimeError("DN returned a negative shared-cache status")
        return value

    def _verify_cache_budget(self) -> None:
        """Verify that the DN's estimated graph footprint fits within the shared cache pool."""
        rows = self._call_proc_rows(
            "CALL dbms_vidx.preload_check(%s, %s, %s)",
            (self.db_config["database"], self.table_name, "v"),
        )
        columns = set(rows[0]) if rows else set()
        if not rows or not CURRENT_PRELOAD_COLUMNS.issubset(columns):
            raise RuntimeError("preload_check did not return a target vector index")

        estimated_bytes = 0
        index_names = []
        for row in rows:
            if _as_text(row.get("Apply_result")) != "SKIPPED" or not row.get("Index_name"):
                raise RuntimeError("Unsupported preload_check result format")
            raw = int(row["Estimated_bytes"])
            if raw < 0:
                raise RuntimeError("Invalid Estimated_bytes returned by preload_check")
            estimated_bytes += raw
            index_names.append(_as_text(row["Index_name"]))

        limit = self._cache_stat("Vidx_cache_pool_limit_bytes")
        assigned = self._cache_stat("Vidx_cache_pool_assigned_bytes")
        if limit is None or assigned is None:
            raise RuntimeError("DN does not expose the required shared-cache status")
        placeholders = ",".join(["%s"] * len(index_names))
        self.cursor.execute(
            "SELECT COALESCE(SUM(DATA_BYTES),0) FROM information_schema.VECTOR_INDEX_STATUS "
            f"WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s AND INDEX_NAME IN ({placeholders})",
            (self.db_config["database"], self.table_name, *index_names),
        )
        cached = int(self.cursor.fetchone()[0])
        reserved = max(0, assigned - cached)
        if estimated_bytes + reserved > limit:
            raise RuntimeError("Graph cache is insufficient; increase --hnsw-cache-size or free other cache occupancy")
        log.info(
            f"{self.name} graph cache: estimated_bytes={estimated_bytes}, "
            f"other_reserved={reserved}, effective_pool_limit={limit}"
        )

    def _prepare_insert_rows(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None,
    ) -> list[tuple]:
        """Validate the entire batch before shard commits to avoid partial writes from invalid input."""
        total = len(embeddings)
        if len(metadata) != total or (labels_data is not None and len(labels_data) != total):
            raise ValueError("Vector, ID and label batch lengths must match")
        if self.with_scalar_labels and labels_data is None:
            raise ValueError("Label data is required for label-filter cases")
        if not total:
            return []
        vectors = np.asarray(embeddings, dtype="<f4")
        if vectors.shape != (total, self.dim) or not np.isfinite(vectors).all():
            raise ValueError("Vectors must have the configured dimension and finite float32 components")
        if self.with_scalar_labels:
            if any(not isinstance(label, str) or len(label) > MAX_LABEL_LENGTH for label in labels_data):
                msg = f"Labels must be strings of at most {MAX_LABEL_LENGTH} characters"
                raise ValueError(msg)
            return [(int(metadata[i]), vectors[i].tobytes(), labels_data[i]) for i in range(total)]
        return [(int(metadata[i]), vectors[i].tobytes()) for i in range(total)]

    def _close_insert_resources(self) -> None:
        executor = self._insert_executor
        self._insert_executor = None
        if executor is not None:
            executor.shutdown(wait=True)

        pool = self._insert_conn_pool
        self._insert_conn_pool = None
        if pool is not None:
            while True:
                try:
                    conn, cursor = pool.get_nowait()
                except queue.Empty:
                    break
                try:
                    self._close_conn_pair(conn, cursor)
                except Exception:
                    log.debug("Failed to close pooled PolarDBX insert connection", exc_info=True)

    def _disconnect(self) -> None:
        try:
            self._close_insert_resources()
        finally:
            try:
                if self.cursor is not None:
                    self.cursor.close()
            finally:
                try:
                    if self.conn is not None:
                        self.conn.close()
                finally:
                    self.cursor = None
                    self.conn = None
