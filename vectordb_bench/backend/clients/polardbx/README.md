# PolarDB-X Client Adapter for VectorDBBench

VectorDBBench adapter for PolarDB-X, supporting both **PolarDB-X Standard Edition (DN)** and **PolarDB-X Enterprise Edition (CN + DN)** with automatic deployment detection.

## Features

- **Standard (DN) & Enterprise (CN) auto-detection**: inspects `SELECT VERSION()` to adapt automatically. Standard DN nodes enforce shared-cache checks, session DDL tuning, and `dbms_vidx` apply/preload barriers; Enterprise CN nodes skip DN-only settings, support distributed `--partitions`, and fall back gracefully if an older CN parser omits `EF_CONSTRUCTION`.
- **Distance metrics**: `L2` (`euclidean`), `COSINE` (`cosine`), and `IP` / `DP` (`inner_product`, requires DN or CN release supporting `VEC_DISTANCE_INNER_PRODUCT`).
- **Filtering**: unfiltered search, ID range filters (`WHERE id >= %s`), and label equality filters (`WHERE labels = %s`).
- **Dual index build modes**:
  - `--post-load-index` (default for Performance cases): bulk-load vectors first, then run `ALTER TABLE ... ADD VECTOR INDEX` during `optimize`.
  - `--create-index-before-load` (default for Capacity and Streaming cases): build the HNSW index inline at table creation.
- **Table-scoped cleanup**: `drop_old=True` drops only the target table, never the database or instance-wide caches. `drop_old=False` reuses the existing table without implicitly creating a new one.
- **Reliable concurrent writes**: stable-ID upserts (`ON DUPLICATE KEY UPDATE`), `_binary` little-endian float32 parameters, and per-worker pooled connections.
- **Optimize phase guarantees**: runs `ANALYZE TABLE` on all editions; on Standard DN nodes, also drains asynchronous index apply via `dbms_vidx.wait_for_apply`, verifies full-graph cache budget via `dbms_vidx.preload_check`, and optionally preloads the graph cache (`--preload`).

## Quick start

Install the adapter dependency:

```bash
python -m pip install 'vectordb-bench[polardbx]'
```

Run a benchmark via CLI:

```bash
vectordbbench polardbxhnsw \
  --case-type Performance768D1M \
  --username root \
  --password "" \
  --host 127.0.0.1 \
  --port 3001 \
  --database vectordbbench \
  --m 16 \
  --ef-construction 200 \
  --ef-search 64 \
  --insert-workers 4 \
  --post-load-index
```

## CLI options

| Option | Type | Required | Description |
|:---|:---|:---:|:---|
| `--username` | str | No | Database user; default: `root` |
| `--password` | str | No | Database password; default: empty |
| `--host` | str | No | Host address; default: `127.0.0.1` |
| `--port` | int | No | Port; default: `3001` |
| `--database` | str | No | Database name; default: `vectordbbench` |
| `--unix-socket` | str | No | Unix socket path; overrides host/port when set |
| `--ssl/--no-ssl` | bool | No | Enable or disable TLS; default: `--no-ssl` |
| `--m` | int | No | HNSW `M` parameter; default: `16`, range: `[3, 127]` |
| `--ef-construction` | int | No | HNSW `ef_construction`; default: `200`, range: `[5, 1000]` |
| `--ef-search` | int | No | HNSW `ef_search` set per session; default: `64`, range: `[1, 10000]` |
| `--insert-workers` | int | No | Concurrent insert threads; default: `1`, range: `[1, 64]` (`--load-concurrency` falls back to 1 because `mysql.connector` is not thread-safe) |
| `--post-load-index/--create-index-before-load` | bool | No | Create index after loading or inline before loading (defaults to post-load for Performance and inline for Capacity/Streaming) |
| `--hnsw-cache-size` | int | No | Shared graph cache size in bytes; fixed default: `3221225472` (3 GiB); larger existing pools are not shrunk |
| `--ddl-threads` | int | No | SESSION `vidx_ddl_threads` (DN only); range: `[1, 64]`; uses the DN setting when omitted |
| `--ddl-buffer-size` | int | No | SESSION `vidx_hnsw_ddl_buffer_size` in bytes (DN only); defaults to the DN's effective shared graph cache limit when omitted |
| `--partitions` | int | No | Number of `HASH(id)` partitions on Enterprise CN nodes; range: `[1, 4096]` (ignored on Standard DN) |
| `--wait-timeout` | int | No | Total timeout in seconds for `dbms_vidx.wait_for_apply`; default: `600` |
| `--preload/--no-preload` | bool | No | Explicitly preload the graph cache via `dbms_vidx.preload` during optimize; default: disabled |

## Table schema

For standard vector cases (`with_scalar_labels=False`):

```sql
CREATE TABLE vec_collection (
  id BIGINT PRIMARY KEY,
  v VECTOR(768) NOT NULL
) ENGINE=InnoDB
```

For label-filter cases (`with_scalar_labels=True`):

```sql
CREATE TABLE vec_collection (
  id BIGINT PRIMARY KEY,
  v VECTOR(768) NOT NULL,
  labels VARCHAR(64) DEFAULT NULL,
  KEY idx_labels (labels)
) ENGINE=InnoDB
```

## Privileges and cache behavior

- `dbms_vidx.wait_for_apply`, `dbms_vidx.preload_check`, and `dbms_vidx.preload` require only `SELECT` on the target table.
- Enabling `vidx_disabled=OFF` or growing `vidx_hnsw_cache_size` requires `SYSTEM_VARIABLES_ADMIN` or `SUPER`. `SET GLOBAL` is skipped if `vidx` is already enabled and the existing pool limit is already at least `--hnsw-cache-size`.
- Insufficient graph cache capacity detected by `dbms_vidx.preload_check` raises an error rather than resizing automatically; increase `--hnsw-cache-size` for larger datasets.

## Testing

```bash
# Offline unit tests
pytest tests/test_polardbx.py

# Real DN integration tests (against an isolated DN)
POLARDBX_TEST_SOCKET=/path/to/mysqld.sock pytest tests/test_polardbx_integration.py -m integration
```
