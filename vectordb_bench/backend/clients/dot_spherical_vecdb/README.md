# DOT Spherical VecDB Client for VectorDBBench

Pure-CPU zero-dependency C++17 client integrating **DOT Spherical VecDB v2.4.0** into [zilliztech/VectorDBBench](https://github.com/zilliztech/VectorDBBench) (`COSINE` and `IP/MIPS` metrics, single-query search, batch search, native 64-bit external IDs, and zero-copy `mmap=True` multi-process worker reloads).

## Installation

Install the v2.4.0 Python wheel directly from source (compiles the native C++17 ARM64 NEON, x86_64 AVX2, or portable shared library automatically via `setup.py` with runtime CPUID/HWCAP dispatch):

```bash
pip install "git+https://github.com/Nondual-Observer/dot-spherical-vecdb.git@v2.4.0"
```

Alternatively, clone and build manually:

```bash
git clone --branch v2.4.0 https://github.com/Nondual-Observer/dot-spherical-vecdb.git /opt/dot-spherical-vecdb
cd /opt/dot-spherical-vecdb && make
export PYTHONPATH="/opt/dot-spherical-vecdb:${PYTHONPATH}"
```

## Example Usage

```bash
vectordbbench dotsphericalvecdb \
  --case-type Performance1536D500K \
  --mode hnsw \
  --M 16 \
  --ef-search 128 \
  --e8-residual \
  --rerank-k 128 \
  --task-label dot_v240 \
  --db-label hnsw_paley4_e8
```

## Technical Reference and License Notice

- Technical report & reproducibility archive (Zenodo DOI): `10.5281/zenodo.25258596`
- Upstream repository: https://github.com/Nondual-Observer/dot-spherical-vecdb

The VectorDBBench adapter files in this directory are contributed under VectorDBBench's repository license. The optional external dependency `dot-spherical-vecdb` is released under the **DOT Spherical VecDB Non-Commercial Research License v1.0** (`LICENSE`). **No patent license is granted for commercial use.** Covered by Russian Patent Application No. 2026138011 (priority date December 6, 2026).
