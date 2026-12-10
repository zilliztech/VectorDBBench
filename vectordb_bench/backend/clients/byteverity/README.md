# ByteVerity VectorDB v0.3 Client for VectorDBBench

This client integrates **ByteVerity VectorDB v0.3** (`Graph-RaBitQ4`, `Exact-SQ8`, `IVF-RaBitQ4`, `IVF-RaBitQ1`) over either the standalone `bv-vectordb-server` socket/TCP transport (recommended for `MultiProcessingSearchRunner`) or the direct C99 ABI (`libbv_vectordb.so`).

## Signed Evaluation Binaries (`x86-64-v3`, `ZMM=0`, `GLIBC <= 2.38`, Bare `ubuntu:24.04`)

```bash
REL="https://github.com/byteverity/byteverity-benchmarks/releases/download/vectordb-v0.3"
curl -fsSLO "$REL/byteverity-vectordb-v0.3-linux-x86_64.tar.gz"
curl -fsSLO "$REL/byteverity-vectordb-v0.3-linux-x86_64.tar.gz.sha256"
curl -fsSLO "$REL/byteverity-vectordb-v0.3-linux-x86_64.tar.gz.sig"
curl -fsSLO "$REL/BYTEVERITY_RELEASE_PUBKEY.pem"

sha256sum -c byteverity-vectordb-v0.3-linux-x86_64.tar.gz.sha256
openssl pkeyutl -verify -pubin -inkey BYTEVERITY_RELEASE_PUBKEY.pem \
  -rawin -in byteverity-vectordb-v0.3-linux-x86_64.tar.gz \
  -sigfile byteverity-vectordb-v0.3-linux-x86_64.tar.gz.sig

tar -xzf byteverity-vectordb-v0.3-linux-x86_64.tar.gz
./byteverity-vectordb-v0.3-linux-x86_64/bin/bv-vectordb-server --unix-socket /tmp/bv_vdb.sock &
vectordbbench ByteVerity --unix-socket /tmp/bv_vdb.sock --case-type Performance768D1M
```

## Licensing
- This Python client is MIT-licensed as part of VectorDBBench.
- Compiled evaluation binaries (`bv-vectordb-server`, `libbv_vectordb.so`) are free for public benchmarking & non-production evaluation (Schedule C) and personal non-commercial use (Schedule A) under the [ByteVerity Software & Evaluation Licence v1.0](https://byteverity.github.io/byteverity-benchmarks/license.html) (`mohit@byteverity.com`).
