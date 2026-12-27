import concurrent
import contextlib
import logging
import multiprocessing as mp
import random
import time
import traceback
from collections.abc import Iterable
from multiprocessing.queues import Queue

import numpy as np
from hdrh.histogram import HdrHistogram

from vectordb_bench.backend.filter import Filter, non_filter
from vectordb_bench.backend.payload import PayloadProfile
from vectordb_bench.backend.workload import WorkloadKind

from ... import config
from ...models import ConcurrencySlotTimeoutError
from ..clients import api

log = logging.getLogger(__name__)

# HDR Histogram constants
HDR_HISTOGRAM_MIN_US = 1
HDR_HISTOGRAM_MAX_US = 60_000_000  # 60 seconds
HDR_HISTOGRAM_SIGNIFICANT_DIGITS = 3  # ±0.1% accuracy
US_TO_SECONDS = 1_000_000


class MultiProcessingSearchRunner:
    """multiprocessing search runner

    Args:
        k(int): search topk, default to 100
        concurrency(Iterable): concurrencies, default [1, 5, 10, 15, 20, 25, 30, 35]
        duration(int): duration for each concurency, default to 30s
    """

    def __init__(
        self,
        db: api.VectorDB,
        test_data: list[list[float]],
        k: int = config.K_DEFAULT,
        filters: Filter = non_filter,
        concurrencies: Iterable[int] = config.NUM_CONCURRENCY,
        duration: int = config.CONCURRENCY_DURATION,
        concurrency_timeout: int = config.CONCURRENCY_TIMEOUT,
        payload_profile: PayloadProfile = PayloadProfile.IDS_ONLY,
        tenant_labels: list[str] | None = None,
        workload_kind: WorkloadKind = WorkloadKind.VECTOR,
        nq: int = 1,
    ):
        self.db = db
        if nq < 1:
            raise ValueError("nq must be positive")
        if nq > 1 and (workload_kind != WorkloadKind.VECTOR or not db.supports_batch_search):
            raise NotImplementedError("nq > 1 requires a backend with batch vector search support")
        self.nq = nq
        self.k = k
        self.filters = filters
        self.workload_kind = workload_kind
        self.payload_profile = payload_profile
        self.tenant_labels = tenant_labels or []
        if self.workload_kind == WorkloadKind.FULL_TEXT:
            self._search_func = self.db.search_documents
        elif self.workload_kind == WorkloadKind.VECTOR:
            self._search_func = self._search_embedding
        else:
            msg = f"Unsupported search workload: {workload_kind}"
            raise NotImplementedError(msg)
        if self.workload_kind == WorkloadKind.VECTOR and not self.db.supports_payload_profile(self.payload_profile):
            msg = f"{self.db.name} does not support payload_profile={self.payload_profile.value}"
            raise NotImplementedError(msg)
        if self.workload_kind == WorkloadKind.FULL_TEXT and not self.db.supports_document_payload_profile(
            self.payload_profile
        ):
            msg = f"{self.db.name} does not support document payload_profile={self.payload_profile.value}"
            raise NotImplementedError(msg)
        self.concurrencies = concurrencies
        self.duration = duration
        self.concurrency_timeout = concurrency_timeout

        self.test_data = test_data
        log.debug(f"test dataset columns: {len(test_data)}")

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_search_func", None)
        return state

    def __setstate__(self, state: dict):
        self.__dict__.update(state)
        if self.workload_kind == WorkloadKind.FULL_TEXT:
            self._search_func = self.db.search_documents
        elif self.workload_kind == WorkloadKind.VECTOR:
            self._search_func = self._search_embedding
        else:
            msg = f"Unsupported search workload: {self.workload_kind}"
            raise NotImplementedError(msg)

    def _search_embedding(
        self, emb: list[float] | list[list[float]], tenant: str | None = None
    ) -> list[int] | list[list[int]]:
        search = self.db.search_embedding if self.nq == 1 else self.db.search_embeddings
        if tenant is None:
            if self.payload_profile == PayloadProfile.IDS_ONLY:
                return search(emb, self.k)
            return search(emb, self.k, payload_profile=self.payload_profile)
        if self.payload_profile == PayloadProfile.IDS_ONLY:
            return search(emb, self.k, tenant=tenant)
        return search(emb, self.k, payload_profile=self.payload_profile, tenant=tenant)

    def _search_once(self, query: list[float] | list[list[float]] | str, tenant_rng: random.Random | None = None):
        if self.workload_kind == WorkloadKind.FULL_TEXT:
            if self.payload_profile == PayloadProfile.IDS_ONLY:
                return self._search_func(query, self.k)
            return self._search_func(query, self.k, payload_profile=self.payload_profile)
        tenant = (
            self.tenant_labels[tenant_rng.randrange(len(self.tenant_labels))]
            if tenant_rng is not None and self.tenant_labels
            else None
        )
        results = self._search_func(query, tenant=tenant)
        if self.nq > 1 and len(results) != len(query):
            raise RuntimeError("Batch search must return one result list per query")
        return results

    def _query_at(self, test_data: list, idx: int):
        if self.nq == 1:
            return test_data[idx]
        # Wrap around to keep every throughput request at exactly nq vectors.
        return [test_data[(idx + offset) % len(test_data)] for offset in range(self.nq)]

    def search(
        self,
        test_data: list[list[float]],
        q: mp.Queue,
        cond: mp.Condition,
    ) -> tuple[int, float, list[float]]:
        count, total_dur, latencies, _ = self._search_with_finish_time(test_data, q, cond)
        return count, total_dur, latencies

    @staticmethod
    def _wait_for_start(q: mp.Queue, cond: mp.Condition) -> None:
        # Once the last worker signals readiness, the coordinator can notify immediately.
        # Hold the condition until wait() registers this worker and releases the lock.
        with cond:
            q.put(1)
            cond.wait()

    def _search_with_finish_time(
        self,
        test_data: list[list[float]],
        q: mp.Queue,
        cond: mp.Condition,
    ) -> tuple[int, float, list[float], float]:
        self._wait_for_start(q, cond)

        # NOTE: Zvec allows multiple read-only opens, or one read-write open.
        # Use prepare_filter to switch to read-only mode.
        with contextlib.suppress(Exception):
            self.db.prepare_filter(self.filters)

        with self.db.init():
            self.db.prepare_filter(self.filters)
            num, idx = len(test_data), random.randint(0, len(test_data) - 1)
            tenant_rng = random.Random(mp.current_process().pid or 0)

            start_time = time.perf_counter()
            count = 0
            latencies = []
            while time.perf_counter() < start_time + self.duration:
                s = time.perf_counter()
                try:
                    self._search_once(self._query_at(test_data, idx), tenant_rng=tenant_rng)
                    count += self.nq
                    latencies.append(time.perf_counter() - s)
                except Exception as e:
                    log.warning(f"VectorDB search_embedding error: {e}")

                # loop through the test data
                idx = (idx + self.nq) % num

                if count % 500 == 0:
                    log.debug(
                        f"({mp.current_process().name:16}) "
                        f"search_count: {count}, latest_latency={time.perf_counter()-s}"
                    )

            finished_at = time.perf_counter()

        total_dur = round(time.perf_counter() - start_time, 4)
        log.info(
            f"{mp.current_process().name:16} search {self.duration}s: "
            f"actual_dur={total_dur}s, count={count}, qps in this process: {round(count / total_dur, 4):3}"
        )

        return (count, total_dur, latencies, finished_at)

    @staticmethod
    def get_mp_context():
        mp_start_method = "spawn"
        log.debug(f"MultiProcessingSearchRunner get multiprocessing start method: {mp_start_method}")
        return mp.get_context(mp_start_method)

    def _run_all_concurrencies_mem_efficient(self):
        max_qps = 0
        conc_num_list = []
        conc_qps_list = []
        conc_latency_p99_list = []
        conc_latency_p95_list = []
        conc_latency_avg_list = []
        conc_latency_p50_list = []
        try:
            for conc in self.concurrencies:
                with mp.Manager() as m:
                    q, cond = m.Queue(), m.Condition()
                    with concurrent.futures.ProcessPoolExecutor(
                        mp_context=self.get_mp_context(),
                        max_workers=conc,
                    ) as executor:
                        log.info(f"Start search {self.duration}s in concurrency {conc}, filters: {self.filters}")
                        future_iter = [
                            executor.submit(self._search_with_finish_time, self.test_data, q, cond) for i in range(conc)
                        ]
                        # Sync all processes
                        self._wait_for_queue_fill(q, size=conc)

                        with cond:
                            cond.notify_all()
                            log.info(f"Syncing all process and start concurrency search, concurrency={conc}")

                        start = time.perf_counter()
                        all_count = sum([r.result()[0] for r in future_iter])
                        # The workers stop their clocks before returning their results.
                        finished_at = max(r.result()[3] for r in future_iter)
                        cost = finished_at - start
                        latencies = sum([r.result()[2] for r in future_iter], start=[])
                        latency_p99, latency_p95, latency_p50, latency_avg = self._latency_summary(latencies)
                        result_processing_dur = time.perf_counter() - finished_at

                        qps = round(all_count / cost, 4)
                        conc_num_list.append(conc)
                        conc_qps_list.append(qps)
                        conc_latency_p99_list.append(latency_p99)
                        conc_latency_p95_list.append(latency_p95)
                        conc_latency_avg_list.append(latency_avg)
                        conc_latency_p50_list.append(latency_p50)
                        log.info(f"End search in concurrency {conc}: dur={cost}s, total_count={all_count}, qps={qps}")
                        log.info(f"Result processing in concurrency {conc}: dur={result_processing_dur}s")

                if qps > max_qps:
                    max_qps = qps
                    log.info(f"Update largest qps with concurrency {conc}: current max_qps={max_qps}")
        except Exception as e:
            log.warning(
                f"Fail to search, concurrencies: {self.concurrencies}, max_qps before failure={max_qps}, reason={e}"
            )
            traceback.print_exc()

            # No results available, raise exception
            if max_qps == 0.0:
                raise e from None

        finally:
            self.stop()

        return (
            max_qps,
            conc_num_list,
            conc_qps_list,
            conc_latency_p99_list,
            conc_latency_p95_list,
            conc_latency_avg_list,
            conc_latency_p50_list,
        )

    def _wait_for_queue_fill(self, q: Queue, size: int):
        wait_t = 0
        while q.qsize() < size:
            sleep_t = size if size < 10 else 10
            wait_t += sleep_t
            if wait_t > self.concurrency_timeout > 0:
                raise ConcurrencySlotTimeoutError
            time.sleep(sleep_t)

    def run(self) -> float:
        """
        Returns:
            float: largest qps
        """
        return self._run_all_concurrencies_mem_efficient()

    def stop(self) -> None:
        pass

    @staticmethod
    def _latency_summary(latencies: list[float]) -> tuple[float, float, float, float]:
        if not latencies:
            return 0, 0, 0, 0
        return (
            float(np.percentile(latencies, 99)),
            float(np.percentile(latencies, 95)),
            float(np.percentile(latencies, 50)),
            float(np.mean(latencies)),
        )

    def _aggregate_latency_stats(self, res: list) -> tuple[float, float, float, float]:
        """Aggregate latency stats from worker processes.

        Returns:
            tuple: (p99, p95, p50, avg) latencies in seconds
        """
        latency_stats_list = [r[2] for r in res if r[2] and r[2].get("count", 0) > 0]

        if not latency_stats_list:
            return 0, 0, 0, 0

        total_query_count = sum(stats["count"] for stats in latency_stats_list)

        if total_query_count == 0:
            return 0, 0, 0, 0

        # Use max for conservative percentile estimate
        latency_p99 = max(stats["p99"] for stats in latency_stats_list)
        latency_p95 = max(stats["p95"] for stats in latency_stats_list)
        latency_p50 = max(stats["p50"] for stats in latency_stats_list)

        # Weighted average
        latency_avg = sum(stats["avg"] * stats["count"] for stats in latency_stats_list) / total_query_count

        return latency_p99, latency_p95, latency_p50, latency_avg

    def run_by_dur(self, duration: int) -> tuple[float, float]:
        """
        Returns:
            float: largest qps
            float: failed rate
        """
        return self._run_by_dur(duration)

    def _run_by_dur(self, duration: int) -> tuple[float, float, list, list, list, list, list, list]:
        """
        Returns:
            float: largest qps
            float: failed rate
            list: concurrency numbers
            list: qps values at each concurrency
            list: p99 latencies at each concurrency
            list: p95 latencies at each concurrency
            list: avg latencies at each concurrency
            list: p50 latencies at each concurrency
        """
        max_qps = 0
        conc_num_list = []
        conc_qps_list = []
        conc_latency_p99_list = []
        conc_latency_p95_list = []
        conc_latency_avg_list = []
        conc_latency_p50_list = []
        try:
            for conc in self.concurrencies:
                with mp.Manager() as m:
                    q, cond = m.Queue(), m.Condition()
                    with concurrent.futures.ProcessPoolExecutor(
                        mp_context=self.get_mp_context(),
                        max_workers=conc,
                    ) as executor:
                        log.info(f"Start search_by_dur {duration}s in concurrency {conc}, filters: {self.filters}")
                        future_iter = [
                            executor.submit(self.search_by_dur, duration, self.test_data, q, cond) for i in range(conc)
                        ]
                        # Sync all processes
                        while q.qsize() < conc:
                            sleep_t = conc if conc < 10 else 10
                            time.sleep(sleep_t)

                        with cond:
                            cond.notify_all()
                            log.info(f"Syncing all process and start concurrency search, concurrency={conc}")

                        start = time.perf_counter()
                        res = [r.result() for r in future_iter]
                        all_success_count = sum([r[0] for r in res])
                        all_failed_count = sum([r[1] for r in res])
                        total_count = all_failed_count + all_success_count
                        failed_rate = all_failed_count / total_count if total_count > 0 else 0
                        cost = time.perf_counter() - start

                        qps = round(all_success_count / cost, 4)

                        latency_p99, latency_p95, latency_p50, latency_avg = self._aggregate_latency_stats(res)

                        conc_num_list.append(conc)
                        conc_qps_list.append(qps)
                        conc_latency_p99_list.append(latency_p99)
                        conc_latency_p95_list.append(latency_p95)
                        conc_latency_avg_list.append(latency_avg)
                        conc_latency_p50_list.append(latency_p50)

                        log.info(
                            f"End search in concurrency {conc}: dur={cost}s, failed_rate={failed_rate}, "
                            f"all_success_count={all_success_count}, all_failed_count={all_failed_count}, qps={qps}, "
                            f"p99={latency_p99:.4f}s, p95={latency_p95:.4f}s, "
                            f"p50={latency_p50:.4f}s, avg={latency_avg:.4f}s",
                        )
                if qps > max_qps:
                    max_qps = qps
                    log.info(f"Update largest qps with concurrency {conc}: current max_qps={max_qps}")
        except Exception as e:
            log.warning(
                f"Fail to search all concurrencies: {self.concurrencies}, max_qps before failure={max_qps}, reason={e}",
            )
            traceback.print_exc()

            # No results available, raise exception
            if max_qps == 0.0:
                raise e from None

        finally:
            self.stop()

        return (
            max_qps,
            failed_rate,
            conc_num_list,
            conc_qps_list,
            conc_latency_p99_list,
            conc_latency_p95_list,
            conc_latency_avg_list,
            conc_latency_p50_list,
        )

    def search_by_dur(
        self, dur: int, test_data: list[list[float]], q: mp.Queue, cond: mp.Condition
    ) -> tuple[int, int, dict]:
        """
        Returns:
            int: successful query vectors count (requests for full-text search)
            int: failed query vectors count (requests for full-text search)
            dict: latency statistics with p99, p95, p50, avg, count (computed via HDR Histogram)
        """
        self._wait_for_start(q, cond)

        with self.db.init():
            self.db.prepare_filter(self.filters)
            num, idx = len(test_data), random.randint(0, len(test_data) - 1)

            # Memory-efficient latency tracking
            histogram = HdrHistogram(HDR_HISTOGRAM_MIN_US, HDR_HISTOGRAM_MAX_US, HDR_HISTOGRAM_SIGNIFICANT_DIGITS)

            start_time = time.perf_counter()
            success_count = 0
            failed_cnt = 0
            while time.perf_counter() < start_time + dur:
                s = time.perf_counter()
                try:
                    self._search_once(self._query_at(test_data, idx))
                    success_count += self.nq
                    latency_us = int((time.perf_counter() - s) * US_TO_SECONDS)
                    histogram.record_value(max(HDR_HISTOGRAM_MIN_US, min(latency_us, HDR_HISTOGRAM_MAX_US)))
                except Exception as e:
                    failed_cnt += self.nq
                    # reduce log
                    if failed_cnt <= 3 * self.nq:
                        log.warning(f"VectorDB search_embedding error: {e}")
                    else:
                        log.debug(f"VectorDB search_embedding error: {e}")

                # loop through the test data
                idx = (idx + self.nq) % num

                if success_count % 500 == 0:
                    log.debug(
                        f"({mp.current_process().name:16}) search_count: {success_count}",
                    )

        total_dur = round(time.perf_counter() - start_time, 4)
        log.debug(
            f"{mp.current_process().name:16} search {self.duration}s: "
            f"actual_dur={total_dur}s, count={success_count}, failed_cnt={failed_cnt}, "
            f"qps (successful) in this process: {round(success_count / total_dur, 4):3}",
        )

        # Pre-computed stats to avoid large data transfer
        latency_stats = {
            "p99": histogram.get_value_at_percentile(99) / US_TO_SECONDS,
            "p95": histogram.get_value_at_percentile(95) / US_TO_SECONDS,
            "p50": histogram.get_value_at_percentile(50) / US_TO_SECONDS,
            "avg": histogram.get_mean_value() / US_TO_SECONDS,
            "count": histogram.get_total_count(),
        }

        return success_count, failed_cnt, latency_stats
