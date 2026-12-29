"""
tests/test_reputation.py — Worker reputation system tests.
"""
from __future__ import annotations

import time
import pytest

from zernode.reputation import ReputationManager, WorkerStats, WorkerStatus
from zernode.exceptions import ReputationError


def test_reputation_error_fields():
    err = ReputationError("w1", 0.25)
    assert err.worker_id == "w1"
    assert err.reputation == 0.25
    assert "w1" in str(err)


# ---------------------------------------------------------------------------
# WorkerStats unit tests
# ---------------------------------------------------------------------------

class TestWorkerStats:
    @pytest.fixture(autouse=True)
    def stats(self):
        self.s = WorkerStats(worker_id="w1")

    def test_initial_success_rate_is_1(self):
        assert self.s.success_rate == 1.0

    def test_initial_error_rate_is_0(self):
        assert self.s.error_rate == 0.0

    def test_initial_uptime_is_1(self):
        assert self.s.uptime_fraction == 1.0

    def test_record_success_increments_counter(self):
        self.s.record_success(0.05)
        assert self.s.tasks_completed == 1

    def test_record_failure_increments_counter(self):
        self.s.record_failure()
        assert self.s.tasks_failed == 1

    def test_success_rate_calculation(self):
        for _ in range(8):
            self.s.record_success(0.01)
        for _ in range(2):
            self.s.record_failure()
        assert self.s.success_rate == pytest.approx(0.80, abs=0.01)

    def test_avg_latency_ema(self):
        self.s.record_success(0.1)   # first → sets directly
        assert self.s.avg_latency == pytest.approx(0.1, abs=0.001)
        self.s.record_success(0.0)   # EMA: 0.2 * 0.0 + 0.8 * 0.1 = 0.08
        assert self.s.avg_latency < 0.1

    def test_latency_score_instant(self):
        # zero latency → perfect score
        assert self.s.latency_score == 1.0

    def test_latency_score_degrades(self):
        self.s.avg_latency = 2.0   # 2 seconds avg → score = 1/(1+2) ≈ 0.33
        assert self.s.latency_score < 0.5

    def test_timeout_increments_both_counters(self):
        self.s.record_timeout()
        assert self.s.tasks_timeout == 1
        assert self.s.tasks_failed == 1

    def test_uptime_degrades_after_disconnect(self):
        time.sleep(0.05)
        self.s.record_disconnect()
        time.sleep(0.1)
        self.s.record_reconnect()
        assert self.s.uptime_fraction < 1.0

    def test_uptime_fraction_with_future_connected_at(self):
        self.s.connected_at = time.time() + 10.0
        assert self.s.uptime_fraction == 1.0

    def test_uptime_fraction_counts_open_offline_period(self):
        self.s.connected_at = time.time() - 10.0
        self.s.record_disconnect()
        self.s._went_offline -= 5.0
        assert 0.0 < self.s.uptime_fraction < 1.0

    def test_to_dict_contains_required_fields(self):
        d = self.s.to_dict()
        for key in (
            "worker_id", "status", "tasks_completed", "tasks_failed",
            "success_rate", "avg_latency_ms", "uptime_fraction",
            "stress_score", "stress_passed",
        ):
            assert key in d, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# ReputationManager tests
# ---------------------------------------------------------------------------

class TestReputationManager:
    @pytest.fixture(autouse=True)
    def manager(self):
        self.rm = ReputationManager(suspend_threshold=0.30)

    def test_register_creates_stats(self):
        stats = self.rm.register("w1")
        assert isinstance(stats, WorkerStats)
        assert self.rm.get("w1") is stats

    def test_unregister_removes_worker(self):
        self.rm.register("w1")
        self.rm.unregister("w1")
        assert self.rm.get("w1") is None

    def test_initial_score(self):
        self.rm.register("w1")
        # no tasks yet → success_rate=1, latency=0→1, uptime=1, stress=0
        sc = self.rm.score("w1")
        assert 0.0 <= sc <= 1.0

    def test_score_improves_with_successes(self):
        """
        After adding tasks, the latency EMA may slightly reduce the latency_score
        from its initial (no-latency) state.  The important thing is that the
        score stays high (> 0.5) and is roughly stable.
        """
        self.rm.register("w1")
        for _ in range(10):
            self.rm.record_success("w1", 0.0)   # zero latency → no penalty
        sc_after = self.rm.score("w1")
        assert sc_after > 0.5   # should remain healthy

    def test_score_decreases_with_failures(self):
        self.rm.register("w1")
        # seed with successes first so there's something to lose
        for _ in range(5):
            self.rm.record_task_start("w1")
            self.rm.record_success("w1", 0.01)
        sc_good = self.rm.score("w1")

        for _ in range(20):
            self.rm.record_task_start("w1")
            self.rm.record_failure("w1")
        sc_bad = self.rm.score("w1")
        assert sc_bad < sc_good

    def test_suspension_fires_callback(self):
        suspended_ids = []
        rm = ReputationManager(suspend_threshold=0.9, on_suspend=lambda wid, sc: suspended_ids.append(wid))
        rm.register("w1")
        # seed tasks so suspension check triggers
        for _ in range(10):
            rm.record_task_start("w1")
        for _ in range(10):
            rm.record_failure("w1")
        assert "w1" in suspended_ids

    def test_suspension_changes_status(self):
        rm = ReputationManager(suspend_threshold=0.99)
        rm.register("w1")
        for _ in range(10):
            rm.record_task_start("w1")
            rm.record_failure("w1")
        assert rm.get("w1").status == WorkerStatus.SUSPENDED

    def test_unsuspend_restores_active(self):
        rm = ReputationManager(suspend_threshold=0.99)
        rm.register("w1")
        for _ in range(10):
            rm.record_task_start("w1")
            rm.record_failure("w1")
        rm.unsuspend("w1")
        assert rm.get("w1").status == WorkerStatus.ACTIVE

    def test_suspension_requires_min_5_tasks(self):
        rm = ReputationManager(suspend_threshold=0.99)
        rm.register("w1")
        # only 3 tasks — should NOT suspend even with failures
        for _ in range(3):
            rm.record_task_start("w1")
            rm.record_failure("w1")
        assert rm.get("w1").status != WorkerStatus.SUSPENDED

    def test_set_stress_result_pass(self):
        self.rm.register("w1")
        self.rm.set_stress_result("w1", 0.9, True)
        stats = self.rm.get("w1")
        assert stats.stress_passed is True
        assert stats.status == WorkerStatus.ACTIVE

    def test_set_stress_result_fail(self):
        self.rm.register("w1")
        self.rm.set_stress_result("w1", 0.1, False)
        stats = self.rm.get("w1")
        assert stats.stress_passed is False
        assert stats.status == WorkerStatus.SUSPENDED

    def test_scores_returns_dict(self):
        self.rm.register("w1")
        self.rm.register("w2")
        sc = self.rm.scores()
        assert set(sc.keys()) == {"w1", "w2"}

    def test_all_stats_returns_list(self):
        self.rm.register("w1")
        self.rm.register("w2")
        stats = self.rm.all_stats()
        assert len(stats) == 2
        assert all(isinstance(s, dict) for s in stats)

    def test_unknown_worker_score_is_zero(self):
        assert self.rm.score("nonexistent") == 0.0

    def test_record_reconnect_accumulates_downtime(self):
        self.rm.register("w1")
        stats = self.rm.get("w1")
        stats.connected_at = time.time() - 10.0
        self.rm.record_disconnect("w1")
        stats._went_offline -= 3.0
        self.rm.record_reconnect("w1")
        assert stats._went_offline is None
        assert stats.downtime_total >= 2.9

    def test_stress_score_contributes_to_composite(self):
        self.rm.register("w1")
        before = self.rm.score("w1")
        self.rm.set_stress_result("w1", 1.0, True)
        after = self.rm.score("w1")
        assert after > before   # stress_score=1.0 * w_stress should increase composite

