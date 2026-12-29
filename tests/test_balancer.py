"""
tests/test_balancer.py — Load balancing strategy tests.
"""
from __future__ import annotations

import random
from collections import Counter
from types import SimpleNamespace

import pytest

from zernode.balancer import LoadBalancer, BalancingStrategy
from zernode.exceptions import WorkerNotFound


def make_workers(*specs) -> list:
    """Create simple worker objects from (id, active_tasks, avg_latency) tuples."""
    return [
        SimpleNamespace(worker_id=wid, active_tasks=tasks, avg_latency=lat)
        for wid, tasks, lat in specs
    ]


class TestRoundRobin:
    def test_cycles_through_all_workers(self):
        lb = LoadBalancer(BalancingStrategy.ROUND_ROBIN)
        ws = make_workers(("a", 0, 0.1), ("b", 0, 0.1), ("c", 0, 0.1))
        chosen = [lb.select(ws) for _ in range(9)]
        # each worker should appear exactly 3 times
        counts = Counter(chosen)
        assert counts["a"] == 3
        assert counts["b"] == 3
        assert counts["c"] == 3

    def test_single_worker_always_chosen(self):
        lb = LoadBalancer(BalancingStrategy.ROUND_ROBIN)
        ws = make_workers(("only", 0, 0.0))
        for _ in range(5):
            assert lb.select(ws) == "only"

    def test_counter_persists_across_calls(self):
        lb = LoadBalancer(BalancingStrategy.ROUND_ROBIN)
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0))
        assert lb.select(ws) == "a"
        assert lb.select(ws) == "b"
        assert lb.select(ws) == "a"   # wraps around


class TestRandom:
    def test_all_workers_eventually_chosen(self):
        random.seed(42)
        lb = LoadBalancer(BalancingStrategy.RANDOM)
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0), ("c", 0, 0.0))
        chosen = {lb.select(ws) for _ in range(100)}
        assert chosen == {"a", "b", "c"}

    def test_single_worker(self):
        lb = LoadBalancer(BalancingStrategy.RANDOM)
        ws = make_workers(("only", 0, 0.0))
        assert lb.select(ws) == "only"


class TestLeastConnections:
    def test_picks_least_loaded(self):
        lb = LoadBalancer(BalancingStrategy.LEAST_CONNECTIONS)
        ws = make_workers(("a", 10, 0.0), ("b", 2, 0.0), ("c", 7, 0.0))
        assert lb.select(ws) == "b"

    def test_tie_broken_deterministically(self):
        lb = LoadBalancer(BalancingStrategy.LEAST_CONNECTIONS)
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0))
        # min() picks the first in case of tie
        assert lb.select(ws) == "a"

    def test_zero_tasks_preferred(self):
        lb = LoadBalancer(BalancingStrategy.LEAST_CONNECTIONS)
        ws = make_workers(("a", 5, 0.0), ("b", 0, 0.0), ("c", 3, 0.0))
        assert lb.select(ws) == "b"


class TestFastest:
    def test_picks_lowest_latency(self):
        lb = LoadBalancer(BalancingStrategy.FASTEST)
        ws = make_workers(("a", 0, 0.5), ("b", 0, 0.1), ("c", 0, 0.9))
        assert lb.select(ws) == "b"

    def test_zero_latency_wins(self):
        lb = LoadBalancer(BalancingStrategy.FASTEST)
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.1))
        assert lb.select(ws) == "a"

    def test_none_latency_treated_as_inf(self):
        lb = LoadBalancer(BalancingStrategy.FASTEST)
        ws = make_workers(("a", 0, None), ("b", 0, 0.01))
        # None → float("inf") in the key function
        assert lb.select(ws) == "b"


class TestWeighted:
    def test_zero_weight_never_chosen(self):
        random.seed(0)
        lb = LoadBalancer(BalancingStrategy.WEIGHTED, weights={"a": 10.0, "b": 0.0})
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0))
        chosen = {lb.select(ws) for _ in range(50)}
        assert "b" not in chosen

    def test_equal_weights_similar_distribution(self):
        random.seed(7)
        lb = LoadBalancer(BalancingStrategy.WEIGHTED, weights={"a": 1.0, "b": 1.0})
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0))
        counts = Counter(lb.select(ws) for _ in range(200))
        # both should be chosen roughly equally (within ±30 %)
        assert abs(counts["a"] - counts["b"]) < 100

    def test_missing_weight_defaults_to_1(self):
        lb = LoadBalancer(BalancingStrategy.WEIGHTED)
        ws = make_workers(("a", 0, 0.0))
        assert lb.select(ws) == "a"

    def test_set_and_remove_weight(self):
        lb = LoadBalancer(BalancingStrategy.WEIGHTED)
        lb.set_weight("w1", 5.0)
        assert lb._weights["w1"] == 5.0
        lb.remove_weight("w1")
        assert "w1" not in lb._weights

    def test_zero_total_weight_falls_back_to_random(self):
        lb = LoadBalancer(BalancingStrategy.WEIGHTED, weights={"a": 0.0, "b": 0.0})
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0))
        assert lb.select(ws) in ("a", "b")

    def test_weighted_rounding_fallback_returns_last(self, monkeypatch):
        monkeypatch.setattr(random, "uniform", lambda a, b: b + 1.0)
        lb = LoadBalancer(BalancingStrategy.WEIGHTED, weights={"a": 1.0, "b": 1.0})
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0))
        assert lb.select(ws) == "b"

    def test_reputation_rounding_fallback_returns_last(self, monkeypatch):
        monkeypatch.setattr(random, "uniform", lambda a, b: b + 1.0)
        lb = LoadBalancer(BalancingStrategy.REPUTATION, score_fn=lambda wid: 1.0)
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0))
        assert lb.select(ws) == "b"


class TestReputation:
    def test_higher_score_wins_most(self):
        random.seed(42)
        scores = {"good": 0.9, "bad": 0.1}
        lb = LoadBalancer(BalancingStrategy.REPUTATION, score_fn=scores.get)
        ws = make_workers(("good", 0, 0.0), ("bad", 0, 0.0))
        counts = Counter(lb.select(ws) for _ in range(200))
        # "good" should win significantly more
        assert counts["good"] > counts["bad"] * 3

    def test_no_score_fn_falls_back_to_random(self):
        lb = LoadBalancer(BalancingStrategy.REPUTATION, score_fn=None)
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0))
        # should not raise
        lb.select(ws)


class TestIPHash:
    def test_same_client_always_same_worker(self):
        lb = LoadBalancer(BalancingStrategy.IP_HASH)
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0), ("c", 0, 0.0))
        for _ in range(10):
            assert lb.select(ws, client_id="192.168.1.1") == lb.select(ws, client_id="192.168.1.1")

    def test_different_clients_may_get_different_workers(self):
        lb = LoadBalancer(BalancingStrategy.IP_HASH)
        ws = make_workers(("a", 0, 0.0), ("b", 0, 0.0), ("c", 0, 0.0))
        chosen = {lb.select(ws, client_id=f"10.0.0.{i}") for i in range(20)}
        # with 20 clients and 3 workers, should see at least 2 different workers
        assert len(chosen) >= 2


class TestEdgeCases:
    def test_empty_workers_raises(self):
        lb = LoadBalancer(BalancingStrategy.ROUND_ROBIN)
        with pytest.raises(WorkerNotFound):
            lb.select([])

    def test_override_strategy_per_call(self):
        lb = LoadBalancer(BalancingStrategy.ROUND_ROBIN)
        ws = make_workers(("fast", 0, 0.01), ("slow", 0, 0.99))
        # override to FASTEST for this call
        assert lb.select(ws, strategy=BalancingStrategy.FASTEST) == "fast"

    def test_unknown_strategy_raises(self):
        lb = LoadBalancer.__new__(LoadBalancer)
        lb.strategy = "nonexistent"
        lb._score_fn = None
        lb._weights = {}
        lb._rr_index = 0
        ws = make_workers(("a", 0, 0.0))
        with pytest.raises(ValueError, match="Unknown"):
            lb.select(ws)

