import time

import pytest

from src.ingestion.rate_limit import MAX_RETRIES, with_retry


def test_with_retry_returns_result_on_success():
    calls = []

    @with_retry(sleep_fn=lambda _: None)
    def fn():
        calls.append(1)
        return "ok"

    assert fn() == "ok"
    assert len(calls) == 1


def test_with_retry_retries_transient_failures_then_succeeds():
    attempts = {"n": 0}

    @with_retry(sleep_fn=lambda _: None)
    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("transient")
        return "recovered"

    assert flaky() == "recovered"
    assert attempts["n"] == 3


def test_with_retry_gives_up_after_max_retries():
    attempts = {"n": 0}

    @with_retry(sleep_fn=lambda _: None)
    def always_fails():
        attempts["n"] += 1
        raise ConnectionError("permanent")

    with pytest.raises(ConnectionError):
        always_fails()
    assert attempts["n"] == MAX_RETRIES


def test_with_retry_backoff_grows_exponentially():
    sleeps = []

    @with_retry(sleep_fn=lambda s: sleeps.append(s))
    def always_fails():
        raise ValueError("nope")

    with pytest.raises(ValueError):
        always_fails()

    assert sleeps == [2.0, 4.0, 8.0, 16.0, 32.0]


def test_throttle_enforces_minimum_interval_between_calls():
    from src.ingestion.rate_limit import MIN_INTERVAL_SECONDS, throttle

    start = time.monotonic()
    throttle()
    throttle()
    elapsed = time.monotonic() - start
    assert elapsed >= MIN_INTERVAL_SECONDS
