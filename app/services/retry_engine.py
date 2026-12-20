"""Jittered exponential backoff retry engine separating transient vs permanent errors."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class RetryablePipelineError(Exception):
    """Transient error safe to retry with exponential backoff (timeouts, rate limits, IO blips)."""


class PermanentPipelineError(Exception):
    """Non-retryable error (corrupt video, unsupported format, invalid schema) routed directly to DLQ."""


def compute_backoff_delay(base_delay_sec: float, attempt: int, jitter_ratio: float = 0.5) -> float:
    """Calculate jittered exponential backoff delay in seconds for the failed attempt number."""
    exp_delay = base_delay_sec * (2 ** max(attempt - 1, 0))
    jitter = random.uniform(0.0, base_delay_sec * jitter_ratio)
    return round(exp_delay + jitter, 3)


def execute_with_backoff(
    fn: Callable[[int], T],
    max_retries: int = 3,
    base_delay_sec: float = 0.5,
    on_retry_callback: Callable[[int, float, Exception], None] | None = None,
) -> tuple[T, int]:
    """Execute ``fn(attempt)`` with jittered exponential backoff.

    Returns ``(result, retries_used)``.
    Raises ``PermanentPipelineError`` immediately without retrying.
    Re-raises ``RetryablePipelineError`` once ``max_retries`` attempts are exhausted.
    """
    attempt = 1
    while True:
        try:
            result = fn(attempt)
            return result, attempt - 1
        except PermanentPipelineError:
            raise
        except RetryablePipelineError as exc:
            if attempt > max_retries:
                raise
            delay_sec = compute_backoff_delay(base_delay_sec=base_delay_sec, attempt=attempt)
            if on_retry_callback is not None:
                on_retry_callback(attempt, delay_sec, exc)
            if delay_sec > 0:
                time.sleep(delay_sec)
            attempt += 1
