"""
统一的 OpenAI 上游调用限流与重试模块。
目标：在服务端把请求串行化，降低 429 和瞬时拥塞。
"""

from __future__ import annotations

import random
import socket
import threading
import time
import urllib.error
from typing import Callable, TypeVar


T = TypeVar("T")


class OpenAIRateLimiter:
    """串行限流 + 重试退避。"""

    def __init__(
        self,
        min_interval_sec: float = 0.8,
        max_retries: int = 3,
        retry_wait_sec: float = 1.0,
        retry_backoff: float = 2.0,
        jitter_sec: float = 0.2,
    ) -> None:
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.max_retries = max(0, int(max_retries))
        self.retry_wait_sec = max(0.0, float(retry_wait_sec))
        self.retry_backoff = max(1.0, float(retry_backoff))
        self.jitter_sec = max(0.0, float(jitter_sec))

        self._lock = threading.Lock()
        self._next_allowed_time = 0.0

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, urllib.error.HTTPError):
            return int(exc.code) in {429, 500, 502, 503, 504}

        if isinstance(exc, urllib.error.URLError):
            reason = exc.reason
            if isinstance(reason, (TimeoutError, socket.timeout, ConnectionRefusedError, OSError)):
                return True
            return True

        if isinstance(exc, (TimeoutError, socket.timeout, ConnectionRefusedError, OSError)):
            return True

        return False

    def call(self, fn: Callable[[], T], tag: str = "openai_call") -> T:
        attempts = self.max_retries + 1
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                with self._lock:
                    now = time.time()
                    wait_sec = self._next_allowed_time - now
                    if wait_sec > 0:
                        time.sleep(wait_sec)

                    result = fn()
                    self._next_allowed_time = time.time() + self.min_interval_sec
                    return result

            except Exception as exc:
                last_exc = exc
                retryable = self._is_retryable(exc)
                if (attempt >= attempts) or (not retryable):
                    raise RuntimeError(f"{tag} failed after attempt={attempt}: {exc}") from exc

                sleep_sec = self.retry_wait_sec * (self.retry_backoff ** (attempt - 1))
                sleep_sec += random.uniform(0.0, self.jitter_sec)
                time.sleep(sleep_sec)

        if last_exc is not None:
            raise RuntimeError(f"{tag} failed: {last_exc}") from last_exc
        raise RuntimeError(f"{tag} failed unexpectedly")