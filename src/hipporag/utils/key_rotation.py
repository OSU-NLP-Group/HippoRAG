import itertools
import threading
import time
from typing import Callable, List, TypeVar

from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from .logging_utils import get_logger

logger = get_logger(__name__)

T = TypeVar("T")
C = TypeVar("C")

# Errors worth retrying on another key; anything else (bad request, auth) is raised at once.
_ROTATE_ON = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)


def parse_api_keys(value: str) -> List[str]:
    """Split an env value like ``"k1,k2,k3"`` into keys; one key stays a one-item list."""
    return [key.strip() for key in value.split(",") if key.strip()]


class KeyRotator:
    """Round-robins requests over one client per API key and moves to the next key on rate limits.

    With a single client it calls straight through, so the SDK's own retries apply unchanged.
    With several clients the SDK retries should be off (``max_retries=0``); this class retries
    instead: it tries every key once per round and sleeps between rounds.
    """

    def __init__(self, clients: List[C], max_rounds: int, max_sleep: float = 60.0) -> None:
        if not clients:
            raise ValueError("KeyRotator needs at least one client.")
        self.clients = clients
        self.max_rounds = max(1, max_rounds)
        self.max_sleep = max_sleep
        self._counter = itertools.count()
        self._lock = threading.Lock()

    def call(self, fn: Callable[[C], T]) -> T:
        if len(self.clients) == 1:
            return fn(self.clients[0])
        with self._lock:
            start = next(self._counter)
        n = len(self.clients)
        for round_index in range(self.max_rounds):
            for offset in range(n):
                index = (start + offset) % n
                try:
                    return fn(self.clients[index])
                except _ROTATE_ON as error:
                    last_error = error
                    logger.warning(f"API key #{index + 1}/{n} failed ({type(error).__name__}); trying next key.")
            if round_index + 1 < self.max_rounds:
                delay = min(2 ** round_index * 5, self.max_sleep)
                logger.warning(f"All {n} API keys failed; sleeping {delay:.0f}s before round {round_index + 2}/{self.max_rounds}.")
                time.sleep(delay)
        raise last_error

    def close(self) -> None:
        for client in self.clients:
            client.close()
