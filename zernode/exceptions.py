"""
zernode.exceptions — Custom exceptions for the zernode library.
"""


class ZernodeError(Exception):
    """Base exception for all zernode errors."""


class AuthenticationError(ZernodeError):
    """Raised when authentication fails (invalid/expired token)."""


class EncryptionError(ZernodeError):
    """Raised when AES-256 encryption/decryption fails."""


class StressTestFailed(ZernodeError):
    """Raised when a worker fails the pre-launch stress test."""

    def __init__(self, worker_id: str, score: float, threshold: float, details: dict):
        self.worker_id = worker_id
        self.score = score
        self.threshold = threshold
        self.details = details
        super().__init__(
            f"Worker '{worker_id}' failed stress test: score={score:.2f} < threshold={threshold:.2f}. "
            f"Details: {details}"
        )


class WorkerNotFound(ZernodeError):
    """Raised when no available worker can be found."""


class ProtocolError(ZernodeError):
    """Raised when an invalid protocol message is received."""


class ReputationError(ZernodeError):
    """Raised when a worker is suspended due to low reputation."""

    def __init__(self, worker_id: str, reputation: float):
        self.worker_id = worker_id
        self.reputation = reputation
        super().__init__(
            f"Worker '{worker_id}' is suspended due to low reputation: {reputation:.2f}"
        )


class ConnectionError(ZernodeError):
    """Raised on WebSocket connection problems."""


class TaskTimeout(ZernodeError):
    """Raised when a task exceeds the allowed execution time."""

    def __init__(self, task_id: str, timeout: float):
        self.task_id = task_id
        self.timeout = timeout
        super().__init__(f"Task '{task_id}' timed out after {timeout}s")

