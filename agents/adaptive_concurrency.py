from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

from agent_ahd.core.attempt_ledger import AttemptLedger


ADAPTIVE_CONCURRENCY_POLICY_VERSION = "codex_queue_adaptive_concurrency_v1"
CAPACITY_ERROR_MARKERS = (
    "selected model is at capacity",
    "servers are currently overloaded",
    "server is currently overloaded",
)


def is_capacity_failure(value: object) -> bool:
    text = str(value).lower()
    return any(marker in text for marker in CAPACITY_ERROR_MARKERS)


@dataclass(frozen=True)
class AdaptiveConcurrencyPolicy:
    initial_concurrency: int
    minimum_concurrency: int
    maximum_concurrency: int
    cooldown_seconds: float
    successes_before_increase: int
    policy_version: str = ADAPTIVE_CONCURRENCY_POLICY_VERSION

    def __post_init__(self) -> None:
        values = (
            self.initial_concurrency,
            self.minimum_concurrency,
            self.maximum_concurrency,
            self.successes_before_increase,
        )
        if any(type(value) is not int or value <= 0 for value in values):
            raise ValueError("adaptive concurrency counts must be positive integers")
        if not self.minimum_concurrency <= self.initial_concurrency <= self.maximum_concurrency:
            raise ValueError("initial concurrency must be within the frozen bounds")
        if (
            not isinstance(self.cooldown_seconds, (int, float))
            or isinstance(self.cooldown_seconds, bool)
            or not math.isfinite(self.cooldown_seconds)
            or self.cooldown_seconds <= 0
        ):
            raise ValueError("adaptive concurrency cooldown must be positive")
        if self.policy_version != ADAPTIVE_CONCURRENCY_POLICY_VERSION:
            raise ValueError("unknown adaptive concurrency policy version")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "AdaptiveConcurrencyPolicy":
        if not isinstance(value, dict):
            raise ValueError("adaptive concurrency policy must be an object")
        return cls(**value)


class AdaptiveConcurrencyController:
    def __init__(self, run_dir: str | Path, policy: AdaptiveConcurrencyPolicy) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.policy = policy
        self.ledger = AttemptLedger(self.run_dir)
        events = [
            record["payload"]
            for record in self.ledger.records()
            if record["event_type"] == "dispatcher_concurrency_observed"
        ]
        if events:
            if any(event["policy"] != policy.to_dict() for event in events):
                raise RuntimeError("dispatcher concurrency policy changed during the run")
            latest = events[-1]
            self.current_concurrency = int(latest["current_concurrency"])
            self.success_streak = int(latest["success_streak"])
            self.cooldown_until_epoch_sec = float(latest["cooldown_until_epoch_sec"])
        else:
            self.current_concurrency = policy.initial_concurrency
            self.success_streak = 0
            self.cooldown_until_epoch_sec = 0.0
            self._record(
                action="initialized",
                previous_concurrency=self.current_concurrency,
                successful_attempts=0,
                capacity_request_ids=(),
            )

    def admission_limit(self, now_epoch_sec: float) -> int:
        if now_epoch_sec < self.cooldown_until_epoch_sec:
            return 0
        return self.current_concurrency

    def cooldown_remaining(self, now_epoch_sec: float) -> float:
        return max(self.cooldown_until_epoch_sec - now_epoch_sec, 0.0)

    def observe_batch(
        self,
        *,
        successful_attempts: int,
        capacity_request_ids: tuple[str, ...],
        observed_at_epoch_sec: float,
    ) -> None:
        if type(successful_attempts) is not int or successful_attempts < 0:
            raise ValueError("successful_attempts must be a non-negative integer")
        if any(not isinstance(item, str) or not item for item in capacity_request_ids):
            raise ValueError("capacity request ids must be non-empty strings")
        previous = self.current_concurrency
        if capacity_request_ids:
            self.current_concurrency = max(
                self.policy.minimum_concurrency,
                self.current_concurrency // 2,
            )
            self.success_streak = 0
            self.cooldown_until_epoch_sec = (
                observed_at_epoch_sec + self.policy.cooldown_seconds
            )
            action = "capacity_decrease"
        else:
            self.cooldown_until_epoch_sec = 0.0
            self.success_streak += successful_attempts
            action = "success_observed"
            if (
                self.current_concurrency < self.policy.maximum_concurrency
                and self.success_streak >= self.policy.successes_before_increase
            ):
                self.current_concurrency += 1
                self.success_streak = 0
                action = "success_increase"
        self._record(
            action=action,
            previous_concurrency=previous,
            successful_attempts=successful_attempts,
            capacity_request_ids=capacity_request_ids,
        )

    def _record(
        self,
        *,
        action: str,
        previous_concurrency: int,
        successful_attempts: int,
        capacity_request_ids: tuple[str, ...],
    ) -> None:
        self.ledger.record_dispatcher_concurrency(
            {
                "policy": self.policy.to_dict(),
                "action": action,
                "previous_concurrency": previous_concurrency,
                "current_concurrency": self.current_concurrency,
                "success_streak": self.success_streak,
                "cooldown_until_epoch_sec": self.cooldown_until_epoch_sec,
                "successful_attempts": successful_attempts,
                "capacity_request_ids": list(capacity_request_ids),
            }
        )
