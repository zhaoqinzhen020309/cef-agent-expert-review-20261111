from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from agent_ahd.agents.adaptive_concurrency import (
    AdaptiveConcurrencyController,
    AdaptiveConcurrencyPolicy,
    is_capacity_failure,
)


REQUIRED_REQUEST_FIELDS = {
    "request_id",
    "role",
    "model",
    "reasoning_effort",
    "system_prompt",
    "user_prompt",
}
QUEUE_TRANSACTION_VERSION = 1
TRANSACTION_REQUEST_FIELDS = {
    "transaction_version",
    "attempt_id",
    "created_at_epoch_sec",
    "deadline_epoch_sec",
}
OPTIONAL_REQUEST_FIELDS = {
    "output_schema",
    "logical_call_id",
    "attempt",
    *TRANSACTION_REQUEST_FIELDS,
}
TERMINAL_KINDS = ("response", "dispatch_error", "network_error", "orphan")
DEFAULT_CLAIM_LEASE_SECONDS = 30.0
DEFAULT_HEARTBEAT_INTERVAL = 5.0
NETWORK_ERROR_MARKERS = (
    "request timed out",
    "stream disconnected before completion",
    "error sending request for url",
    "selected model is at capacity",
)
_TRANSACTION_THREAD_LOCKS: dict[str, threading.Lock] = {}
_TRANSACTION_THREAD_LOCKS_GUARD = threading.Lock()


class NetworkUnavailable(RuntimeError):
    pass


class OrphanedAttempt(RuntimeError):
    pass


def load_request(path: Path) -> dict:
    request = json.loads(path.read_text(encoding="utf-8"))
    fields = set(request)
    if (
        not REQUIRED_REQUEST_FIELDS <= fields
        or fields - REQUIRED_REQUEST_FIELDS - OPTIONAL_REQUEST_FIELDS
    ):
        raise ValueError(f"invalid queue request fields: {sorted(request)}")
    if path.stem.split(".request", 1)[0] != request["request_id"]:
        raise ValueError("queue request id does not match its filename")
    if any(
        not isinstance(request[field], str) or not request[field]
        for field in REQUIRED_REQUEST_FIELDS
    ):
        raise ValueError("queue request fields must be non-empty strings")
    if request.get("output_schema") is not None and not isinstance(
        request["output_schema"], dict
    ):
        raise ValueError("output_schema must be an object or null")
    has_logical_call = "logical_call_id" in request
    has_attempt = "attempt" in request
    if has_logical_call != has_attempt:
        raise ValueError("logical_call_id and attempt must be provided together")
    if has_logical_call:
        if (
            not isinstance(request["logical_call_id"], str)
            or not request["logical_call_id"]
        ):
            raise ValueError("logical_call_id must be a non-empty string")
        if (
            not isinstance(request["attempt"], int)
            or isinstance(request["attempt"], bool)
            or request["attempt"] < 1
        ):
            raise ValueError("attempt must be a positive integer")
    transaction_version = request.get("transaction_version")
    if transaction_version is None:
        unexpected = TRANSACTION_REQUEST_FIELDS & fields
        if unexpected:
            raise ValueError(
                "legacy queue request has partial transaction fields: "
                f"{sorted(unexpected)}"
            )
        return request
    if transaction_version != QUEUE_TRANSACTION_VERSION:
        raise ValueError(
            f"unsupported queue transaction version: {transaction_version}"
        )
    missing = TRANSACTION_REQUEST_FIELDS - fields
    if missing:
        raise ValueError(f"transaction request is missing fields: {sorted(missing)}")
    if not has_logical_call:
        raise ValueError("transaction requests require logical_call_id and attempt")
    if request["attempt_id"] != request["request_id"]:
        raise ValueError("attempt_id must equal request_id")
    created_at = request["created_at_epoch_sec"]
    deadline = request["deadline_epoch_sec"]
    if (
        not isinstance(created_at, (int, float))
        or isinstance(created_at, bool)
        or not isinstance(deadline, (int, float))
        or isinstance(deadline, bool)
        or not math.isfinite(created_at)
        or not math.isfinite(deadline)
        or deadline <= created_at
    ):
        raise ValueError("transaction request deadline is invalid")
    return request


def parse_payload(raw_content: str) -> dict:
    try:
        payload = json.loads(raw_content.strip())
    except json.JSONDecodeError as exc:
        raise ValueError("Codex response must be one JSON object") from exc
    if not isinstance(payload, dict):
        raise ValueError("Codex response must be one JSON object")
    return payload


def parse_codex_usage(jsonl: str) -> dict:
    usage = {}
    for line in jsonl.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
            usage = dict(event["usage"])
    return usage


def is_network_failure(jsonl: str) -> bool:
    for line in jsonl.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != "turn.failed":
            continue
        error = event.get("error")
        if not isinstance(error, dict):
            continue
        message = str(error.get("message") or "").lower()
        if any(marker in message for marker in NETWORK_ERROR_MARKERS):
            return True
    return False


def _terminal_paths(request_path: Path) -> dict[str, Path]:
    request_id = request_path.name.removesuffix(".request.json")
    return {
        kind: request_path.with_name(f"{request_id}.{kind}.json")
        for kind in TERMINAL_KINDS
    }


def _existing_terminal_kinds(request_path: Path) -> list[str]:
    return [
        kind
        for kind, path in _terminal_paths(request_path).items()
        if path.is_file()
    ]


def _claim_path(request_path: Path) -> Path:
    request_id = request_path.name.removesuffix(".request.json")
    return request_path.with_name(f"{request_id}.claim.json")


@contextmanager
def _queue_transaction_lock(request_path: Path):
    key = str(request_path.resolve())
    with _TRANSACTION_THREAD_LOCKS_GUARD:
        thread_lock = _TRANSACTION_THREAD_LOCKS.setdefault(key, threading.Lock())
    lock_path = request_path.with_name(
        f"{request_path.name.removesuffix('.request.json')}.transaction.lock"
    )
    with thread_lock:
        with lock_path.open("a+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            _lock_transaction_handle(handle)
            try:
                yield
            finally:
                _unlock_transaction_handle(handle)


def _lock_transaction_handle(handle) -> None:
    if os.name == "nt":
        import msvcrt

        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(0.01)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


def _unlock_transaction_handle(handle) -> None:
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _validate_claim(request: dict, claim: dict) -> None:
    expected_fields = {
        "transaction_version",
        "request_id",
        "attempt_id",
        "logical_call_id",
        "attempt",
        "claim_id",
        "worker_id",
        "claimed_at_epoch_sec",
        "heartbeat_at_epoch_sec",
        "lease_expires_at_epoch_sec",
        "deadline_epoch_sec",
    }
    if set(claim) != expected_fields:
        raise RuntimeError("queue claim fields are invalid")
    if any(
        claim.get(field) != value
        for field, value in _attempt_identity(request).items()
    ):
        raise RuntimeError("queue claim identity does not match its request")
    if (
        not isinstance(claim.get("claim_id"), str)
        or not claim["claim_id"]
        or not isinstance(claim.get("worker_id"), str)
        or not claim["worker_id"]
        or claim.get("deadline_epoch_sec") != request["deadline_epoch_sec"]
    ):
        raise RuntimeError("queue claim ownership is invalid")
    for field in (
        "claimed_at_epoch_sec",
        "heartbeat_at_epoch_sec",
        "lease_expires_at_epoch_sec",
        "deadline_epoch_sec",
    ):
        if not isinstance(claim.get(field), (int, float)) or isinstance(
            claim[field], bool
        ) or not math.isfinite(claim[field]):
            raise RuntimeError("queue claim timestamps are invalid")
    if (
        claim["heartbeat_at_epoch_sec"] < claim["claimed_at_epoch_sec"]
        or claim["lease_expires_at_epoch_sec"] < claim["heartbeat_at_epoch_sec"]
        or claim["lease_expires_at_epoch_sec"] > claim["deadline_epoch_sec"]
    ):
        raise RuntimeError("queue claim lease is invalid")


def _read_claim(request_path: Path, request: dict) -> dict:
    path = _claim_path(request_path)
    try:
        claim = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("queue claim is unreadable") from exc
    if not isinstance(claim, dict):
        raise RuntimeError("queue claim must be an object")
    _validate_claim(request, claim)
    return claim


def _write_json_exclusive(path: Path, data: object) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary.is_file():
            temporary.unlink()


def _write_json_once(path: Path, data: object) -> bool:
    try:
        _write_json_exclusive(path, data)
        return True
    except FileExistsError:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != data:
            raise RuntimeError(f"queue record already exists with different data: {path}")
        return False


def _write_orphan(
    request_path: Path,
    request: dict,
    *,
    claim: dict | None,
    reason: str,
    observed: object,
) -> None:
    path = _terminal_paths(request_path)["orphan"]
    record = {
        **_attempt_identity(request),
        "claim_id": claim.get("claim_id") if claim is not None else None,
        "reason": reason,
        "observed": observed,
    }
    if path.is_file():
        return
    _write_json_exclusive(path, record)


def _network_terminal(
    request: dict,
    *,
    error_type: str,
    error_message: str,
    claim: dict | None = None,
) -> dict:
    return {
        **_attempt_identity(request),
        "claim_id": claim.get("claim_id") if claim is not None else None,
        "error_type": error_type,
        "error_message": error_message,
    }


def _expire_claim(request_path: Path, request: dict, claim: dict) -> None:
    terminal = _network_terminal(
        request,
        claim=claim,
        error_type="ClaimLeaseExpired",
        error_message="queue claim lease expired without a terminal response",
    )
    _write_json_once(_terminal_paths(request_path)["network_error"], terminal)


def _acquire_claim(
    request_path: Path,
    request: dict,
    *,
    worker_id: str,
    lease_seconds: float,
) -> dict | None:
    with _queue_transaction_lock(request_path):
        terminals = _existing_terminal_kinds(request_path)
        if len(terminals) > 1:
            raise RuntimeError("queue request has multiple terminal records")
        if terminals == ["orphan"]:
            raise OrphanedAttempt("queue request has an orphaned terminal")
        if terminals:
            return None
        now = time.time()
        if now >= request["deadline_epoch_sec"]:
            existing_claim = (
                _read_claim(request_path, request)
                if _claim_path(request_path).is_file()
                else None
            )
            terminal = _network_terminal(
                request,
                claim=existing_claim,
                error_type="RequestDeadlineExceeded",
                error_message="queue request deadline expired before dispatch",
            )
            _write_json_once(
                _terminal_paths(request_path)["network_error"],
                terminal,
            )
            raise NetworkUnavailable("queue request deadline expired before dispatch")
        claim = {
            **_attempt_identity(request),
            "claim_id": uuid.uuid4().hex,
            "worker_id": worker_id,
            "claimed_at_epoch_sec": now,
            "heartbeat_at_epoch_sec": now,
            "lease_expires_at_epoch_sec": min(
                now + lease_seconds,
                request["deadline_epoch_sec"],
            ),
            "deadline_epoch_sec": request["deadline_epoch_sec"],
        }
        try:
            _write_json_exclusive(_claim_path(request_path), claim)
            return claim
        except FileExistsError:
            existing = _read_claim(request_path, request)
            if existing["lease_expires_at_epoch_sec"] > now:
                return None
            _expire_claim(request_path, request, existing)
            return None


def _renew_claim(
    request_path: Path,
    request: dict,
    claim: dict,
    *,
    lease_seconds: float,
) -> bool:
    with _queue_transaction_lock(request_path):
        if _existing_terminal_kinds(request_path):
            return False
        current = _read_claim(request_path, request)
        if current["claim_id"] != claim["claim_id"]:
            return False
        now = time.time()
        if (
            current["lease_expires_at_epoch_sec"] <= now
            or now >= request["deadline_epoch_sec"]
        ):
            return False
        current["heartbeat_at_epoch_sec"] = now
        current["lease_expires_at_epoch_sec"] = min(
            now + lease_seconds,
            request["deadline_epoch_sec"],
        )
        _write_json(_claim_path(request_path), current)
        return True


def _heartbeat_claim(
    stop: threading.Event,
    request_path: Path,
    request: dict,
    claim: dict,
    *,
    lease_seconds: float,
    heartbeat_interval: float,
) -> None:
    while not stop.wait(heartbeat_interval):
        try:
            if not _renew_claim(
                request_path,
                request,
                claim,
                lease_seconds=lease_seconds,
            ):
                return
        except Exception:
            return


def _publish_claimed_terminal(
    request_path: Path,
    request: dict,
    claim: dict,
    *,
    kind: str,
    record: dict,
) -> None:
    with _queue_transaction_lock(request_path):
        _publish_claimed_terminal_locked(
            request_path,
            request,
            claim,
            kind=kind,
            record=record,
        )


def _publish_claimed_terminal_locked(
    request_path: Path,
    request: dict,
    claim: dict,
    *,
    kind: str,
    record: dict,
) -> None:
    existing = _existing_terminal_kinds(request_path)
    current = _read_claim(request_path, request)
    if existing or current["claim_id"] != claim["claim_id"]:
        _write_orphan(
            request_path,
            request,
            claim=claim,
            reason=f"late_{kind}_after_terminal" if existing else "claim_ownership_lost",
            observed={"existing_terminals": existing, "record": record},
        )
        raise OrphanedAttempt(f"queue {kind} is orphaned")
    now = time.time()
    if current["lease_expires_at_epoch_sec"] <= now:
        _expire_claim(request_path, request, current)
        _write_orphan(
            request_path,
            request,
            claim=claim,
            reason=f"late_{kind}_after_lease_expiry",
            observed=record,
        )
        raise OrphanedAttempt(f"queue {kind} is orphaned after lease expiry")
    if now >= request["deadline_epoch_sec"]:
        deadline_terminal = _network_terminal(
            request,
            claim=claim,
            error_type="RequestDeadlineExceeded",
            error_message="queue request deadline expired during dispatch",
        )
        _write_json_once(
            _terminal_paths(request_path)["network_error"],
            deadline_terminal,
        )
        _write_orphan(
            request_path,
            request,
            claim=claim,
            reason=f"late_{kind}_after_deadline",
            observed=record,
        )
        raise OrphanedAttempt(f"queue {kind} is orphaned after deadline")
    try:
        _write_json_exclusive(_terminal_paths(request_path)[kind], record)
    except FileExistsError as exc:
        _write_orphan(
            request_path,
            request,
            claim=claim,
            reason=f"duplicate_{kind}_terminal",
            observed=record,
        )
        raise OrphanedAttempt(f"duplicate queue {kind} is orphaned") from exc


def dispatch_request(
    path: Path,
    *,
    codex_script: Path,
    lease_seconds: float = DEFAULT_CLAIM_LEASE_SECONDS,
    heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
    worker_id: str | None = None,
) -> None:
    if (
        not math.isfinite(lease_seconds)
        or not math.isfinite(heartbeat_interval)
        or lease_seconds <= 0
        or heartbeat_interval <= 0
    ):
        raise ValueError("claim lease and heartbeat interval must be positive")
    if heartbeat_interval >= lease_seconds:
        raise ValueError("claim heartbeat interval must be shorter than the lease")
    request = load_request(path)
    terminal_paths = _terminal_paths(path)
    terminals = _existing_terminal_kinds(path)
    if len(terminals) > 1:
        raise RuntimeError("queue request has multiple terminal records")
    if terminals == ["orphan"]:
        raise OrphanedAttempt("queue request has an orphaned terminal")
    if terminals:
        return
    transactional = request.get("transaction_version") == QUEUE_TRANSACTION_VERSION
    claim = None
    heartbeat_stop = None
    heartbeat_thread = None
    if transactional:
        claim = _acquire_claim(
            path,
            request,
            worker_id=(
                worker_id
                or f"dispatcher-{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex}"
            ),
            lease_seconds=lease_seconds,
        )
        if claim is None:
            return
        heartbeat_stop = threading.Event()
        heartbeat_thread = threading.Thread(
            target=_heartbeat_claim,
            args=(heartbeat_stop, path, request, claim),
            kwargs={
                "lease_seconds": lease_seconds,
                "heartbeat_interval": heartbeat_interval,
            },
            daemon=True,
        )
        heartbeat_thread.start()

    def stop_heartbeat() -> None:
        if heartbeat_stop is None or heartbeat_thread is None:
            return
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=max(heartbeat_interval * 2.0, 1.0))

    prompt = (
        "Follow the experiment instructions below exactly. Return only the requested "
        "JSON object, without Markdown fences or commentary. Do not access files, the "
        "network, prior candidates, or external context.\n\n"
        f"<system_prompt>\n{request['system_prompt']}\n</system_prompt>\n\n"
        f"<user_prompt>\n{request['user_prompt']}\n</user_prompt>"
    )
    raw_content = ""
    usage = {}
    try:
        with tempfile.TemporaryDirectory(prefix="agent_ahd_codex_") as tmp:
            output_path = Path(tmp) / "response.json"
            schema_path = Path(tmp) / "output_schema.json"
            suffix = codex_script.suffix.lower()
            if suffix == ".exe":
                launcher = [str(codex_script)]
            elif suffix in {".cmd", ".bat"}:
                launcher = ["cmd.exe", "/d", "/c", str(codex_script)]
            else:
                launcher = [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(codex_script),
                ]
            command = launcher + [
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "-s",
                "read-only",
                "-m",
                request["model"],
                "-c",
                f'model_reasoning_effort="{request["reasoning_effort"]}"',
                "--json",
                "--color",
                "never",
                "-o",
                str(output_path),
            ]
            if request.get("output_schema") is not None:
                schema_path.write_text(
                    json.dumps(request["output_schema"], indent=2),
                    encoding="utf-8",
                )
                command.extend(["--output-schema", str(schema_path)])
            try:
                timeout = 3600.0
                if transactional:
                    timeout = min(
                        timeout,
                        max(request["deadline_epoch_sec"] - time.time(), 0.001),
                    )
                completed = subprocess.run(
                    command,
                    cwd=tmp,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise NetworkUnavailable(
                    f"Codex process timed out after {exc.timeout} seconds"
                ) from exc
            usage = parse_codex_usage(completed.stdout)
            if completed.returncode != 0:
                details = "\n".join(
                    part.strip()
                    for part in (completed.stderr, completed.stdout)
                    if part.strip()
                )
                if is_network_failure(completed.stdout):
                    raise NetworkUnavailable(details or "Codex network unavailable")
                raise RuntimeError(details or "codex exec failed")
            raw_content = output_path.read_text(encoding="utf-8").strip()
            payload = parse_payload(raw_content)
            record = {
                **(
                    {
                        **_attempt_identity(request),
                        "claim_id": claim["claim_id"],
                    }
                    if transactional
                    else {}
                ),
                "payload": payload,
                "raw_content": raw_content,
                "usage": usage,
            }
        stop_heartbeat()
        if transactional:
            _publish_claimed_terminal(
                path,
                request,
                claim,
                kind="response",
                record=record,
            )
        else:
            _write_json(terminal_paths["response"], record)
    except OrphanedAttempt:
        raise
    except NetworkUnavailable as exc:
        stop_heartbeat()
        record = {
            **_attempt_identity(request),
            **({"claim_id": claim["claim_id"]} if transactional else {}),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
        if transactional:
            _publish_claimed_terminal(
                path,
                request,
                claim,
                kind="network_error",
                record=record,
            )
        else:
            _write_json(terminal_paths["network_error"], {
                "request_id": request["request_id"],
                **record,
            })
        raise
    except Exception as exc:
        stop_heartbeat()
        record = {
            **_attempt_identity(request),
            **({"claim_id": claim["claim_id"]} if transactional else {}),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "raw_content": raw_content,
            "usage": usage,
        }
        if transactional:
            _publish_claimed_terminal(
                path,
                request,
                claim,
                kind="dispatch_error",
                record=record,
            )
        else:
            _write_json(terminal_paths["dispatch_error"], {
                "request_id": request["request_id"],
                **record,
            })
        raise
    finally:
        stop_heartbeat()


def pending_requests(root: Path) -> list[Path]:
    pending = []
    for path in root.rglob("*.request.json"):
        with _queue_transaction_lock(path):
            terminals = _existing_terminal_kinds(path)
            if len(terminals) > 1:
                raise RuntimeError("queue request has multiple terminal records")
            if terminals:
                continue
            request = load_request(path)
            if request.get("transaction_version") != QUEUE_TRANSACTION_VERSION:
                pending.append(path)
                continue
            if time.time() >= request["deadline_epoch_sec"]:
                existing_claim = (
                    _read_claim(path, request)
                    if _claim_path(path).is_file()
                    else None
                )
                _write_json_once(
                    _terminal_paths(path)["network_error"],
                    _network_terminal(
                        request,
                        claim=existing_claim,
                        error_type="RequestDeadlineExceeded",
                        error_message="queue request deadline expired before dispatch",
                    ),
                )
                continue
            if not _claim_path(path).is_file():
                pending.append(path)
                continue
            claim = _read_claim(path, request)
            if claim["lease_expires_at_epoch_sec"] > time.time():
                continue
            _expire_claim(path, request, claim)
    return sorted(pending)


def run_dispatcher(
    root: Path,
    *,
    codex_script: Path,
    workers: int,
    idle_timeout: float,
    adaptive_policy: AdaptiveConcurrencyPolicy | None = None,
) -> None:
    contract_path = next(
        (
            path
            for path in (
                root / "comparison_contract.json",
                root / "scope_comparison_contract.json",
            )
            if path.is_file()
        ),
        None,
    )
    if contract_path is not None:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        locked_workers = contract.get("settings", {}).get(
            "queue_workers",
            contract.get("queue_workers"),
        )
        if locked_workers is not None and workers != locked_workers:
            raise ValueError(
                f"comparison protocol requires {locked_workers} queue workers"
            )
        locked_policy = contract.get("settings", {}).get(
            "queue_concurrency_policy",
            contract.get("queue_concurrency_policy"),
        )
        if locked_policy is not None:
            if adaptive_policy is None or adaptive_policy.to_dict() != locked_policy:
                raise ValueError("comparison protocol concurrency policy changed")
        elif adaptive_policy is not None:
            raise ValueError("comparison protocol does not authorize adaptive concurrency")

    if adaptive_policy is not None and adaptive_policy.maximum_concurrency != workers:
        raise ValueError("adaptive maximum concurrency must match dispatcher workers")
    controller = None

    last_request = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while True:
            pending = pending_requests(root)
            if pending:
                if controller is None and adaptive_policy is not None:
                    controller = AdaptiveConcurrencyController(root, adaptive_policy)
                admission_limit = workers
                if controller is not None:
                    now_epoch_sec = time.time()
                    admission_limit = controller.admission_limit(now_epoch_sec)
                    if admission_limit == 0:
                        time.sleep(
                            min(controller.cooldown_remaining(now_epoch_sec), 1.0)
                        )
                        continue
                last_request = time.monotonic()
                futures = {
                    executor.submit(
                        dispatch_request,
                        path,
                        codex_script=codex_script,
                    ): path
                    for path in pending[:admission_limit]
                }
                network_failure = None
                recovery_capacity_failure = None
                orphan_failure = None
                capacity_request_ids = []
                successful_attempts = 0
                for future, path in futures.items():
                    try:
                        future.result()
                        successful_attempts += 1
                    except NetworkUnavailable as exc:
                        if controller is not None and is_capacity_failure(exc):
                            capacity_request_ids.append(
                                path.name.removesuffix(".request.json")
                            )
                            if load_request(path).get("attempt", 1) > 1:
                                recovery_capacity_failure = (
                                    recovery_capacity_failure or exc
                                )
                        else:
                            network_failure = network_failure or exc
                    except OrphanedAttempt as exc:
                        orphan_failure = orphan_failure or exc
                    except Exception:
                        pass
                if orphan_failure is not None:
                    raise orphan_failure
                if capacity_request_ids:
                    controller.observe_batch(
                        successful_attempts=successful_attempts,
                        capacity_request_ids=tuple(capacity_request_ids),
                        observed_at_epoch_sec=time.time(),
                    )
                    if recovery_capacity_failure is not None:
                        raise recovery_capacity_failure
                    continue
                if network_failure is not None:
                    raise network_failure
                if controller is not None:
                    controller.observe_batch(
                        successful_attempts=successful_attempts,
                        capacity_request_ids=(),
                        observed_at_epoch_sec=time.time(),
                    )
                continue
            status_path = root / "comparison_status.json"
            if status_path.is_file():
                record = json.loads(status_path.read_text(encoding="utf-8"))
                lifecycle = dispatcher_lifecycle(record)
                if lifecycle in {"all_methods_frozen", "all_arms_frozen", "failed"}:
                    return
            if time.monotonic() - last_request >= idle_timeout:
                raise TimeoutError("Codex queue remained idle beyond the configured limit")
            time.sleep(1.0)


def _write_json(path: Path, data: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def _attempt_identity(request: dict) -> dict:
    if "logical_call_id" not in request:
        return {}
    if request.get("transaction_version") == QUEUE_TRANSACTION_VERSION:
        return {
            "transaction_version": QUEUE_TRANSACTION_VERSION,
            "request_id": request["request_id"],
            "attempt_id": request["attempt_id"],
            "logical_call_id": request["logical_call_id"],
            "attempt": request["attempt"],
        }
    return {
        "logical_call_id": request["logical_call_id"],
        "attempt": request["attempt"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispatch locked AHD queue requests to Codex.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--codex-script", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--idle-timeout", type=float, default=1800.0)
    parser.add_argument("--adaptive-concurrency", action="store_true")
    parser.add_argument("--minimum-workers", type=int, default=1)
    parser.add_argument("--capacity-cooldown-sec", type=float, default=30.0)
    parser.add_argument("--successes-before-increase", type=int, default=10)
    args = parser.parse_args()
    if args.workers <= 0 or args.idle_timeout <= 0:
        raise ValueError("workers and idle timeout must be positive")
    adaptive_policy = (
        AdaptiveConcurrencyPolicy(
            initial_concurrency=args.workers,
            minimum_concurrency=args.minimum_workers,
            maximum_concurrency=args.workers,
            cooldown_seconds=args.capacity_cooldown_sec,
            successes_before_increase=args.successes_before_increase,
        )
        if args.adaptive_concurrency
        else None
    )
    run_dispatcher(
        args.root.resolve(),
        codex_script=args.codex_script.resolve(),
        workers=args.workers,
        idle_timeout=args.idle_timeout,
        adaptive_policy=adaptive_policy,
    )


if __name__ == "__main__":
    main()
from agent_ahd.core.execution_status import dispatcher_lifecycle
