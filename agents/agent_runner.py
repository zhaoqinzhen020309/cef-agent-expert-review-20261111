from __future__ import annotations

import builtins
import hashlib
import http.client
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from agent_ahd.core.attempt_ledger import ATTEMPT_LEDGER_FILENAME, AttemptLedger


QUEUE_TRANSACTION_VERSION = 1
REPLAY_PROMPT_MATCH_CONTRACT = "controller_prompt_replay_equivalence_v1"
REPLAY_ALLOWED_VOLATILE_FIELDS = ("budget.remaining_wall_clock_sec",)


@dataclass(frozen=True)
class AgentResponse:
    payload: dict[str, Any]
    raw_content: str
    usage: dict[str, Any]


class AgentResponseError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        raw_content: str,
        usage: dict[str, Any] | None = None,
        stage: str = "response_parse",
        payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_content = raw_content
        self.usage = dict(usage or {})
        self.stage = stage
        self.payload = payload


class AgentRunner(Protocol):
    model: str

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: dict[str, Any] | None = None,
        logical_call_id: str | None = None,
    ) -> AgentResponse:
        ...


class ScriptedAgentRunner:
    """Consume an immutable, hash-bound response tape for offline runs."""

    supports_durable_attempt_recovery = True

    def __init__(
        self,
        *,
        tape_path: str | Path,
        role: str,
        model: str,
        reasoning_effort: str | None = None,
        run_dir: str | Path | None = None,
    ) -> None:
        if not role or not model:
            raise ValueError("role and model are required")
        self.tape_path = Path(tape_path).resolve()
        self.role = role
        self.model = model
        self.reasoning_effort = reasoning_effort
        tape = json.loads(self.tape_path.read_text(encoding="utf-8"))
        if not isinstance(tape, dict) or tape.get("version") != 1:
            raise ValueError("scripted tape must use version 1")
        records = tape.get("records")
        if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
            raise ValueError("scripted tape records must be a list of objects")
        self._records = [dict(item) for item in records]
        self._consumed: set[int] = set()
        self._by_call_id: dict[str, AgentResponse] = {}
        self._run_dir = Path(run_dir).resolve() if run_dir is not None else None
        if self._run_dir is not None:
            self._run_dir.mkdir(parents=True, exist_ok=True)

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: dict[str, Any] | None = None,
        logical_call_id: str | None = None,
    ) -> AgentResponse:
        if logical_call_id and logical_call_id in self._by_call_id:
            return self._by_call_id[logical_call_id]
        expected = {
            "role": self.role,
            "system_sha256": _canonical_sha256(system_prompt),
            "user_sha256": _canonical_sha256(user_prompt),
            "schema_sha256": _canonical_sha256(output_schema or {"type": "object"}),
        }
        index = next(
            (
                index
                for index, record in enumerate(self._records)
                if index not in self._consumed
                and all(record.get(field) == value for field, value in expected.items())
            ),
            None,
        )
        if index is None:
            raise AgentResponseError(
                "scripted tape has no matching response",
                raw_content=json.dumps(expected, sort_keys=True),
                stage="response_validation",
            )
        record = self._records[index]
        payload = record.get("payload")
        raw_content = record.get("raw_content")
        usage = record.get("usage")
        if not isinstance(payload, dict) or not isinstance(raw_content, str) or not isinstance(usage, dict):
            raise AgentResponseError(
                "scripted tape response fields are invalid",
                raw_content=json.dumps(record, sort_keys=True),
                stage="response_validation",
            )
        response = AgentResponse(payload=payload, raw_content=raw_content, usage=usage)
        self._consumed.add(index)
        if logical_call_id:
            self._by_call_id[logical_call_id] = response
        self._record_consumption(index, expected, logical_call_id)
        return response

    def assert_exhausted(self) -> None:
        unconsumed = [index for index in range(len(self._records)) if index not in self._consumed]
        if unconsumed:
            raise RuntimeError(f"scripted tape has unconsumed records: {unconsumed}")

    def _record_consumption(
        self,
        index: int,
        expected: dict[str, str],
        logical_call_id: str | None,
    ) -> None:
        if self._run_dir is None:
            return
        path = self._run_dir / "scripted_consumption.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"record_index": index, "logical_call_id": logical_call_id, **expected},
                    sort_keys=True,
                )
                + "\n"
            )


class OpenAICompatibleAgentRunner:
    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        model: str,
        reasoning_effort: str | None = None,
        timeout: float = 600.0,
        provider: str = "openai_compatible",
        max_output_tokens: int | None = None,
    ) -> None:
        if not endpoint or not api_key or not model:
            raise ValueError("endpoint, api_key, and model are required")
        self.endpoint = _normalize_endpoint(endpoint)
        self.api_key = api_key
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.provider = provider
        self.max_output_tokens = max_output_tokens

    @classmethod
    def from_environment(
        cls,
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
    ) -> "OpenAICompatibleAgentRunner":
        return cls(
            endpoint=os.environ.get("AGENT_AHD_API_ENDPOINT", ""),
            api_key=os.environ.get("AGENT_AHD_API_KEY", ""),
            model=model or os.environ.get("AGENT_AHD_MODEL", ""),
            reasoning_effort=(
                reasoning_effort or os.environ.get("AGENT_AHD_REASONING_EFFORT") or None
            ),
            timeout=float(os.environ.get("AGENT_AHD_API_TIMEOUT", "600")),
        )

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: dict[str, Any] | None = None,
        logical_call_id: str | None = None,
    ) -> AgentResponse:
        del logical_call_id
        deepseek = self.provider == "deepseek"
        if deepseek and "json" not in f"{system_prompt}\n{user_prompt}".lower():
            raise AgentResponseError(
                "DeepSeek JSON mode requires an explicit JSON instruction",
                raw_content="",
                stage="response_validation",
            )
        request_payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": (
                {"type": "json_object"}
                if deepseek
                else
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "agent_response",
                        "strict": True,
                        "schema": output_schema,
                    },
                }
                if output_schema is not None
                else {"type": "json_object"}
            ),
        }
        if deepseek and output_schema is not None:
            request_payload["messages"].append(
                {
                    "role": "user",
                    "content": json.dumps(
                        output_schema,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                }
            )
        if deepseek:
            request_payload["thinking"] = {"type": "disabled" if self.reasoning_effort == "none" else "enabled"}
            request_payload["stream"] = True
            request_payload["stream_options"] = {"include_usage": True}
            if self.max_output_tokens is not None:
                request_payload["max_tokens"] = self.max_output_tokens
        if self.reasoning_effort is not None:
            request_payload["reasoning_effort"] = self.reasoning_effort
        body = json.dumps(request_payload).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        request_started = time.monotonic()
        try:
            if deepseek:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                response_context = opener.open(request, timeout=self.timeout)
            else:
                response_context = urllib.request.urlopen(request, timeout=self.timeout)
            with response_context as response:
                if deepseek:
                    envelope = _read_deepseek_stream(
                        response, deadline=request_started + self.timeout
                    )
                    raw_envelope = json.dumps(envelope, ensure_ascii=False)
                else:
                    raw_envelope = response.read().decode("utf-8")
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as exc:
            raise AgentResponseError(
                f"agent request failed: {type(exc).__name__}: {exc}",
                raw_content=str(exc),
                stage="network",
            ) from exc
        try:
            envelope = json.loads(raw_envelope)
        except json.JSONDecodeError as exc:
            raise AgentResponseError(
                "agent returned an invalid response envelope",
                raw_content=raw_envelope,
            ) from exc
        if not isinstance(envelope, dict):
            raise AgentResponseError(
                "agent response envelope must be an object",
                raw_content=raw_envelope,
            )
        usage = dict(envelope.get("usage") or {})
        if self.provider == "deepseek":
            try:
                finish_reason = envelope["choices"][0].get("finish_reason")
            except (KeyError, IndexError, TypeError, AttributeError):
                finish_reason = None
            if finish_reason == "insufficient_system_resource":
                raise AgentResponseError(
                    "DeepSeek reported insufficient system resources",
                    raw_content=raw_envelope,
                    usage=usage,
                    stage="network",
                )
        try:
            content = envelope["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AgentResponseError(
                "agent response envelope does not contain message content",
                raw_content=raw_envelope,
                usage=usage,
            ) from exc
        try:
            payload = json.loads(_strip_json_fence(content))
        except (TypeError, json.JSONDecodeError) as exc:
            raise AgentResponseError(
                "agent returned an invalid JSON response",
                raw_content=str(content),
                usage=usage,
            ) from exc
        if not isinstance(payload, dict):
            raise AgentResponseError(
                "agent JSON response must be an object",
                raw_content=str(content),
                usage=usage,
            )
        return AgentResponse(
            payload=payload,
            raw_content=content,
            usage=usage,
        )


def _read_deepseek_stream(response, *, deadline: float) -> dict[str, Any]:
    """Accept a complete SSE response, never a plausible partial JSON object."""
    content: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason = None
    response_id = None
    event_lines: list[str] = []

    def fail(message: str, *, stage: str = "network") -> None:
        raise AgentResponseError(
            message, raw_content="".join(content), usage=usage, stage=stage
        )

    def read_lines():
        pending = b""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                fail("DeepSeek stream exceeded the request deadline")
            socket = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
            try:
                if socket is not None:
                    socket.settimeout(remaining)
                # read1 performs one buffered/raw read. An unbounded readline
                # could keep receiving a trickled line beyond the deadline.
                block = response.read1(65536)
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                fail(f"DeepSeek stream interrupted: {type(exc).__name__}: {exc}")
            if time.monotonic() >= deadline:
                fail("DeepSeek stream exceeded the request deadline")
            if not block:
                fail("DeepSeek stream ended without the DONE terminator")
            pending += block
            while b"\n" in pending:
                raw_line, pending = pending.split(b"\n", 1)
                if time.monotonic() >= deadline:
                    fail("DeepSeek stream exceeded the request deadline")
                try:
                    yield raw_line.decode("utf-8").removesuffix("\r")
                except UnicodeDecodeError:
                    fail("DeepSeek stream contains invalid UTF-8")

    for line in read_lines():
        if line.startswith(":"):
            continue
        if line:
            if line.startswith("data:"):
                event_lines.append(line[5:].removeprefix(" "))
            continue
        if not event_lines:
            continue
        data = "\n".join(event_lines)
        event_lines = []
        if data == "[DONE]":
            if finish_reason is None:
                fail("DeepSeek stream has no finish reason")
            if not usage:
                fail("DeepSeek stream has no terminal token usage")
            if finish_reason != "stop":
                fail(
                    f"DeepSeek generation did not finish normally: {finish_reason}",
                    stage=("network" if finish_reason == "insufficient_system_resource"
                           else "response_validation"),
                )
            return {"choices": [{"message": {"content": "".join(content)},
                                  "finish_reason": finish_reason}], "usage": usage}
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            fail("DeepSeek stream contains an invalid JSON event")
        if not isinstance(chunk, dict) or "error" in chunk:
            fail("DeepSeek stream contains an error event")
        chunk_id = chunk.get("id")
        if response_id is None:
            response_id = chunk_id
        elif chunk_id is not None and chunk_id != response_id:
            fail("DeepSeek stream response identity changed")
        chunk_usage = chunk.get("usage")
        if chunk_usage is not None:
            if not isinstance(chunk_usage, dict) or (usage and usage != chunk_usage):
                fail("DeepSeek stream has inconsistent token usage")
            usage = chunk_usage
        choices = chunk.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            fail("DeepSeek stream must contain one choice")
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            fail("DeepSeek stream choice identity changed")
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            fail("DeepSeek stream contains an invalid delta")
        piece = delta.get("content")
        if piece is not None:
            if not isinstance(piece, str) or (finish_reason is not None and piece):
                fail("DeepSeek stream contains content after completion")
            content.append(piece)
        terminal = choice.get("finish_reason")
        if terminal is not None:
            if finish_reason is not None:
                fail("DeepSeek stream contains duplicate completion events")
            finish_reason = terminal


class QueuedAgentRunner:
    """Exchange model requests with an external orchestrator through JSON files."""

    supports_durable_attempt_recovery = True

    def __init__(
        self,
        *,
        queue_dir: str | Path,
        role: str,
        model: str,
        reasoning_effort: str,
        timeout: float = 3600.0,
        automatic_capacity_recovery: bool = False,
    ) -> None:
        if not role or not model or not reasoning_effort:
            raise ValueError("role, model, and reasoning_effort are required")
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("queue timeout must be a positive finite number")
        self.queue_dir = Path(queue_dir).resolve()
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.role = role
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        if type(automatic_capacity_recovery) is not bool:
            raise ValueError("automatic_capacity_recovery must be a boolean")
        self.automatic_capacity_recovery = automatic_capacity_recovery

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: dict[str, Any] | None = None,
        logical_call_id: str | None = None,
    ) -> AgentResponse:
        request = {
            "role": self.role,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "output_schema": output_schema,
        }
        if logical_call_id is None:
            request_path = _matching_queue_request(self.queue_dir, request)
            if request_path is None:
                raise ValueError("new queued requests require logical_call_id")
            attempt = None
        else:
            if not logical_call_id:
                raise ValueError("logical_call_id must be non-empty when provided")
            request["logical_call_id"] = logical_call_id
            request_path, attempt = _matching_logical_queue_request(
                self.queue_dir,
                request,
            )
        if request_path is None:
            if logical_call_id is None:
                request_id = f"{self.role}-{uuid.uuid4().hex}"
                record = {"request_id": request_id, **request}
            else:
                request_id = (
                    f"{self.role}-{_text_sha256(logical_call_id)[:16]}-"
                    f"attempt-{attempt:04d}"
                )
                created_at = time.time()
                record = {
                    "transaction_version": QUEUE_TRANSACTION_VERSION,
                    "request_id": request_id,
                    "attempt_id": request_id,
                    "attempt": attempt,
                    **request,
                    "created_at_epoch_sec": created_at,
                    "deadline_epoch_sec": created_at + self.timeout,
                }
            request_path = self.queue_dir / f"{request_id}.request.json"
            try:
                _write_json_exclusive_atomic(request_path, record)
            except FileExistsError:
                existing = json.loads(request_path.read_text(encoding="utf-8"))
                immutable_fields = set(record) - {
                    "created_at_epoch_sec",
                    "deadline_epoch_sec",
                }
                if any(existing.get(field) != record[field] for field in immutable_fields):
                    raise RuntimeError(
                        "concurrent queued request publication changed locked inputs"
                    )
        else:
            request_id = request_path.name.removesuffix(".request.json")
        locked_request = json.loads(request_path.read_text(encoding="utf-8"))
        transaction_identity = _queue_transaction_identity(locked_request)
        response_path = self.queue_dir / f"{request_id}.response.json"
        deadline = time.monotonic() + self.timeout
        raw_record = _read_stable_response(response_path, deadline, request_id)
        try:
            record = json.loads(raw_record)
        except json.JSONDecodeError as exc:
            raise AgentResponseError(
                "queued agent returned invalid JSON",
                raw_content=raw_record,
            ) from exc
        raw_content = str(record.get("raw_content") or raw_record)
        usage = dict(record.get("usage") or {})
        response_fields = {"payload", "raw_content", "usage"}
        if transaction_identity is not None:
            response_fields.update((*transaction_identity, "claim_id"))
            _validate_queue_terminal_identity(
                request_path,
                record,
                terminal_kind="response",
            )
        unknown = set(record) - response_fields
        if unknown:
            raise AgentResponseError(
                f"unknown queued response fields: {sorted(unknown)}",
                raw_content=raw_content,
                usage=usage,
                stage="response_validation",
            )
        payload = record.get("payload")
        if not isinstance(payload, dict):
            raise AgentResponseError(
                "queued agent response requires an object payload",
                raw_content=raw_content,
                usage=usage,
                stage="response_validation",
            )
        return AgentResponse(
            payload=payload,
            raw_content=raw_content,
            usage=usage,
        )


def _matching_queue_request(queue_dir: Path, expected: dict) -> Path | None:
    matches = []
    for path in queue_dir.glob("*.request.json"):
        request = json.loads(path.read_text(encoding="utf-8"))
        if all(request.get(field) == value for field, value in expected.items()):
            matches.append(path)
    if len(matches) > 1:
        raise RuntimeError("multiple queued requests have identical locked inputs")
    return matches[0] if matches else None


def _matching_logical_queue_request(
    queue_dir: Path,
    expected: dict[str, Any],
) -> tuple[Path | None, int]:
    logical_call_id = expected["logical_call_id"]
    attempts: dict[int, Path] = {}
    for path in queue_dir.glob("*.request.json"):
        request = json.loads(path.read_text(encoding="utf-8"))
        if request.get("logical_call_id") != logical_call_id:
            continue
        if any(request.get(field) != value for field, value in expected.items()):
            raise RuntimeError(
                f"queued logical call locked inputs changed: {logical_call_id}"
            )
        attempt = request.get("attempt")
        if (
            not isinstance(attempt, int)
            or isinstance(attempt, bool)
            or attempt < 1
        ):
            raise RuntimeError("queued logical call has an invalid attempt number")
        if attempt in attempts:
            raise RuntimeError("queued logical call has duplicate attempt numbers")
        attempts[attempt] = path
    if not attempts:
        return None, 1
    ordered = sorted(attempts)
    if ordered != list(range(1, ordered[-1] + 1)):
        raise RuntimeError("queued logical call attempt sequence is not contiguous")
    for attempt in ordered[:-1]:
        terminals = _queue_terminal_kinds(attempts[attempt])
        if terminals != ["network_error"]:
            raise RuntimeError(
                "queued logical call has a later attempt without a network terminal"
            )
        _validate_retryable_network_terminal(attempts[attempt])
    latest_attempt = ordered[-1]
    latest_path = attempts[latest_attempt]
    terminals = _queue_terminal_kinds(latest_path)
    if len(terminals) > 1:
        raise RuntimeError("queued attempt has multiple terminal records")
    if terminals == ["orphan"]:
        raise RuntimeError("queued logical call has an orphaned terminal")
    if terminals == ["network_error"]:
        _validate_retryable_network_terminal(latest_path)
        return None, latest_attempt + 1
    return latest_path, latest_attempt


def _queue_terminal_kinds(request_path: Path) -> list[str]:
    request_id = request_path.name.removesuffix(".request.json")
    return [
        kind
        for kind in ("response", "dispatch_error", "network_error", "orphan")
        if request_path.with_name(f"{request_id}.{kind}.json").is_file()
    ]


class ReplayAgentRunner:
    def __init__(self, records: list[dict[str, Any]], *, role: str) -> None:
        self.model = f"replay:{role}"
        self._lock = threading.Lock()
        self._records: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for record in records:
            key = (
                str(record["system_prompt_sha256"]),
                str(record["user_prompt_sha256"]),
            )
            self._records.setdefault(key, []).append(record)
        self.calls: list[dict[str, str]] = []
        self._exact_prompt_match_count = 0
        self._normalized_prompt_match_count = 0

    @classmethod
    def from_run(cls, run_dir: str | Path, *, role: str) -> "ReplayAgentRunner":
        root = Path(run_dir).resolve()
        if (root / ATTEMPT_LEDGER_FILENAME).is_file():
            records = _protocol_replay_records(root, role=role)
            if not records:
                raise FileNotFoundError(f"no recorded {role} responses in {root}")
            if role == "controller":
                _attach_controller_replay_contexts(root, records)
            return cls(records, role=role)
        if role == "controller":
            paths = sorted((root / "rounds").glob("round_*/controller_attempt.json"))
            paths = [
                path
                for path in paths
                if json.loads(path.read_text(encoding="utf-8")).get("status")
                == "validated"
            ]
        elif role == "code":
            paths = sorted((root / "nodes").glob("node_*/agent_response.json"))
            paths += sorted(
                (root / "nodes").glob("node_*/hypothesis_response.json")
            )
            paths += sorted(
                path
                for path in (root / "nodes").glob("node_*/generation_error.json")
                if "system_prompt_sha256"
                in json.loads(path.read_text(encoding="utf-8"))
            )
        else:
            raise ValueError(f"unknown replay role: {role}")
        records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        if not records:
            raise FileNotFoundError(f"no recorded {role} responses in {root}")
        return cls(records, role=role)

    def assert_exhausted(self) -> None:
        with self._lock:
            remaining = sum(len(records) for records in self._records.values())
        if remaining:
            raise RuntimeError(f"replay has {remaining} unconsumed agent calls")

    def prompt_match_audit(self) -> dict[str, Any]:
        with self._lock:
            exact = self._exact_prompt_match_count
            normalized = self._normalized_prompt_match_count
        return {
            "contract": REPLAY_PROMPT_MATCH_CONTRACT,
            "allowed_volatile_fields": list(REPLAY_ALLOWED_VOLATILE_FIELDS),
            "exact": exact,
            "normalized": normalized,
            "all_other_prompt_fields_equal": True,
        }

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: dict[str, Any] | None = None,
        logical_call_id: str | None = None,
    ) -> AgentResponse:
        key = (_text_sha256(system_prompt), _text_sha256(user_prompt))
        with self._lock:
            matches = self._records.get(key)
            match_index = 0
            normalized_match = False
            if not matches and logical_call_id is not None:
                for replay_key, replay_records in self._records.items():
                    if replay_key[0] != key[0]:
                        continue
                    for index, candidate in enumerate(replay_records):
                        expected_user_prompt = candidate.get(
                            "_replay_expected_user_prompt"
                        )
                        candidate_logical_call_id = candidate.get(
                            "logical_call_id"
                        )
                        if (
                            isinstance(candidate_logical_call_id, str)
                            and logical_call_id
                            == (
                                f"{candidate_logical_call_id}"
                                ":protocol-attempt:0"
                            )
                            and isinstance(expected_user_prompt, str)
                            and _controller_replay_prompt_matches(
                                user_prompt,
                                expected_user_prompt,
                            )
                        ):
                            matches = replay_records
                            match_index = index
                            normalized_match = True
                            break
                    if matches:
                        break
            if not matches:
                raise RuntimeError(
                    "replay prompt does not match any locked response: "
                    f"logical_call_id={logical_call_id!r}, "
                    f"system_prompt_sha256={key[0]}, "
                    f"user_prompt_sha256={key[1]}"
                )
            record = matches[match_index]
            expected_schema_hash = record.get("output_schema_sha256")
            actual_schema_hash = (
                _text_sha256(json.dumps(output_schema, sort_keys=True))
                if output_schema is not None
                else None
            )
            if expected_schema_hash != actual_schema_hash:
                raise RuntimeError("replay output schema does not match locked response")
            matches.pop(match_index)
            if normalized_match:
                self._normalized_prompt_match_count += 1
            else:
                self._exact_prompt_match_count += 1
            self.calls.append({
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            })
        if record.get("replay_error"):
            error_type = str(record.get("error_type") or "RuntimeError")
            message = str(record.get("error_message") or "recorded agent failure")
            if error_type == "AgentResponseError":
                raise AgentResponseError(
                    message,
                    raw_content=str(record.get("raw_content") or ""),
                    usage=dict(record.get("usage") or {}),
                    stage=str(record.get("failure_stage") or "replay"),
                )
            exception_type = getattr(builtins, error_type, RuntimeError)
            if not isinstance(exception_type, type) or not issubclass(
                exception_type,
                Exception,
            ):
                exception_type = RuntimeError
            raise exception_type(message)
        payload = record.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("recorded replay payload is not a JSON object")
        return AgentResponse(
            payload=payload,
            raw_content=str(record.get("raw_content") or json.dumps(payload)),
            usage=dict(record.get("usage") or {}),
        )


def _attach_controller_replay_contexts(
    root: Path,
    records: list[dict[str, Any]],
) -> None:
    for record in records:
        logical_call_id = record.get("logical_call_id")
        if not isinstance(logical_call_id, str):
            continue
        parts = logical_call_id.split(":")
        if len(parts) != 3 or parts[0] != "round" or parts[2] != "controller":
            continue
        try:
            round_index = int(parts[1])
        except ValueError:
            continue
        context_path = (
            root
            / "rounds"
            / f"round_{round_index:03d}"
            / "controller_prompt_context.json"
        )
        if not context_path.is_file():
            continue
        expected_user_prompt = json.dumps(
            json.loads(context_path.read_text(encoding="utf-8")),
            sort_keys=True,
            separators=(",", ":"),
        )
        if _text_sha256(expected_user_prompt) == record.get("user_prompt_sha256"):
            record["_replay_expected_user_prompt"] = expected_user_prompt


def _controller_replay_prompt_matches(
    actual_user_prompt: str,
    expected_user_prompt: str,
) -> bool:
    try:
        actual = json.loads(actual_user_prompt)
        expected = json.loads(expected_user_prompt)
    except (TypeError, json.JSONDecodeError):
        return False
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return False
    if actual_user_prompt != json.dumps(
        actual,
        sort_keys=True,
        separators=(",", ":"),
    ):
        return False
    if expected_user_prompt != json.dumps(
        expected,
        sort_keys=True,
        separators=(",", ":"),
    ):
        return False
    actual_budget = actual.get("budget")
    expected_budget = expected.get("budget")
    if not isinstance(actual_budget, dict) or not isinstance(expected_budget, dict):
        return False
    actual_remaining = actual_budget.get("remaining_wall_clock_sec")
    expected_remaining = expected_budget.get("remaining_wall_clock_sec")
    for value in (actual_remaining, expected_remaining):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            return False
    actual_budget["remaining_wall_clock_sec"] = expected_remaining
    return json.dumps(
        actual,
        sort_keys=True,
        separators=(",", ":"),
    ) == expected_user_prompt


def _normalize_endpoint(endpoint: str) -> str:
    value = endpoint.rstrip("/")
    if not value.startswith(("http://", "https://")):
        value = f"https://{value}"
    if not value.endswith("/v1/chat/completions"):
        value = f"{value}/v1/chat/completions"
    return value


def _protocol_replay_records(root: Path, *, role: str) -> list[dict[str, Any]]:
    if role not in {"controller", "code"}:
        raise ValueError(f"unknown replay role: {role}")
    ledger_records = AttemptLedger(root).records()
    roles = {
        record["payload"]["logical_call_id"]: record["payload"]["role"]
        for record in ledger_records
        if record["event_type"] == "reservation_created"
    }
    records = []
    for record in ledger_records:
        if record["event_type"] != "attempt_terminal":
            continue
        payload = record["payload"]
        logical_call_id = payload["logical_call_id"]
        recorded_role = roles.get(logical_call_id)
        if role == "controller" and recorded_role != "controller":
            continue
        if role == "code" and recorded_role == "controller":
            continue
        attempt = payload["attempt"]
        digest = _text_sha256(f"{logical_call_id}\0{attempt}")
        suffix = (
            "response.json"
            if payload["terminal_status"] == "returned"
            else "error.json"
        )
        path = root / "agent_attempts" / f"{digest}.{suffix}"
        if not path.is_file():
            raise RuntimeError(
                f"attempt ledger terminal has no immutable artifact: {logical_call_id}"
            )
        attempt_record = json.loads(path.read_text(encoding="utf-8"))
        if (
            attempt_record.get("logical_call_id") != logical_call_id
            or attempt_record.get("attempt") != attempt
        ):
            raise RuntimeError("attempt ledger artifact identity changed")
        records.append(attempt_record)
    return records


def _queue_transaction_identity(request: dict[str, Any]) -> dict[str, Any] | None:
    version = request.get("transaction_version")
    if version is None:
        return None
    if version != QUEUE_TRANSACTION_VERSION:
        raise RuntimeError(f"unsupported queue transaction version: {version}")
    request_id = request.get("request_id")
    attempt_id = request.get("attempt_id")
    logical_call_id = request.get("logical_call_id")
    attempt = request.get("attempt")
    created_at = request.get("created_at_epoch_sec")
    deadline = request.get("deadline_epoch_sec")
    if (
        not isinstance(request_id, str)
        or not request_id
        or attempt_id != request_id
        or not isinstance(logical_call_id, str)
        or not logical_call_id
        or not isinstance(attempt, int)
        or isinstance(attempt, bool)
        or attempt < 1
        or not isinstance(created_at, (int, float))
        or isinstance(created_at, bool)
        or not isinstance(deadline, (int, float))
        or isinstance(deadline, bool)
        or not math.isfinite(created_at)
        or not math.isfinite(deadline)
        or deadline <= created_at
    ):
        raise RuntimeError("queued transaction request identity is invalid")
    return {
        "transaction_version": QUEUE_TRANSACTION_VERSION,
        "request_id": request_id,
        "attempt_id": attempt_id,
        "logical_call_id": logical_call_id,
        "attempt": attempt,
    }


def _write_queue_orphan(
    request_path: Path,
    *,
    reason: str,
    observed: object,
) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    identity = _queue_transaction_identity(request) or {
        "request_id": request.get("request_id"),
    }
    request_id = str(request["request_id"])
    path = request_path.with_name(f"{request_id}.orphan.json")
    if path.is_file():
        return
    _write_json_atomic(path, {
        **identity,
        "reason": reason,
        "observed": observed,
    })


def _validate_queue_terminal_identity(
    request_path: Path,
    terminal: dict[str, Any],
    *,
    terminal_kind: str,
) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    identity = _queue_transaction_identity(request)
    if identity is None:
        return
    if any(terminal.get(field) != value for field, value in identity.items()):
        _write_queue_orphan(
            request_path,
            reason="terminal_identity_mismatch",
            observed=terminal,
        )
        raise AgentResponseError(
            "queued terminal transaction identity does not match its request",
            raw_content=json.dumps(terminal),
            stage="orphan",
        )
    claim_path = request_path.with_name(
        f"{request['request_id']}.claim.json"
    )
    terminal_claim_id = terminal.get("claim_id")
    if not claim_path.is_file():
        if terminal_kind == "network_error" and terminal_claim_id is None:
            return
        _write_queue_orphan(
            request_path,
            reason="terminal_claim_mismatch",
            observed=terminal,
        )
        raise AgentResponseError(
            "queued terminal claim is missing for its request",
            raw_content=json.dumps(terminal),
            stage="orphan",
        )
    try:
        claim = json.loads(claim_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _write_queue_orphan(
            request_path,
            reason="terminal_claim_mismatch",
            observed=terminal,
        )
        raise AgentResponseError(
            "queued terminal claim is unreadable",
            raw_content=json.dumps(terminal),
            stage="orphan",
        ) from exc
    if (
        not isinstance(claim, dict)
        or any(claim.get(field) != value for field, value in identity.items())
        or claim.get("deadline_epoch_sec") != request.get("deadline_epoch_sec")
        or not isinstance(terminal_claim_id, str)
        or not terminal_claim_id
        or claim.get("claim_id") != terminal_claim_id
    ):
        _write_queue_orphan(
            request_path,
            reason="terminal_claim_mismatch",
            observed={"terminal": terminal, "claim": claim},
        )
        raise AgentResponseError(
            "queued terminal claim identity does not match its request",
            raw_content=json.dumps(terminal),
            stage="orphan",
        )


def _validate_retryable_network_terminal(request_path: Path) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    identity = _queue_transaction_identity(request)
    if identity is None:
        return
    request_id = request["request_id"]
    path = request_path.with_name(f"{request_id}.network_error.json")
    raw_content = path.read_text(encoding="utf-8")
    try:
        terminal = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        _reject_invalid_network_terminal(
            request_path,
            observed=raw_content,
            raw_content=raw_content,
        )
        raise AssertionError("unreachable") from exc
    if not isinstance(terminal, dict):
        _reject_invalid_network_terminal(
            request_path,
            observed=terminal,
            raw_content=raw_content,
        )
    _validate_queue_terminal_identity(
        request_path,
        terminal,
        terminal_kind="network_error",
    )
    expected_fields = {
        *identity,
        "claim_id",
        "error_type",
        "error_message",
    }
    if (
        set(terminal) != expected_fields
        or terminal.get("error_type") not in {
            "NetworkUnavailable",
            "ClaimLeaseExpired",
            "RequestDeadlineExceeded",
        }
        or not isinstance(terminal.get("error_message"), str)
        or not terminal["error_message"]
    ):
        _reject_invalid_network_terminal(
            request_path,
            observed=terminal,
            raw_content=raw_content,
        )


def _reject_invalid_network_terminal(
    request_path: Path,
    *,
    observed: object,
    raw_content: str,
) -> None:
    _write_queue_orphan(
        request_path,
        reason="invalid_network_terminal",
        observed=observed,
    )
    raise AgentResponseError(
        "queued network terminal is invalid and cannot authorize a retry",
        raw_content=raw_content,
        stage="orphan",
    )


def _read_stable_response(path: Path, deadline: float, request_id: str) -> str:
    request_path = path.with_name(f"{request_id}.request.json")
    error_path = path.with_name(f"{request_id}.dispatch_error.json")
    network_error_path = path.with_name(f"{request_id}.network_error.json")
    orphan_path = path.with_name(f"{request_id}.orphan.json")
    previous_signature = None
    stable_since = None
    while time.monotonic() < deadline:
        terminal_paths = [
            terminal
            for terminal in (path, error_path, network_error_path, orphan_path)
            if terminal.is_file()
        ]
        if orphan_path in terminal_paths:
            raw_orphan = orphan_path.read_text(encoding="utf-8")
            raise AgentResponseError(
                "queued attempt is orphaned",
                raw_content=raw_orphan,
                stage="orphan",
            )
        if len(terminal_paths) > 1:
            _write_queue_orphan(
                request_path,
                reason="multiple_terminal_records",
                observed=[terminal.name for terminal in terminal_paths],
            )
            raise AgentResponseError(
                "queued attempt has multiple terminal records",
                raw_content=json.dumps([terminal.name for terminal in terminal_paths]),
                stage="orphan",
            )
        if network_error_path.is_file():
            _validate_retryable_network_terminal(request_path)
            raw_error = network_error_path.read_text(encoding="utf-8")
            try:
                error = json.loads(raw_error)
                message = str(error["error_message"])
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise AgentResponseError(
                    "queued agent returned an invalid network error",
                    raw_content=raw_error,
                    stage="network",
                ) from exc
            _validate_queue_terminal_identity(
                request_path,
                error,
                terminal_kind="network_error",
            )
            raise AgentResponseError(
                f"queued agent network attempt failed: {message}",
                raw_content=raw_error,
                stage="network",
            )
        if error_path.is_file():
            raw_error = error_path.read_text(encoding="utf-8")
            try:
                error = json.loads(raw_error)
                message = str(error["error_message"])
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise AgentResponseError(
                    "queued agent returned an invalid dispatch error",
                    raw_content=raw_error,
                    stage="dispatch",
                ) from exc
            _validate_queue_terminal_identity(
                request_path,
                error,
                terminal_kind="dispatch_error",
            )
            error_content = error.get("raw_content")
            usage = error.get("usage")
            raise AgentResponseError(
                f"queued agent dispatch failed: {message}",
                raw_content=(
                    error_content if isinstance(error_content, str) else raw_error
                ),
                usage=usage if isinstance(usage, dict) else {},
                stage="dispatch",
            )
        if path.is_file():
            stat = path.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
            if signature != previous_signature:
                previous_signature = signature
                stable_since = time.monotonic()
            elif stable_since is not None and time.monotonic() - stable_since >= 0.5:
                content = path.read_text(encoding="utf-8")
                current = path.stat()
                if signature == (current.st_size, current.st_mtime_ns):
                    return content
        time.sleep(0.1)
    raise TimeoutError(f"queued agent response timed out: {request_id}")


def _strip_json_fence(content: str) -> str:
    value = content.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        value = "\n".join(lines)
    return value.strip()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_sha256(value: object) -> str:
    if isinstance(value, str):
        raw = value.encode("utf-8")
    else:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_json_atomic(path: Path, data: object) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def _write_json_exclusive_atomic(path: Path, data: object) -> None:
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
