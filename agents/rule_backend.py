"""Deterministic clean-room proposal backends for protocol acceptance runs."""

from __future__ import annotations

import json
import hashlib
import inspect
import os
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agent_ahd.agents.agent_runner import AgentResponse


RULE_MUTATION_CATALOG_FILENAME = "rule_mutation_catalog.json"


@dataclass(frozen=True)
class MutationSpec:
    mutation_id: str
    operator: str
    target_symbol: str
    parameters: dict[str, Any]


class RuleControllerRunner:
    model = "rule-controller"
    reasoning_effort = "none"
    supports_durable_attempt_recovery = True

    def __init__(self, *, run_dir: str | Path, role: str = "controller") -> None:
        self.run_dir = Path(run_dir).resolve()
        self.role = role
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def complete_json(self, *, system_prompt, user_prompt, output_schema=None, logical_call_id=None):
        del system_prompt, output_schema
        context = json.loads(user_prompt)
        options = context["decision_catalog"]["candidate_options"]
        full_solver = [
            option
            for option in options
            if option.get("scope", {}).get("kind") == "full_solver"
        ]
        selectable = full_solver or options
        maximum = int(context["maximum_candidate_decisions"])
        selected_ids = [item["option_id"] for item in selectable[:maximum]]
        if len(selected_ids) < maximum:
            raise ValueError("rule catalog has fewer distinct options than the locked batch")
        payload = {
            "round_index": context["round_index"],
            "candidate_option_ids": selected_ids,
            "diagnostic_option_ids": [],
            "stop": False,
            "stop_reason": None,
        }
        self._append("rule_controller_decisions.jsonl", {
            "logical_call_id": logical_call_id,
            "selected_option_ids": selected_ids,
            "available_option_ids": [item["option_id"] for item in options],
        })
        raw = json.dumps(payload, sort_keys=True)
        return AgentResponse(payload, raw, {"total_tokens": 0})

    def assert_exhausted(self) -> None:
        return

    def _append(self, filename: str, payload: dict[str, Any]) -> None:
        with (self.run_dir / filename).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


class RuleMutationBackend:
    model = "rule-mutation"
    reasoning_effort = "none"
    supports_durable_attempt_recovery = True

    def __init__(
        self,
        *,
        run_dir: str | Path,
        role: str = "code",
        catalog_path: str | Path,
        catalog_sha256: str,
        catalog: dict[str, Any],
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.role = role
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.catalog_path = Path(catalog_path).resolve()
        self.catalog_sha256 = catalog_sha256
        self.catalog = catalog
        self._verify_catalog()
        self._implementation_calls = 0

    def complete_json(self, *, system_prompt, user_prompt, output_schema=None, logical_call_id=None):
        del system_prompt
        self._verify_catalog()
        projected = json.loads(user_prompt)
        required = list((output_schema or {}).get("required", ()))
        if required == ["hypothesis"]:
            scope = projected.get("edit_contract", {}).get("scope", {"kind": "full_solver", "symbols": []})
            payload = {
                "hypothesis": {
                    "target_problem": "The baseline trajectory leaves deterministic improvement unused.",
                    "planned_change": "Apply one typed deterministic mutation to the selected solver.",
                    "predicted_effects": {"mean_gap": "decrease"},
                    "regression_risks": ["The fixed mutation may not improve every instance."],
                    "ablation_scope": scope,
                }
            }
        else:
            self._implementation_calls += 1
            spec = self.propose_mutation(
                candidate_id=str(projected.get("candidate_id") or "unknown")
            )
            source_bundle = projected.get("source_bundle")
            if not isinstance(source_bundle, dict) or not isinstance(source_bundle.get("solver.py"), str):
                raise ValueError("rule backend requires a complete baseline source bundle")
            source = source_bundle["solver.py"]
            self._validate_mutation_spec(spec, source)
            materialized = self.materialize_mutation(spec, source)
            if materialized == source:
                raise ValueError("rule mutation did not change the baseline source")
            self._append("rule_mutations.jsonl", {
                "logical_call_id": logical_call_id,
                "mutation": asdict(spec),
                "source_origin": "current_prompt_baseline_only",
            })
            payload = {"solver_py": materialized, "helper_files": [], "delete_files": []}
        raw = json.dumps(payload, sort_keys=True)
        return AgentResponse(payload, raw, {"total_tokens": 0})

    def propose_mutation(self, *, candidate_id: str) -> MutationSpec:
        """Return a typed proposal without reading archives or candidate history."""
        return MutationSpec(
            mutation_id=f"rule-mutation-{self._implementation_calls}:{candidate_id}",
            operator="insert_class_attribute",
            target_symbol="SearchStrategy",
            parameters={"attribute": "rule_marker", "value": self._implementation_calls},
        )

    def _verify_catalog(self) -> None:
        if not self.catalog_path.is_file():
            raise RuntimeError("frozen clean-room rule catalog is missing")
        raw = self.catalog_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.catalog_sha256:
            raise RuntimeError("frozen clean-room rule catalog hash changed")
        try:
            loaded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("frozen clean-room rule catalog is invalid") from exc
        if loaded != self.catalog:
            raise RuntimeError("frozen clean-room rule catalog content changed")

    def _validate_mutation_spec(self, spec: MutationSpec, source: str) -> None:
        operators = self.catalog.get("operators")
        if not isinstance(operators, list) or len(operators) != 1:
            raise RuntimeError("frozen clean-room rule catalog operator set is invalid")
        operator = operators[0]
        if spec.operator != operator.get("operator"):
            raise ValueError("mutation operator is not allowed by the frozen catalog")
        if spec.target_symbol != operator.get("target_symbol"):
            raise ValueError("mutation target is not allowed by the frozen catalog")
        properties = operator.get("parameter_schema", {}).get("properties", {})
        attribute_schema = properties.get("attribute", {})
        value_schema = properties.get("value", {})
        if spec.parameters.get("attribute") != attribute_schema.get("const"):
            raise ValueError("mutation attribute is not allowed by the frozen catalog")
        value = spec.parameters.get("value")
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < value_schema.get("minimum", 1)
            or value > value_schema.get("maximum", 1_000_000)
        ):
            raise ValueError("mutation value is outside the frozen catalog range")
        if source.count("class SearchStrategy:") != 1:
            raise ValueError("mutation static precondition failed for SearchStrategy")

    @staticmethod
    def materialize_mutation(spec: MutationSpec, source: str) -> str:
        if spec.operator != "insert_class_attribute" or spec.target_symbol != "SearchStrategy":
            raise ValueError("unsupported rule mutation")
        attribute = str(spec.parameters["attribute"])
        value = spec.parameters["value"]
        marker = f"class SearchStrategy:\n    {attribute} = {value!r}"
        return re.sub(r"class SearchStrategy:", marker, source, count=1)

    def assert_exhausted(self) -> None:
        return

    def _append(self, filename: str, payload: dict[str, Any]) -> None:
        with (self.run_dir / filename).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def clean_room_rule_catalog() -> dict[str, Any]:
    materializer_source = inspect.getsource(RuleMutationBackend.materialize_mutation)
    return {
        "version": 1,
        "catalog_id": "clean_room_rule_mutation_v1",
        "provenance": {
            "construction": "hand_authored_from_clean_baseline_contract",
            "allowed_design_inputs": [
                "baseline_solver",
                "problem_contract",
                "generic_operator_allowlist",
            ],
            "history_inputs": [],
            "forbidden_inputs": [
                "codex_responses",
                "historical_candidates",
                "historical_diffs",
                "archives",
                "ood_results",
                "replay_tapes",
            ],
        },
        "input_allowlist": {
            "hypothesis": ["edit_contract"],
            "proposal": ["candidate_id"],
            "materialization": ["source_bundle/solver.py"],
        },
        "operators": [
            {
                "operator": "insert_class_attribute",
                "target_symbol": "SearchStrategy",
                "parameter_schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["attribute", "value"],
                    "properties": {
                        "attribute": {"const": "rule_marker"},
                        "value": {"type": "integer", "minimum": 1, "maximum": 1_000_000},
                    },
                },
                "static_preconditions": [
                    {
                        "kind": "exact_source_occurrence",
                        "text": "class SearchStrategy:",
                        "count": 1,
                    }
                ],
            }
        ],
        "materializer": {
            "implementation": "RuleMutationBackend.materialize_mutation",
            "sha256": hashlib.sha256(materializer_source.encode("utf-8")).hexdigest(),
        },
    }


def freeze_clean_room_rule_catalog(
    run_dir: str | Path,
) -> tuple[Path, str, dict[str, Any]]:
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / RULE_MUTATION_CATALOG_FILENAME
    catalog = clean_room_rule_catalog()
    raw = json.dumps(catalog, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected_hash = hashlib.sha256(raw).hexdigest()

    if not path.exists():
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)

    if not path.is_file() or path.read_bytes() != raw:
        raise RuntimeError("frozen clean-room rule catalog does not match this runtime")
    return path, expected_hash, catalog
