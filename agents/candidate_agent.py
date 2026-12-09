from __future__ import annotations

import difflib
import hashlib
import json
import shutil
import ast
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

from agent_ahd.agents.agent_runner import (
    AgentResponse,
    AgentResponseError,
    AgentRunner,
)
from agent_ahd.core.agent_protocol import InfrastructureFailure
from agent_ahd.core.code_checks import (
    changed_symbols_in_scope,
    check_scope_tree_change,
)
from agent_ahd.core.prompt_projection import (
    PROMPT_PROJECTION_VERSION,
    canonical_prompt,
)
from agent_ahd.core.research_records import (
    MechanismHypothesis,
    PREDICTABLE_METRICS,
    PREDICTION_DIRECTIONS,
    PlannerDecision,
    InheritanceChannel,
    ScopeSpec,
    SearchAction,
)
from agent_ahd.core.source_scope import build_source_exposure, locate_symbol
from agent_ahd.core.search_state import SolverNode


GENERATED_ARTIFACT_NAMES = {
    "agent_response.json",
    "auxiliary_mechanism.json",
    "baseline_train_result.json",
    "baseline_validation_result.json",
    "candidate.diff",
    "candidate_commit.json",
    "candidate_manifest.json",
    "evaluation.json",
    "generation_context.json",
    "generation_error.json",
    "hypothesis_response.json",
    "hypothesis_attempt.json",
    "implementation_attempt.json",
    "mechanism_transfer_record.json",
    "planner_decision.json",
    "reference.diff",
    "source_exposure.json",
    "stage_journal.json",
    "train_evaluation_attempt.json",
    "train_evaluation_receipt.json",
}

HYPOTHESIS_AGENT_SYSTEM_PROMPT = (
    "You are the code agent at the preregistration stage of one automated solver "
    "experiment. Read only the provided source exposure and locked objective facts. Return exactly "
    "this JSON shape with no extra fields: "
    '{"hypothesis": {"target_problem": "...", "planned_change": "...", "predicted_effects": '
    '{"mean_gap": "decrease"}, "regression_risks": ["..."], '
    '"ablation_scope": {"kind": "full_solver", "symbols": []}}}. '
    "predicted_effects must be an object whose keys are chosen from mean_gap, "
    "tail_gap, worst_gap, runtime_sec and whose values are decrease or increase. "
    "ablation_scope must be an object: use full_solver with an empty symbols list, "
    "or symbol_set with one or more source symbols allowed by the experiment scope. "
    "The ablation_scope is also an implementation boundary: include every symbol "
    "you will edit. If new helpers or caller signature changes are needed, choose "
    "full_solver when allowed; otherwise redesign the change within the given symbols. "
    "Do not write code or return files yet."
)
CODE_AGENT_SYSTEM_PROMPT = (
    "You are the code agent at the implementation stage of one preregistered "
    "automated solver experiment. Implement exactly the locked hypothesis. Return "
    "the exact JSON shape required by the supplied response schema. Full-source "
    "channels return solver_py/helper_files/delete_files; local-source channels "
    "return only symbol_replacements. Preserve every untouched helper and caller. "
    "Do not introduce names outside the locked ablation_scope. "
    "Do not return a hypothesis, patch, or commentary."
)
@dataclass(frozen=True)
class CandidateWorkspace:
    candidate_id: str
    root: Path
    solver_path: Path


@dataclass(frozen=True)
class CandidateArtifact:
    candidate_id: str
    baseline_sha256: str
    comparison_sha256: str
    comparison_label: str
    comparison_file_sha256: dict[str, str]
    source_sha256: str
    file_sha256: dict[str, str]
    changed: bool
    diff: str


def build_planner_candidate_task(
    *,
    decision: PlannerDecision,
    candidate_id: str,
    workspace: Path,
    problem_context: str,
    observations: dict[str, object],
    target_cluster_context: dict[str, object],
    auxiliary_mechanism: dict | None,
    resource_facts: dict | None = None,
    research_guidance: dict | None = None,
) -> str:
    """Build the code-agent task after the controller decision is locked."""
    selected_observations = {
        observation_id: _generation_observation(
            decision,
            observations[observation_id],
        )
        for observation_id in decision.generation_context_ids
    }
    context = {
        "decision_id": decision.decision_id,
        "action": decision.action.value,
        "scope": {
            "kind": decision.scope.kind,
            "symbols": list(decision.scope.symbols),
        },
        "target_cluster_ids": list(decision.target_cluster_ids),
        "observations": selected_observations,
        "target_clusters": target_cluster_context,
    }
    if auxiliary_mechanism is not None:
        if decision.inheritance_channel == InheritanceChannel.MECHANISM_ONLY:
            _reject_code_bearing_mechanism(auxiliary_mechanism)
        context["auxiliary_mechanism"] = auxiliary_mechanism

    exposure = build_source_exposure(
        workspace,
        scope=decision.scope,
        channel=decision.inheritance_channel,
    )
    context["inheritance"] = exposure.to_record()
    source_bundle = exposure.source_bundle

    if decision.inheritance_channel == InheritanceChannel.LOCAL_SOURCE:
        source_instruction = (
            "Only the editable symbols and their read-only dependency closure are "
            "included. Return replacements only for the explicitly editable symbols."
        )
        bundle_label = "Scoped source bundle"
        final_instruction = (
            "Do not reconstruct or return the complete parent source. The deterministic "
            "program applies validated symbol replacements to the hidden parent tree."
        )
    elif decision.inheritance_channel == InheritanceChannel.MECHANISM_ONLY:
        source_instruction = (
            "The source bundle is the stable skeleton, not the mechanism source. "
            "Reimplement only the transfer-qualified mechanism record."
        )
        bundle_label = "Stable skeleton source bundle"
        final_instruction = (
            "Do not infer or reproduce source statements, variable names, or control "
            "flow from the mechanism's original candidate."
        )
    elif decision.inheritance_channel == InheritanceChannel.INDEPENDENT:
        source_instruction = (
            "The source bundle is the stable skeleton. Create an independent design "
            "without access to the current champion or its mechanism implementation."
        )
        bundle_label = "Stable skeleton source bundle"
        final_instruction = "Return a complete executable solver derived from this skeleton."
    elif decision.action == SearchAction.DIVERSIFY:
        source_instruction = (
            "solver.py contains only the complete baseline solver. Create an independent "
            "solver design from the problem contract and objective facts below."
        )
        bundle_label = "Complete editable source bundle"
        final_instruction = "Return a complete executable solver."
    elif decision.action == SearchAction.CROSS:
        source_instruction = (
            "solver.py contains the complete main source. Integrate only the validated "
            "auxiliary mechanism supplied in the locked context."
        )
        bundle_label = "Complete editable source bundle"
        final_instruction = "Return a complete executable solver."
    elif decision.action == SearchAction.ABLATE:
        source_instruction = (
            "solver.py contains the evaluated mechanism-on solver. Remove only the "
            "registered mechanism within the locked ablation scope."
        )
        bundle_label = "Complete editable source bundle"
        final_instruction = "Return a complete executable solver."
    else:
        source_instruction = (
            "solver.py contains the complete selected source. Implement the locked "
            "experiment without changing its research question."
        )
        bundle_label = "Complete editable source bundle"
        final_instruction = "Return a complete executable solver."

    experiment = {
        key: value
        for key, value in context.items()
        if key not in {"observations", "target_clusters", "inheritance"}
    }
    return canonical_prompt({
        "projection_version": PROMPT_PROJECTION_VERSION,
        "role": "hypothesis",
        "candidate_id": candidate_id,
        "problem_facts": {"contract": problem_context},
        "resource_facts": resource_facts or {},
        **({"research_guidance": research_guidance} if research_guidance is not None else {}),
        "experiment": experiment,
        "target_failures": target_cluster_context,
        "evidence": selected_observations,
        "edit_contract": {
            "scope": {
                "kind": decision.scope.kind,
                "symbols": list(decision.scope.symbols),
            },
            "inheritance": exposure.to_record(),
            "target_symbols": list(exposure.editable_symbols),
            "dependency_symbols": list(exposure.dependency_symbols),
            "source_label": bundle_label,
        },
        "source_bundle": source_bundle,
        "instructions": [
            source_instruction,
            final_instruction,
            (
                "The evaluator, datasets, metric, budget, and locked context "
                "are external and immutable."
            ),
        ],
    })


def _reject_code_bearing_mechanism(value: object, path: str = "mechanism") -> None:
    forbidden_keys = {
        "diff",
        "patch",
        "source",
        "source_code",
        "solver_code",
        "code",
        "control_flow",
        "validated_diff",
        "mechanism_source",
    }
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).lower()
            if normalized in forbidden_keys:
                raise ValueError(f"code-bearing mechanism field is forbidden: {path}.{key}")
            _reject_code_bearing_mechanism(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_code_bearing_mechanism(item, f"{path}[{index}]")


def _generation_observation(
    decision: PlannerDecision,
    observation: object,
) -> object:
    if (
        decision.action != SearchAction.DIVERSIFY
        or not isinstance(observation, dict)
        or observation.get("kind") != "failure_cluster"
    ):
        return observation

    values = observation.get("values", {})
    public_values = {
        key: values[key]
        for key in ("cluster_id", "instance_ids", "family_ids", "split")
        if key in values
    }
    cluster_id = public_values.get("cluster_id", "failure cluster")
    instance_count = len(public_values.get("instance_ids", ()))
    return {
        "kind": "failure_cluster",
        "statement": f"{cluster_id} contains {instance_count} difficult instances.",
        "values": public_values,
    }


def build_code_implementation_task(
    task: str,
    hypothesis: MechanismHypothesis | None,
    decision: PlannerDecision | None = None,
) -> str:
    try:
        projected = json.loads(task)
    except (TypeError, json.JSONDecodeError):
        projected = None
    if (
        isinstance(projected, dict)
        and projected.get("projection_version") == PROMPT_PROJECTION_VERSION
        and projected.get("role") == "hypothesis"
    ):
        local_source = (
            decision is not None
            and decision.inheritance_channel == InheritanceChannel.LOCAL_SOURCE
        )
        output_instruction = (
            "Return symbol_replacements only for the editable symbols required by "
            "the response schema. Do not return solver_py or reconstruct the hidden "
            "parent."
            if local_source
            else "Return solver_py, helper_files, and delete_files exactly as required "
            "by the response schema."
        )
        locked_hypothesis = None
        if hypothesis is not None:
            locked_hypothesis = {
                "hypothesis_id": hypothesis.hypothesis_id,
                "target_cluster_ids": list(hypothesis.target_cluster_ids),
                "planned_change": hypothesis.planned_change,
                "predicted_effects": hypothesis.predicted_effects,
                "regression_risks": list(hypothesis.regression_risks),
                "ablation_scope": {
                    "kind": hypothesis.ablation_scope.kind,
                    "symbols": list(hypothesis.ablation_scope.symbols),
                },
            }
        payload = {
            "projection_version": PROMPT_PROJECTION_VERSION,
            "role": "implementation",
            "candidate_id": projected.get("candidate_id"),
            "problem_facts": projected.get("problem_facts"),
            "resource_facts": projected.get("resource_facts", {}),
            "locked_hypothesis": locked_hypothesis,
            "edit_contract": projected.get("edit_contract"),
            "source_bundle": projected.get("source_bundle"),
            "output_contract": [
                "Implement only the locked experiment.",
                output_instruction,
                "Do not return a hypothesis, patch, commentary, or a semantic no-op.",
            ],
        }
        experiment = projected.get("experiment")
        if "research_guidance" in projected:
            payload["implementation_guidance"] = {
                "skills": projected["research_guidance"]["skills"],
                "note": "Implement the locked hypothesis with the supplied resource contract; do not introduce a different experiment.",
            }
        if isinstance(experiment, dict) and "auxiliary_mechanism" in experiment:
            payload["auxiliary_mechanism"] = experiment["auxiliary_mechanism"]
        return canonical_prompt(payload)
    if hypothesis is None:
        return task
    output_instruction = (
        "Return symbol_replacements only for the editable symbols required by the "
        "response schema. Do not return solver_py or reconstruct the hidden parent."
        if decision is not None
        and decision.inheritance_channel == InheritanceChannel.LOCAL_SOURCE
        else "Return solver_py, helper_files, and delete_files exactly as required by "
        "the response schema."
    )
    return f"""{task}

The following hypothesis was preregistered before source editing and is now locked:
{json.dumps({
    "hypothesis_id": hypothesis.hypothesis_id,
    "target_cluster_ids": list(hypothesis.target_cluster_ids),
    "planned_change": hypothesis.planned_change,
    "predicted_effects": hypothesis.predicted_effects,
    "regression_risks": list(hypothesis.regression_risks),
    "ablation_scope": {
        "kind": hypothesis.ablation_scope.kind,
        "symbols": list(hypothesis.ablation_scope.symbols),
    },
}, indent=2, sort_keys=True)}

Implement only this locked experiment. {output_instruction}
Do not return a hypothesis.
"""


def apply_code_agent_response(
    workspace: Path,
    payload: dict,
    *,
    decision: PlannerDecision | None = None,
) -> tuple[Path, ...]:
    if (
        decision is not None
        and decision.inheritance_channel == InheritanceChannel.LOCAL_SOURCE
    ):
        return _apply_symbol_replacements(workspace, payload, decision)
    required = {"solver_py", "helper_files", "delete_files"}
    unknown = set(payload) - required
    if unknown:
        raise ValueError(f"unknown code implementation fields: {sorted(unknown)}")
    missing = required - set(payload)
    if missing:
        raise ValueError(f"missing code implementation fields: {sorted(missing)}")
    solver_source = payload["solver_py"]
    helper_files = payload["helper_files"]
    if not isinstance(solver_source, str):
        raise ValueError("solver_py must be a string")
    if not isinstance(helper_files, list):
        raise ValueError("helper_files must be a list")
    files = {"solver.py": solver_source}
    for helper in helper_files:
        if not isinstance(helper, dict) or set(helper) != {"path", "content"}:
            raise ValueError("each helper file requires only path and content")
        path = helper["path"]
        content = helper["content"]
        if not isinstance(path, str) or not isinstance(content, str):
            raise ValueError("helper file paths and contents must be strings")
        if path in files:
            raise ValueError(f"duplicate code-agent output path: {path}")
        files[path] = content
    written = []
    root = workspace.resolve()
    delete_files = payload["delete_files"]
    if not isinstance(delete_files, list):
        raise ValueError("delete_files must be a list")
    delete_paths = [
        _safe_python_output_path(relative_name, root)
        for relative_name in delete_files
    ]
    if {path.as_posix() for path in delete_paths} & set(files):
        raise ValueError("a code response cannot write and delete the same file")
    for relative in delete_paths:
        if relative.as_posix() == "solver.py":
            raise ValueError("solver.py cannot be deleted")
        destination = (root / relative).resolve()
        if not destination.is_file():
            raise ValueError(f"cannot delete missing helper: {relative.as_posix()}")
        destination.unlink()
    for relative_name, content in sorted(files.items()):
        if not isinstance(relative_name, str) or not isinstance(content, str):
            raise ValueError("code-agent file names and contents must be strings")
        relative = _safe_python_output_path(relative_name, root)
        destination = (root / relative).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
        written.append(destination)
    return tuple(written)


def build_code_implementation_schema(
    decision: PlannerDecision | None = None,
) -> dict:
    if (
        decision is not None
        and decision.inheritance_channel == InheritanceChannel.LOCAL_SOURCE
    ):
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["symbol_replacements"],
            "properties": {
                "symbol_replacements": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["symbol", "source"],
                        "properties": {
                            "symbol": {
                                "type": "string",
                                "enum": list(decision.scope.symbols),
                            },
                            "source": {"type": "string"},
                        },
                    },
                }
            },
        }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["solver_py", "helper_files", "delete_files"],
        "properties": {
            "solver_py": {"type": "string"},
            "helper_files": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["path", "content"],
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                },
            },
            "delete_files": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
    }


def _safe_python_output_path(relative_name: object, root: Path) -> Path:
    if not isinstance(relative_name, str):
        raise ValueError("code-agent file names must be strings")
    relative = Path(relative_name)
    destination = (root / relative).resolve()
    if (
        relative.is_absolute()
        or relative.suffix != ".py"
        or ".." in relative.parts
        or not destination.is_relative_to(root)
    ):
        raise ValueError(f"unsafe code-agent output path: {relative_name}")
    return relative


def _hypothesis_metrics(task: str | None):
    metric = json.loads(task).get("resource_facts", {}).get("metric", {}) if task else {}
    suffix = "gap" if metric.get("name", "optimality_gap") == "optimality_gap" else "score"
    return {"mean_"+suffix, "tail_"+suffix, "worst_"+suffix, "runtime_sec"}


def hypothesis_system_prompt(task: str):
    if "mean_score" in _hypothesis_metrics(task):
        return HYPOTHESIS_AGENT_SYSTEM_PROMPT.replace("mean_gap", "mean_score").replace("tail_gap", "tail_score").replace("worst_gap", "worst_score")
    return HYPOTHESIS_AGENT_SYSTEM_PROMPT


def request_code_hypothesis(
    runner: AgentRunner,
    *,
    task: str,
    decision: PlannerDecision,
    source_symbols: tuple[str, ...],
    logical_call_id: str | None = None,
) -> tuple[MechanismHypothesis | None, AgentResponse | None]:
    if decision.action in {SearchAction.ABLATE, SearchAction.RETEST}:
        return None, None
    call_kwargs = {}
    if getattr(runner, "protocol_runner", False):
        call_kwargs["response_validator"] = (
            lambda response: parse_code_hypothesis_response(decision, response, task=task)
        )
    response = runner.complete_json(
        system_prompt=hypothesis_system_prompt(task),
        user_prompt=task,
        output_schema=build_code_hypothesis_schema(
            decision,
            source_symbols=source_symbols,
            task=task,
        ),
        logical_call_id=logical_call_id,
        **call_kwargs,
    )
    return parse_code_hypothesis_response(decision, response, task=task), response


def parse_code_hypothesis_response(
    decision: PlannerDecision,
    response: AgentResponse,
    *, task: str | None = None,
) -> MechanismHypothesis:
    try:
        unknown = set(response.payload) - {"hypothesis"}
        if unknown:
            raise ValueError(f"unknown code hypothesis fields: {sorted(unknown)}")
        hypothesis = _parse_code_hypothesis(decision, response.payload)
        if hypothesis is None:
            raise ValueError("code agent did not return a mechanism hypothesis")
        if task and set(hypothesis.predicted_effects) - _hypothesis_metrics(task):
            raise ValueError("hypothesis prediction units differ from the locked metric")
    except (KeyError, TypeError, ValueError) as exc:
        raise AgentResponseError(
            f"invalid code hypothesis response: {type(exc).__name__}: {exc}",
            raw_content=response.raw_content,
            usage=response.usage,
            stage="response_validation",
            payload=response.payload,
        ) from exc
    return hypothesis


def build_code_hypothesis_schema(
    decision: PlannerDecision,
    *,
    source_symbols: tuple[str, ...],
    task: str | None = None,
) -> dict:
    allowed_symbols = sorted(set(
        source_symbols
        if decision.scope.kind == "full_solver"
        else decision.scope.symbols
    ))
    scope_branches = []
    if decision.scope.kind == "full_solver":
        scope_branches.append({
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "symbols"],
            "properties": {
                "kind": {"type": "string", "const": "full_solver"},
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 0,
                },
            },
        })
    scope_branches.append({
        "type": "object",
        "additionalProperties": False,
        "required": ["kind", "symbols"],
        "properties": {
            "kind": {"type": "string", "const": "symbol_set"},
            "symbols": {
                "type": "array",
                "items": {"type": "string", "enum": allowed_symbols},
                "minItems": 1,
            },
        },
    })
    metrics = sorted(_hypothesis_metrics(task))
    directions = sorted(PREDICTION_DIRECTIONS)
    effect_branches = []
    for mask in range(1, 1 << len(metrics)):
        selected = [
            metric for index, metric in enumerate(metrics) if mask & (1 << index)
        ]
        effect_branches.append({
            "type": "object",
            "additionalProperties": False,
            "required": selected,
            "properties": {
                metric: {"type": "string", "enum": directions}
                for metric in selected
            },
        })
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["hypothesis"],
        "properties": {
            "hypothesis": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "target_problem",
                    "planned_change",
                    "predicted_effects",
                    "regression_risks",
                    "ablation_scope",
                ],
                "properties": {
                    "target_problem": {"type": "string"},
                    "planned_change": {"type": "string"},
                    "predicted_effects": {"anyOf": effect_branches},
                    "regression_risks": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "ablation_scope": {"anyOf": scope_branches},
                },
            },
        },
    }


def request_code_implementation(
    runner: AgentRunner,
    *,
    task: str,
    workspace: Path,
    hypothesis: MechanismHypothesis | None,
    decision: PlannerDecision | None = None,
    logical_call_id: str | None = None,
) -> tuple[tuple[Path, ...], AgentResponse]:
    response = request_code_implementation_response(
        runner,
        task=task,
        hypothesis=hypothesis,
        decision=decision,
        logical_call_id=logical_call_id,
        validation_workspace=workspace,
    )
    written = apply_code_implementation_response(
        workspace,
        response,
        decision=decision,
    )
    return written, response


def request_code_implementation_response(
    runner: AgentRunner,
    *,
    task: str,
    hypothesis: MechanismHypothesis | None,
    decision: PlannerDecision | None = None,
    logical_call_id: str | None = None,
    validation_workspace: Path | None = None,
) -> AgentResponse:
    implementation_task = build_code_implementation_task(
        task,
        hypothesis,
        decision,
    )
    call_kwargs = {}
    if getattr(runner, "protocol_runner", False):
        if validation_workspace is None:
            raise ValueError(
                "protocol implementation calls require a validation workspace"
            )
        call_kwargs["response_validator"] = lambda response: (
            validate_code_implementation_response(
                validation_workspace,
                response,
                decision=decision,
                hypothesis=hypothesis,
            )
        )
    response = runner.complete_json(
        system_prompt=CODE_AGENT_SYSTEM_PROMPT,
        user_prompt=implementation_task,
        output_schema=build_code_implementation_schema(decision),
        logical_call_id=logical_call_id,
        **call_kwargs,
    )
    return response


def validate_code_implementation_response(
    workspace: Path,
    response: AgentResponse,
    *,
    decision: PlannerDecision | None = None,
    hypothesis: MechanismHypothesis | None = None,
) -> None:
    source_root = workspace.resolve()
    if not source_root.is_dir():
        raise InfrastructureFailure(
            "candidate validation workspace does not exist",
            reason_kind="candidate_workspace_missing",
        )
    try:
        with tempfile.TemporaryDirectory(prefix="agent-ahd-validation-") as tmp:
            validation_root = Path(tmp) / "workspace"
            shutil.copytree(
                source_root,
                validation_root,
                ignore=shutil.ignore_patterns(
                    "versions",
                    ".candidate-stage-*",
                    "__pycache__",
                ),
            )
            apply_code_implementation_response(
                validation_root,
                response,
                decision=decision,
            )
            for path in sorted(validation_root.rglob("*.py")):
                from agent_ahd.core.implementation_preflight import validate_implementation_source
                validate_implementation_source(path.read_text(encoding="utf-8"),
                                               filename=path.relative_to(validation_root).as_posix())
            decision_scope = (
                decision.scope if decision is not None else ScopeSpec("full_solver")
            )
            scope_result = check_scope_tree_change(
                source_root,
                validation_root,
                decision_scope,
            )
            if not scope_result.valid:
                raise ValueError(
                    scope_result.error_message
                    or scope_result.error_type
                    or "implementation exceeds the decision scope"
                )
            locked_scope = (
                hypothesis.ablation_scope
                if hypothesis is not None
                else decision_scope
            )
            if hypothesis is not None:
                hypothesis_scope_result = check_scope_tree_change(
                    source_root,
                    validation_root,
                    locked_scope,
                )
                if not hypothesis_scope_result.valid:
                    raise ValueError(
                        hypothesis_scope_result.error_message
                        or hypothesis_scope_result.error_type
                        or "implementation exceeds the locked hypothesis scope"
                    )
            if not changed_symbols_in_scope(
                source_root,
                validation_root,
                locked_scope,
            ):
                raise ValueError("implementation is a semantic no-op")
    except InfrastructureFailure:
        raise
    except SyntaxError as exc:
        raise AgentResponseError(
            f"invalid code implementation response: SyntaxError: {exc}",
            raw_content=response.raw_content,
            usage=response.usage,
            stage="response_application",
            payload=response.payload,
        ) from exc
    except (TypeError, ValueError) as exc:
        raise AgentResponseError(
            f"invalid code implementation response: {type(exc).__name__}: {exc}",
            raw_content=response.raw_content,
            usage=response.usage,
            stage="response_application",
            payload=response.payload,
        ) from exc
    except OSError as exc:
        raise InfrastructureFailure(
            f"candidate validation workspace failed: {type(exc).__name__}: {exc}",
            reason_kind="candidate_workspace_io_error",
        ) from exc


def apply_code_implementation_response(
    workspace: Path,
    response: AgentResponse,
    *,
    decision: PlannerDecision | None = None,
) -> tuple[Path, ...]:
    try:
        written = apply_code_agent_response(
            workspace,
            response.payload,
            decision=decision,
        )
    except OSError as exc:
        raise InfrastructureFailure(
            f"candidate response application failed: {type(exc).__name__}: {exc}",
            reason_kind="candidate_workspace_io_error",
        ) from exc
    except (SyntaxError, TypeError, ValueError) as exc:
        raise AgentResponseError(
            f"invalid code implementation response: {type(exc).__name__}: {exc}",
            raw_content=response.raw_content,
            usage=response.usage,
            stage="response_application",
            payload=response.payload,
        ) from exc
    return written


def _apply_symbol_replacements(
    workspace: Path,
    payload: dict,
    decision: PlannerDecision,
) -> tuple[Path, ...]:
    if set(payload) != {"symbol_replacements"}:
        raise ValueError("local_source response requires only symbol_replacements")
    replacements = payload["symbol_replacements"]
    if not isinstance(replacements, list) or not replacements:
        raise ValueError("symbol_replacements must be a non-empty list")
    allowed = set(decision.scope.symbols)
    parsed = []
    seen = set()
    for item in replacements:
        if not isinstance(item, dict) or set(item) != {"symbol", "source"}:
            raise ValueError("each symbol replacement requires symbol and source")
        symbol = item["symbol"]
        source = item["source"]
        if symbol not in allowed:
            raise ValueError(f"symbol replacement exceeds scope: {symbol}")
        if symbol in seen:
            raise ValueError(f"duplicate symbol replacement: {symbol}")
        if not isinstance(source, str):
            raise ValueError("symbol replacement source must be a string")
        tree = ast.parse(textwrap.dedent(source))
        definitions = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        if len(definitions) != 1 or definitions[0].name != symbol.rsplit(".", 1)[-1]:
            raise ValueError(f"replacement does not define exactly {symbol}")
        block = locate_symbol(workspace, symbol)
        parsed.append((block, source))
        seen.add(symbol)

    by_file: dict[str, list[tuple[object, str]]] = {}
    for block, source in parsed:
        by_file.setdefault(block.relative_path, []).append((block, source))
    written = []
    for relative, items in sorted(by_file.items()):
        path = workspace.resolve() / relative
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for block, source in sorted(
            items,
            key=lambda item: item[0].start_line,
            reverse=True,
        ):
            original_first = lines[block.start_line - 1]
            indent = original_first[: len(original_first) - len(original_first.lstrip())]
            replacement = source if source.startswith(indent) else textwrap.indent(
                textwrap.dedent(source),
                indent,
            )
            if not replacement.endswith("\n"):
                replacement += "\n"
            lines[block.start_line - 1 : block.end_line] = replacement.splitlines(
                keepends=True
            )
        path.write_text("".join(lines), encoding="utf-8")
        written.append(path)
    return tuple(written)


def _parse_code_hypothesis(
    decision: PlannerDecision,
    payload: dict,
) -> MechanismHypothesis | None:
    raw = payload.get("hypothesis")
    if decision.action in {SearchAction.ABLATE, SearchAction.RETEST}:
        if raw is not None:
            raise ValueError(f"{decision.action.value} cannot register a new hypothesis")
        return None
    if not isinstance(raw, dict):
        raise ValueError("code agent response requires a hypothesis object")
    unknown = set(raw) - {
        "target_problem",
        "planned_change",
        "predicted_effects",
        "regression_risks",
        "ablation_scope",
    }
    if unknown:
        raise ValueError(f"unknown hypothesis fields: {sorted(unknown)}")
    if not isinstance(raw.get("predicted_effects"), dict):
        raise ValueError("predicted_effects must be an object")
    if not isinstance(raw.get("ablation_scope"), dict):
        raise ValueError("ablation_scope must be an object")
    if not isinstance(raw.get("target_problem"), str) or not raw[
        "target_problem"
    ].strip():
        raise ValueError("target_problem must be a non-empty string")
    hypothesis = MechanismHypothesis(
        hypothesis_id=f"hypothesis:{decision.decision_id}",
        target_cluster_ids=decision.target_cluster_ids,
        target_problem=str(raw["target_problem"]),
        planned_change=str(raw["planned_change"]),
        predicted_effects={
            str(key): str(value)
            for key, value in dict(raw["predicted_effects"]).items()
        },
        regression_risks=tuple(str(value) for value in raw.get("regression_risks", ())),
        ablation_scope=ScopeSpec.from_dict(raw["ablation_scope"]),
    )
    if not _scope_contains(decision.scope, hypothesis.ablation_scope):
        raise ValueError("code-agent ablation scope exceeds the planner decision scope")
    return hypothesis


def _scope_contains(container: ScopeSpec, contained: ScopeSpec) -> bool:
    if container.kind == "full_solver":
        return True
    if contained.kind == "full_solver":
        return False
    return set(contained.symbols) <= set(container.symbols)


def prepare_search_candidate_workspace(
    *,
    run_dir: str | Path,
    node: SolverNode,
    baseline_path: str | Path,
    primary_solver_path: str | Path | None = None,
    primary_result: dict | None = None,
    reference_solver_path: str | Path | None = None,
    reference_result: dict | None = None,
    write_reference_diff: bool = True,
    inheritance_channel: InheritanceChannel = InheritanceChannel.FULL_SOURCE,
    source_origin_id: str | None = None,
) -> CandidateWorkspace:
    run_path = Path(run_dir).resolve()
    baseline = Path(baseline_path).resolve()
    solver_path = (run_path / node.solver_relpath).resolve()
    if not solver_path.is_relative_to(run_path):
        raise ValueError(f"solver path escapes run directory: {solver_path}")
    if solver_path.parent.exists():
        raise FileExistsError(f"candidate workspace already exists: {solver_path.parent}")
    if not baseline.is_file():
        raise FileNotFoundError(baseline)

    if node.primary_parent_id is None:
        if primary_solver_path is not None or primary_result is not None:
            raise ValueError("fresh nodes cannot have primary-parent artifacts")
        source = baseline
    else:
        if primary_solver_path is None or primary_result is None:
            raise ValueError("inherited nodes require primary-parent artifacts")
        source = Path(primary_solver_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)

    has_reference = node.reference_node_id is not None
    supplied_reference_parts = (
        reference_solver_path is not None,
        reference_result is not None,
    )
    if (has_reference and not all(supplied_reference_parts)) or (
        not has_reference and any(supplied_reference_parts)
    ):
        raise ValueError("reference id, source, and result must be provided together")

    solver_path.parent.mkdir(parents=True)
    if node.primary_parent_id is not None and source.name == "solver.py":
        _copy_candidate_sources(source.parent, solver_path.parent)
    else:
        shutil.copy2(source, solver_path)
    context = {
        "node_id": node.node_id,
        "round_index": node.round_index,
        "generation_mode": node.generation_mode,
        "inheritance_channel": inheritance_channel.value,
        "source_origin_id": source_origin_id,
        "primary_parent_id": node.primary_parent_id,
        "reference_node_id": node.reference_node_id,
        "primary_result": primary_result,
        "reference_result": reference_result,
        "baseline_sha256": _sha256(baseline.read_bytes()),
    }
    (solver_path.parent / "generation_context.json").write_text(
        json.dumps(context, indent=2),
        encoding="utf-8",
    )

    if has_reference and write_reference_diff:
        reference = Path(reference_solver_path).resolve()
        if not reference.is_file():
            raise FileNotFoundError(reference)
        (solver_path.parent / "reference.diff").write_text(
            _source_tree_diff(
                baseline,
                CandidateWorkspace(
                    candidate_id=f"reference/{node.reference_node_id}",
                    root=reference.parent,
                    solver_path=reference,
                ),
                comparison_label="baseline",
            ),
            encoding="utf-8",
        )

    return CandidateWorkspace(
        candidate_id=node.node_id,
        root=solver_path.parent,
        solver_path=solver_path,
    )


def build_search_agent_task(
    node: SolverNode,
    workspace: CandidateWorkspace,
    problem_context: str | None = None,
) -> str:
    if node.primary_parent_id is None:
        source_description = "solver.py contains the complete baseline solver."
    else:
        source_description = (
            "solver.py contains the complete primary-parent solver. "
            "generation_context.json contains its measured result."
        )

    if "redesign" in node.generation_mode:
        scope = (
            "You may preserve, replace, or reorganize internal solver logic and control flow. "
            "Choose the concrete algorithmic change yourself after reading the whole solver."
        )
    else:
        scope = (
            "Improve the complete solver from its current state. Choose the concrete "
            "algorithmic change and its location yourself after reading the whole solver."
        )

    reference = ""
    if node.reference_node_id is not None:
        reference = """
reference.diff is a read-only, machine-generated diff from the common baseline to
one solver in another search branch. generation_context.json contains that solver's
measured result. Use it only as optional factual reference; solver.py remains the
primary parent that this child descends from.
"""

    legacy_task = f"""Design one complete solver candidate for the TSP task.

{source_description}
Read the entire solver before editing it. {scope}
{reference}
Edit only files inside this candidate directory and leave a complete executable
solver in solver.py. Do not edit generation_context.json or reference.diff.

The fixed external contract is:

SearchStrategy.solve(distance_matrix, deadline, iteration_limit, seed) -> route

The returned route must contain every node exactly once. Route cost, fitness,
instances, and budgets are computed outside the candidate from the original distance
matrix. Do not attempt to read or modify the evaluator or parent project.

Candidate target:
- {node.node_id}: {workspace.solver_path}
"""
    if problem_context is None:
        return legacy_task
    source_bundle = {
        path.relative_to(workspace.root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(workspace.root.rglob("*.py"))
        if "__pycache__" not in path.parts
    }
    return canonical_prompt({
        "projection_version": PROMPT_PROJECTION_VERSION,
        "role": "implementation",
        "candidate_id": node.node_id,
        "problem_facts": {"contract": problem_context},
        "edit_contract": {
            "scope": {"kind": "full_solver", "symbols": []},
            "target_symbols": ["SearchStrategy.solve"],
            "reference_available": node.reference_node_id is not None,
        },
        "source_bundle": source_bundle,
        "output_contract": [
            "Return solver_py, helper_files, and delete_files exactly as required by the response schema.",
            "Do not return a hypothesis, patch, commentary, or a semantic no-op.",
        ],
        "instructions": [
            "Implement one complete solver candidate from the supplied source bundle.",
            "The evaluator, datasets, metric, and budgets are external and immutable.",
        ],
    })


def collect_candidate_artifact(
    *,
    workspace: CandidateWorkspace,
    baseline_path: str | Path,
    comparison_path: str | Path | None = None,
    comparison_label: str = "baseline",
) -> CandidateArtifact:
    baseline = Path(baseline_path).resolve()
    comparison = (
        Path(comparison_path).resolve()
        if comparison_path is not None
        else baseline
    )
    if not workspace.solver_path.is_file():
        raise FileNotFoundError(workspace.solver_path)
    if not comparison.is_file():
        raise FileNotFoundError(comparison)

    baseline_bytes = baseline.read_bytes()
    comparison_bytes = comparison.read_bytes()
    source_bytes = workspace.solver_path.read_bytes()
    diff = _source_tree_diff(
        comparison,
        workspace,
        comparison_label=comparison_label,
    )
    file_hashes = _source_file_hashes(workspace.root)
    comparison_hashes = _comparison_file_hashes(comparison)
    return CandidateArtifact(
        candidate_id=workspace.candidate_id,
        baseline_sha256=_sha256(baseline_bytes),
        comparison_sha256=_sha256(comparison_bytes),
        comparison_label=comparison_label,
        comparison_file_sha256=comparison_hashes,
        source_sha256=_sha256(source_bytes),
        file_sha256=file_hashes,
        changed=file_hashes != comparison_hashes,
        diff=diff,
    )


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _copy_candidate_sources(source_root: Path, target_root: Path) -> None:
    for path in sorted(source_root.rglob("*")):
        if not path.is_file() or path.name in GENERATED_ARTIFACT_NAMES:
            continue
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(source_root)
        destination = target_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)


def _source_file_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path.read_bytes())
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.name not in GENERATED_ARTIFACT_NAMES
        and "__pycache__" not in path.parts
    }


def _comparison_file_hashes(comparison: Path) -> dict[str, str]:
    if comparison.name != "solver.py":
        return {"solver.py": _sha256(comparison.read_bytes())}
    return _source_file_hashes(comparison.parent)


def _source_tree_diff(
    comparison: Path,
    workspace: CandidateWorkspace,
    *,
    comparison_label: str,
) -> str:
    before = _comparison_source_texts(comparison)
    after = _source_texts(workspace.root)
    chunks = []
    for relative in sorted(set(before) | set(after)):
        chunks.extend(
            difflib.unified_diff(
                before.get(relative, []),
                after.get(relative, []),
                fromfile=f"{comparison_label}/{relative}",
                tofile=f"{workspace.candidate_id}/{relative}",
            )
        )
    return "".join(chunks)


def _comparison_source_texts(comparison: Path) -> dict[str, list[str]]:
    if comparison.name != "solver.py":
        return {
            "solver.py": comparison.read_text(encoding="utf-8").splitlines(
                keepends=True
            )
        }
    return _source_texts(comparison.parent)


def _source_texts(root: Path) -> dict[str, list[str]]:
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8").splitlines(
            keepends=True
        )
        for path in sorted(root.rglob("*.py"))
        if path.name not in GENERATED_ARTIFACT_NAMES and "__pycache__" not in path.parts
    }
