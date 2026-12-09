from __future__ import annotations

from dataclasses import asdict, replace
from statistics import fmean
from typing import Iterable

from agent_ahd.core.archive import ArchiveSnapshot
from agent_ahd.core.decision_catalog import (
    build_decision_catalog,
    controller_selection_schema,
)
from agent_ahd.core.planner_policy import (
    generation_context_contracts,
    generation_context_link_contracts,
    target_cluster_contracts,
)
from agent_ahd.core.mechanism_transfer import MechanismTransferRecord
from agent_ahd.core.prompt_projection import PROMPT_PROJECTION_VERSION
from agent_ahd.core.catalog_encoding import encode_catalog
from agent_ahd.core.research_records import (
    ActionCost,
    EvidenceRecord,
    Observation,
    ScopeBoundaryEvidence,
    ScopeSpec,
    SearchAction,
)


CONTROLLER_SYSTEM_PROMPT = """You are the search controller for automated complete-solver design.
Select complete legal experiment options from decision_catalog using option IDs.
If the catalog contains shared_values, resolve each {$shared: id} field through
shared_values[id]. If option_fields is present, each option is a row array in
option_fields order. This encoding preserves every option and evidence ID.
Do not write code, formulate the code agent's mechanism hypothesis, or construct
action, parent, target, evidence, or scope fields. The deterministic program has
already bound those dependent fields and validated their references.
candidate_option_ids may contain from zero through maximum_candidate_decisions
selections. Select only actions whose catalog costs fit the remaining budget.
diagnostic_option_ids are optional RETEST selections and never replace a candidate.
To stop, return stop=true, a non-empty stop_reason, and no option IDs. STOP is
exclusive and leaves all unused budget unspent.
When objective progress stalls, use the supplied evidence to choose whether an
ablation or structural change is warranted; no action is imposed by the program.
When training_episode_memory is provided, use its measured outcomes to avoid
repeating failed directions and to balance preserving a strong incumbent with
contrasting exploration. It contains training evidence, not validated causal claims.
An improvement over a weak parent is not necessarily competitive with the measured
baseline. Use baseline_mean_delta and the supplied seed profile to distinguish them.
Return one JSON object matching the supplied schema.
"""


def build_controller_prompt_context(context: dict) -> dict:
    catalog = context["decision_catalog"]
    candidate_options = [
        _controller_option_view(option)
        for option in catalog["candidate_options"]
    ]
    diagnostic_options = [
        _controller_option_view(option)
        for option in catalog["diagnostic_options"]
    ]
    options = [*candidate_options, *diagnostic_options]
    observation_ids = {
        observation_id
        for option in options
        for observation_id in option["observation_ids"]
    }
    cluster_ids = {
        cluster_id
        for option in options
        for cluster_id in option["target_cluster_ids"]
    }
    scope_evidence_ids = {
        option["scope_evidence_id"]
        for option in options
        if option["scope_evidence_id"] is not None
    }
    scope_evidence = {
        item["evidence_id"]: item
        for item in context.get("scope_boundary_evidence", ())
        if item.get("evidence_id") in scope_evidence_ids
    }
    return {
        "projection_version": PROMPT_PROJECTION_VERSION,
        "round_index": context["round_index"],
        "maximum_candidate_decisions": context["maximum_candidate_decisions"],
        "budget": context["budget"],
        "search_progress": context["search_progress"],
        "resource_facts": context.get("resource_facts", {}),
        **({"training_episode_memory": context["training_episode_memory"]}
           if "training_episode_memory" in context else {}),
        "decision_catalog": encode_catalog({
        "round_index": catalog["round_index"],
        "available_actions": list(catalog["available_actions"]),
            "candidate_options": candidate_options,
            "diagnostic_options": diagnostic_options,
        }),
        "evidence": {
            "observations": {
                observation_id: context["observations"][observation_id]
                for observation_id in sorted(observation_ids)
                if observation_id in context["observations"]
            },
            "failure_clusters": {
                cluster_id: context["failure_clusters"][cluster_id]
                for cluster_id in sorted(cluster_ids)
                if cluster_id in context["failure_clusters"]
            },
            "scope_boundary": scope_evidence,
        },
    }


def _controller_option_view(option: dict) -> dict:
    decision = option["decision"]
    return {
        "option_id": option["option_id"],
        "action": decision["action"],
        "primary_parent_id": decision["primary_parent_id"],
        "secondary_parent_id": decision["secondary_parent_id"],
        "target_cluster_ids": list(decision["target_cluster_ids"]),
        "target_hypothesis_id": decision["target_hypothesis_id"],
        "scope": dict(decision["scope"]),
        "scope_evidence_id": decision.get("scope_evidence_id"),
        "observation_ids": list(decision["observation_ids"]),
        "retest_split": decision["retest_split"],
        "retest_seeds": list(decision["retest_seeds"]),
        "retest_instance_ids": list(decision["retest_instance_ids"]),
        "cost": dict(option["cost"]),
    }


def build_controller_context(
    *,
    round_index: int,
    batch_size: int,
    problem_context: str,
    snapshot: ArchiveSnapshot,
    validation_snapshot: ArchiveSnapshot | None = None,
    evidence: Iterable[EvidenceRecord],
    scope_boundary_evidence: Iterable[ScopeBoundaryEvidence] = (),
    mechanism_records: Iterable[MechanismTransferRecord] = (),
    remaining_candidate_budget: int,
    remaining_candidate_evaluation_units: int,
    remaining_diagnostic_evaluation_units: int,
    remaining_model_calls: int = 0,
    model_calls_used: int = 0,
    remaining_model_tokens: int | None = None,
    model_tokens_used: int = 0,
    remaining_wall_clock_sec: float | None = None,
    diagnostic_seeds: tuple[int, ...] = (),
    split_instance_ids: dict[str, tuple[str, ...]] | None = None,
    extra_observations: dict[str, Observation] | None = None,
    candidate_scopes: dict[str, ScopeSpec] | None = None,
    candidate_source_structures: dict[str, dict] | None = None,
    allowed_actions: set[SearchAction] | None = None,
    rounds_without_global_improvement: int = 0,
    ablation_targets: dict[
        str,
        tuple[str, ScopeSpec, tuple[str, ...]],
    ] | None = None,
    completed_retests: set[
        tuple[str, str, tuple[int, ...], tuple[str, ...]]
    ] | None = None,
    candidate_evaluation_units_per_candidate: int = 1,
) -> dict:
    if rounds_without_global_improvement < 0:
        raise ValueError("rounds_without_global_improvement cannot be negative")
    if candidate_evaluation_units_per_candidate <= 0:
        raise ValueError(
            "candidate_evaluation_units_per_candidate must be positive"
        )
    evidence = tuple(evidence)
    scope_boundary_evidence = tuple(scope_boundary_evidence)
    mechanism_records = tuple(mechanism_records)
    validation_snapshot = validation_snapshot or ArchiveSnapshot(
        profiles={},
        mean_elites=(),
        cvar_elites=(),
        worst_elites=(),
        structural_elites=(),
        candidate_clusters={},
        failure_clusters={},
        observations={},
    )
    train_profiles = {
        candidate_id: _profile_context(profile)
        for candidate_id, profile in sorted(snapshot.profiles.items())
        if candidate_id in snapshot.visible_candidate_ids
    }
    validation_profiles = {
        candidate_id: _profile_context(profile)
        for candidate_id, profile in sorted(validation_snapshot.profiles.items())
        if candidate_id in validation_snapshot.visible_candidate_ids
    }
    observations = _snapshot_observations(snapshot, split="train")
    observations.update(
        _snapshot_observations(validation_snapshot, split="validation")
    )
    observations.update({
        (
            item.evidence_id
            if item.evidence_id.startswith("evidence:")
            else f"evidence:{item.evidence_id}"
        ): {
            "kind": "mechanism_evidence",
            "statement": (
                f"{item.hypothesis_id} is {item.status} for candidate "
                f"{item.candidate_id}."
            ),
            "values": asdict(item),
        }
        for item in evidence
    })
    observations.update({
        observation_id: {
            "kind": observation.kind,
            "statement": observation.statement,
            "values": observation.values,
        }
        for observation_id, observation in sorted(
            (extra_observations or {}).items()
        )
    })
    observations["problem:contract"] = {
        "kind": "problem",
        "statement": "Locked problem and evaluator contract.",
        "values": {
            "candidate_id": "baseline",
            "contract": problem_context,
        },
    }
    split_instance_ids = split_instance_ids or {}
    candidate_scopes = candidate_scopes or {}
    candidate_source_structures = candidate_source_structures or {}
    allowed_actions = allowed_actions or set(SearchAction)
    visible_candidate_ids = tuple(sorted(candidate_scopes))
    failure_clusters = {
        f"{split}:{cluster_id}": {
            "split": split,
            "instance_ids": list(cluster.instance_ids),
            "family_ids": list(cluster.family_ids),
            "failing_candidate_ids": list(cluster.failing_candidate_ids),
        }
        for split, current in (
            ("train", snapshot),
            ("validation", validation_snapshot),
        )
        for cluster_id, cluster in sorted(current.failure_clusters.items())
    }
    available_actions = _feasible_actions(
        allowed_actions=allowed_actions,
        visible_candidate_ids=visible_candidate_ids,
        candidate_scopes=candidate_scopes,
        candidate_source_structures=candidate_source_structures,
        failure_clusters=failure_clusters,
        evidence=evidence,
        scope_boundary_evidence=scope_boundary_evidence,
        mechanism_records=mechanism_records,
        diagnostic_available=remaining_diagnostic_evaluation_units > 0,
    )
    available_action_names = {action.value for action in available_actions}
    action_contracts = {
        "EXPLOIT": (
            "Improve a selected parent using its existing evidence and preserve "
            "the primary parent's scope."
        ),
        "REPAIR": (
            "Repair one declared failure cluster on a selected parent and preserve "
            "the primary parent's scope."
        ),
        "CROSS": (
            "Transfer one explicitly named transfer-qualified mechanism from a secondary "
            "candidate into a primary candidate and preserve the primary parent's "
            "scope. The code agent may see profile and source observations only for "
            "the primary parent. The program supplies the secondary candidate's "
            "source-free mechanism-transfer record separately."
        ),
        "DIVERSIFY": (
            "Create an independent design from the baseline. Follow "
            "generation_context_contracts.DIVERSIFY exactly; no other observation "
            "kind may be forwarded to the code agent. Failure clusters may be "
            "observed as problem evidence, but target_cluster_ids must be empty."
        ),
        "EXPAND_SCOPE": (
            "Use only the exact scope approved by scope_evidence_id. The controller "
            "cannot create or widen scope boundary evidence."
        ),
        "NARROW_SCOPE": (
            "Use a strict subset of the parent's editable symbols, or move from "
            "full_solver to an explicit symbol list."
        ),
        "ABLATE": (
            "Remove one pending mechanism using its registered scope and target "
            "failure clusters."
        ),
        "RETEST": (
            "Run an existing candidate on a new allowed seed or instance batch and "
            "preserve the primary parent's scope. generation_context_ids must be "
            "empty because RETEST does not call a code agent."
        ),
    }
    observations.update({
        f"source:{candidate_id}:structure": {
            "kind": "source_structure",
            "statement": f"AST structure for {candidate_id}.",
            "values": {"candidate_id": candidate_id, **structure},
        }
        for candidate_id, structure in sorted(candidate_source_structures.items())
    })
    catalog = build_decision_catalog(
        round_index=round_index,
        available_actions=tuple(available_actions),
        observations=observations,
        failure_clusters=failure_clusters,
        evidence=evidence,
        scope_boundary_evidence=scope_boundary_evidence,
        mechanism_records=mechanism_records,
        candidate_scopes=candidate_scopes,
        candidate_source_structures=candidate_source_structures,
        ablation_targets=ablation_targets,
        diagnostic_seeds=tuple(sorted(diagnostic_seeds)),
        retest_instance_ids=tuple(
            sorted(split_instance_ids.get("train", ()))
        ),
        completed_retests=completed_retests,
    )
    catalog = replace(
        catalog,
        candidate_options=tuple(
            replace(
                option,
                cost=ActionCost(
                    model_calls=(
                        1
                        if option.decision.action == SearchAction.ABLATE
                        else 2
                    ),
                    candidate_evaluation_units=(
                        candidate_evaluation_units_per_candidate
                    ),
                ),
            )
            for option in catalog.candidate_options
        ),
        diagnostic_options=tuple(
            replace(
                option,
                cost=ActionCost(
                    diagnostic_evaluation_units=(
                        len(option.decision.retest_seeds)
                        * len(option.decision.retest_instance_ids)
                    ),
                ),
            )
            for option in catalog.diagnostic_options
        ),
    )
    return {
        "round_index": round_index,
        "maximum_candidate_decisions": batch_size,
        "budget": {
            "remaining_candidates": remaining_candidate_budget,
            "remaining_candidate_evaluation_units": (
                remaining_candidate_evaluation_units
            ),
            "remaining_diagnostic_evaluation_units": (
                remaining_diagnostic_evaluation_units
            ),
            "remaining_model_calls": remaining_model_calls,
            "model_calls_used": model_calls_used,
            "remaining_model_tokens": remaining_model_tokens,
            "model_tokens_used": model_tokens_used,
            "remaining_wall_clock_sec": remaining_wall_clock_sec,
        },
        "problem_contract": problem_context,
        "search_progress": {
            "rounds_without_global_improvement": (
                rounds_without_global_improvement
            ),
        },
        "archives": {
            "mean": list(snapshot.mean_elites),
            "cvar10": list(snapshot.cvar_elites),
            "worst": list(snapshot.worst_elites),
            "structure": list(snapshot.structural_elites),
        },
        "visible_profiles": {
            "train": train_profiles,
            "validation": validation_profiles,
        },
        "candidate_clusters": {
            cluster_id: list(candidate_ids)
            for cluster_id, candidate_ids in sorted(snapshot.candidate_clusters.items())
        },
        "candidate_scopes": {
            candidate_id: {
                "kind": scope.kind,
                "symbols": list(scope.symbols),
            }
            for candidate_id, scope in sorted(candidate_scopes.items())
        },
        "scope_boundary_evidence": [
            item.to_dict() for item in scope_boundary_evidence
        ],
        "failure_clusters": failure_clusters,
        "cluster_contracts": {
            "candidate_clusters": (
                "Behavior-similarity groups for parent selection and deciding whether "
                "diversification is needed. They may be cited in observation_ids, but "
                "must never appear in generation_context_ids or target_cluster_ids."
            ),
            "failure_clusters": (
                "Difficult-instance groups. Only ids listed here may appear in "
                "target_cluster_ids. Their presence does not authorize every action "
                "to target them; follow target_cluster_contracts exactly."
            ),
        },
        "generation_context_contracts": {
            action: contract
            for action, contract in generation_context_contracts().items()
            if action in available_action_names
        },
        "generation_context_link_contracts": {
            action: contract
            for action, contract in generation_context_link_contracts().items()
            if action in available_action_names
        },
        "target_cluster_contracts": {
            action: contract
            for action, contract in target_cluster_contracts().items()
            if action in available_action_names
        },
        "observations": observations,
        "retest_options": {
            "diagnostic_seeds": (
                list(diagnostic_seeds)
                if remaining_diagnostic_evaluation_units > 0
                else []
            ),
            "split_instance_ids": (
                {"train": list(split_instance_ids.get("train", ()))}
                if remaining_diagnostic_evaluation_units > 0
                else {}
            ),
        },
        "actions": [action.value for action in available_actions],
        "action_contracts": {
            action: contract
            for action, contract in action_contracts.items()
            if action in available_action_names
        },
        "decision_catalog": catalog.to_dict(),
        "output_schema": controller_selection_schema(
            catalog,
            candidate_count=batch_size,
        ),
    }


def _feasible_actions(
    *,
    allowed_actions: set[SearchAction],
    visible_candidate_ids: tuple[str, ...],
    candidate_scopes: dict[str, ScopeSpec],
    candidate_source_structures: dict[str, dict],
    failure_clusters: dict[str, dict],
    evidence: tuple[EvidenceRecord, ...],
    scope_boundary_evidence: tuple[ScopeBoundaryEvidence, ...],
    mechanism_records: tuple[MechanismTransferRecord, ...],
    diagnostic_available: bool,
) -> list[SearchAction]:
    visible = set(visible_candidate_ids)
    transferable = {
        item.candidate_id
        for item in mechanism_records
        if item.transfer_eligible and item.candidate_id in visible
    }
    pending = {
        item.candidate_id
        for item in evidence
        if item.status == "pending" and item.candidate_id in visible
    }
    repairable = any(
        visible & set(cluster["failing_candidate_ids"])
        for cluster in failure_clusters.values()
    )
    expandable = any(
        item.candidate_id in candidate_scopes
        and candidate_scopes[item.candidate_id] == item.source_scope
        for item in scope_boundary_evidence
    )
    narrowable = any(
        (
            scope.kind == "full_solver"
            and candidate_source_structures.get(candidate_id, {}).get("symbols")
        )
        or (scope.kind == "symbol_set" and len(scope.symbols) > 1)
        for candidate_id, scope in candidate_scopes.items()
    )

    feasible = []
    for action in SearchAction:
        if action not in allowed_actions:
            continue
        if action == SearchAction.DIVERSIFY:
            feasible.append(action)
        elif not visible:
            continue
        elif action == SearchAction.REPAIR and not repairable:
            continue
        elif action == SearchAction.CROSS and (len(visible) < 2 or not transferable):
            continue
        elif action == SearchAction.ABLATE and not pending:
            continue
        elif action == SearchAction.EXPAND_SCOPE and not expandable:
            continue
        elif action == SearchAction.NARROW_SCOPE and not narrowable:
            continue
        elif action == SearchAction.RETEST and not diagnostic_available:
            continue
        else:
            feasible.append(action)
    return feasible


def _snapshot_observations(
    snapshot: ArchiveSnapshot,
    *,
    split: str,
) -> dict[str, dict]:
    result = {}
    for observation_id, observation in sorted(snapshot.observations.items()):
        if split == "validation" and observation_id == "baseline_available":
            continue
        values = dict(observation.values)
        if observation.kind == "failure_cluster":
            cluster_id = f"{split}:{values['cluster_id']}"
            key = f"cluster:{cluster_id}"
            values.update({"cluster_id": cluster_id, "split": split})
        else:
            key = observation_id if split == "train" else f"validation:{observation_id}"
        result[key] = {
            "kind": observation.kind,
            "statement": (
                observation.statement
                if split == "train"
                else f"Validation evidence: {observation.statement}"
            ),
            "values": values,
        }
    return result


def _family_means(profile) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for family, gap in zip(profile.instance_families, profile.per_instance_mean):
        grouped.setdefault(family, []).append(gap)
    return {
        family: float(fmean(values))
        for family, values in sorted(grouped.items())
    }


def _profile_context(profile):
    raw = profile.metric_name != "optimality_gap"
    suffix = "score" if raw else "gap"
    return {
        "seeds": list(profile.seeds), "metric_name": profile.metric_name, "metric_unit": profile.metric_unit,
        "seed_mean_scores" if raw else "seed_mean_gaps": list(profile.seed_mean_scores),
        "seed_std_"+suffix: profile.seed_std_score,
        "mean_"+suffix: profile.mean_score, "median_"+suffix: profile.median_score,
        "instance_std_"+suffix: profile.instance_std_score,
        "cvar": profile.cvar, "worst_"+suffix: profile.worst_score,
        "runtime_sec": profile.total_runtime_sec,
        "per_instance_"+suffix: dict(zip(profile.instance_ids, profile.per_instance_mean)),
        "instance_family_"+suffix: _family_means(profile),
    }
