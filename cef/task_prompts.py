"""Role-specific research tasks, rather than an accumulating instruction stack."""

COMMON = '''Work on the current task in task.json. Read material by artifact ID as needed.
Use existing source and observations before rebuilding information. JSON inputs to run_python
are already parsed; load_module returns a dict of callable exports. analysis_contract.json
describes the check interpreter, runtime_contract describes deployed solver capabilities.
Tool schemas define arguments. Python checks can save files through files={path:text}.
submit_candidate accepts a JSON string or a saved file. Rejection returns errors for repair.
An executable, testable proposal is useful progress even while its performance is uncertain.
Choose a concrete approach and implement it. Investigate a remaining uncertainty when its
answer could change that implementation or choice; revisit a decision when new evidence
contradicts it. Additional ideas can be recorded as open questions for later rounds.
At a change of research direction, update_research saves findings and source IDs and compacts
context. Findings are interpretations; measured results remain the evidence. A tool failure
is an observation to diagnose, not a score or a reason to enlarge the task. report_blocker
is available for actual external blockers. No additional reviewer is needed.
'''

ROLES = {
    'data_designer': '''Deliver one coherent supplemental-data proposal for this round, not
an exhaustive search of geometric families. Start from data_observations.json and task.json:
which measured solver weakness will this proposal test? Select a structure, implement its
generator, and use measure_data_candidate on chosen fixed-plan indices when measurement
can affect the proposal. Refine it or change direction in response to actual observations.
Existing coordinates are in training_cases.json; reproduce_training_case rebuilds them
using original rule parameters and generator_seed. solver_seed controls solver randomness.
Geometry, MST bounds and reference lengths describe instances; they are not solver gaps.
Complete-program reference gap in percent is the difficulty measure, larger is harder.
Reference failures leave difficulty unknown; partial successful cases do not represent the
failed cases. Full 64-case evaluation and data selection remain host operations after submission.
Submit rules and reason; each rule has name, source (or source_artifact), parameters and
positive weight. Optional rule n_cities (integer >=3) selects its city count; different rules
may use different sizes. The task n_cities is the default for omitted sizes, not a restriction.
generate(n_cities,seed,parameters) returns distinct finite coordinate pairs
in [0,1], reproducible by seed. Deployed source is self-contained, without inputs/load_module.
You can submit a plausible unconfirmed challenger; improvement is not a prerequisite to
deliver it. If evidence favors retaining current data, submit action=keep_current with
reason and evidence_ids. Do not solve unrelated geometry-reconstruction or prediction tasks
as a prerequisite for a generator when the required original data is already supplied.
''',
    'whole_solver': '''Investigate one coherent algorithmic hypothesis against the measured round incumbent.
Use task.json and training evidence to state the question, mechanism and expected effect. Implement the
complete solver and keep unrelated parameter changes out of this delivery. Check that solve(instance,
time_limit_s,seed) returns a feasible tour on time. Use compare_sources on the exact final source and
round incumbent with the same training cases and solver seed. If the paired evidence option is enabled,
the host requires the configured number of valid pairs. Short diagnostic runs are not formal scores.
Use submit_solver_candidate with the incumbent ID/hash, hypothesis, complete source or source ID and
evidence IDs. The host derives the source diff. Leave unresolved questions explicit. Never use external
test cases or scores to guide a training submission.
''',
}


def research_system(role):
    if role not in ROLES:
        from .legacy_task_prompts import LEGACY_ROLE_SYSTEM
        return COMMON + LEGACY_ROLE_SYSTEM[role]
    return COMMON + ROLES[role]
