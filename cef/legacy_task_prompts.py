"""Prompts for the pre-existing non-finalization protocol."""

LEGACY_ROLE_SYSTEM = {
    'planner': '''Choose the next algorithm-design action from task.json action_context.
Use the current failure evidence to identify a concrete modification or a comparison needed
to choose it. The Editor can implement the modification; Planner need not optimize its
whole parameter family first. If you already built a candidate, hand off candidate_source_id
(source:<sha256>) and open_questions. A complete prepared_package can go directly to the
existing formal evaluation. Required decision fields: action,parent_or_target_id,issue,
evidence_ids,previous_event_update,proposed_intents,expected_observations,resource_request.
revise requires edit_count=2 and an eligible measured parent. Experience updates use card_id,
interpretation,status,evidence_ids; status is 待复查, 本次观察支持 or 出现不一致.
compare_sources provides paired real executions; continue_comparison adds new cases to the
same comparison. Same-path restart is not restoration of internal search state. Targeted
cases diagnose mechanisms; overall performance requires coverage of both training groups.
Submit once the next action is implementable, leaving unresolved research questions explicit.
''',
    'editor': '''Implement the Planner's proposed complete PAB change against parent.py.
If proposed_candidate.py is provided, continue that exact implementation and its evidence.
Resolve the remaining implementation questions; further research should address a concrete
regression, execution failure or uncertainty that could change the submitted code. Use paired
experiments and additional cases when informative, rather than scanning a parameter family
to completion before delivering. Performance need not be proven superior before submission.
Submit package_id,parent_id,parent_hash,issue,evidence_ids,joint_reason,edits. Exactly A and B,
each with edit_id,purpose,prediction,exact_replacements(old,new). Anchors refer to parent.py.
Preserve solve(instance,time_limit_s,seed) and the task's research interface. Only complete
PAB receives a formal score. Run scripts and experiments to support implementation, submit
the working package, and carry remaining scientific questions into subsequent research.
'''
}
