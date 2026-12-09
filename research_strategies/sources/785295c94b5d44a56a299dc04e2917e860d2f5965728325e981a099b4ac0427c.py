def prepare_task(role, payload, materials, history):
    return {"context": {"previous_research": history}, "materials": {}}

def plan_experiments(request, history):
    # The caller has already chosen these experiments; no extra model callback.
    return request["jobs"]

def finish_task(role, submission, history):
    decision = submission.get("decision", submission)
    return {"role": role, "candidate_source_id": decision.get("candidate_source_id"),
            "open_questions": decision.get("open_questions", []),
            "issue": decision.get("issue")}
