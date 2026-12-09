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


def rank_data(report, history):
    if not report.get("valid"):
        return None
    return [report["directions"], report["mean_abs_log_ratio"]]

def select_sources(current_source, candidates, history):
    different = [c["source_hash"] for c in candidates if c["source_hash"] != current_source]
    return [current_source, different[-1]] if different else []
