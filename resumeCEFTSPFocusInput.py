"""Recover the proved pre-execution input failure in the TSP focus run offline."""
import argparse
import copy
import json
import shutil
from pathlib import Path

from cef.alternating import AlternatingEngine
from cef.cli import freeze_runtime
from cef.config import file_hash, load_json, validate
from cef.data import receipt
from cef.patch import digest
from cef.store import Archive, canonical
from cef.task_tools import TaskTools, _atomic
from cef.tool_session import TaskPaused, ToolSession
from cef.workflow_tools import tool_observation
from scripts.cef_launcher import matching_receipt

ROOT = Path(__file__).resolve().parent
REPAIRABLE = {"cef/task_tools.py", "cef/task_worker.py"}


def read_journal(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def recover(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if destination.parent != source.parent or destination.exists():
        raise ValueError("destination must be a new sibling of the original run")
    if (source / "search/owner.lock").exists():
        raise ValueError("the original run still has an owner")
    config = load_json(source / "search_config.json")
    history_path = source / "search/facts.jsonl"
    history_hash = file_hash(history_path)
    history = read_journal(history_path)
    if ([r["data"] for r in history if r["kind"] == "manifest"] != [config] or
            Path(config["run_dir"]).resolve() != source / "search"):
        raise ValueError("original config does not match its journal")
    if not (config.get("fixed_training_panel") and config.get("algorithm_focus")):
        raise ValueError("this repair applies to the fixed-panel TSP focus run")
    if any(r["kind"] == "round_complete" for r in history):
        raise ValueError("expected an unfinished first round")
    complete = {r["data"]["call_id"] for r in history if r["kind"] == "model_response"}
    pending = [r["data"] for r in history if r["kind"] == "model_start" and r["data"]["call_id"] not in complete]
    if len(pending) != 1 or pending[0]["role"] != "planner":
        raise ValueError("expected one pending Planner task")
    task_request = pending[0]
    task_relative = Path("search/agent_tasks") / task_request["call_id"].replace(":", "_")
    task = source / task_relative
    session_path = task / "session/facts.jsonl"
    session_hash = file_hash(session_path)
    events = read_journal(session_path)
    if {r["data"]["turn"] for r in events if r["kind"] == "model_started"} != {
            r["data"]["turn"] for r in events if r["kind"] == "model_completed"}:
        raise ValueError("there is an unrecorded model response")
    done = {r["data"]["call_id"] for r in events if r["kind"] == "tool_completed"}
    outstanding = [r["data"] for r in events if r["kind"] == "tool_started" and r["data"]["call_id"] not in done]
    if len(outstanding) != 1 or events[-1]["kind"] != "tool_started":
        raise ValueError("expected exactly one pending tool call at the end of the journal")
    call = outstanding[0]
    request = call["call"]["function"]
    args = json.loads(request["arguments"])
    if request["name"] != "run_python" or args.get("input_artifact_ids") != ["training_cases.json"]:
        raise ValueError("pending tool does not match the proved input failure")
    script_hash = digest(args["code"])
    proofs = []
    for path in (task / ".task_results").glob("*.json"):
        record = load_json(path)
        if record.get("script_sha256") == script_hash and record.get("exit_code") == 1 and not record.get("saved_files"):
            stderr = path.with_name(path.stem + ".stderr.txt")
            raw = path.with_name(path.stem + ".worker.json")
            log = stderr.read_text(encoding="utf-8").splitlines()
            if log[-1:] == ["MemoryError"] and any("sys.stdin.buffer.readline().decode" in line for line in log) and not raw.exists():
                proofs.append((path, stderr))
    if len(proofs) != 1:
        raise ValueError("unique pre-execution memory failure evidence is required")
    record_path, stderr_path = proofs[0]
    candidate = [r["data"] for r in history if r["kind"] == "measurement" and
                 r["data"]["candidate_id"] == "warm_start" and r["data"]["valid"]]
    if len(candidate) != 1 or len(candidate[0]["execution_ids"]) != 128:
        raise ValueError("the completed 128-case training measurement is missing")
    starts = [r["data"] for r in history if r["kind"] == "agent_tool_execution_start"]
    finished = {r["data"]["execution_id"] for r in history if r["kind"] == "agent_tool_execution_complete"}
    active = [r for r in starts if r["execution_id"] not in finished]
    if len(active) != 1 or active[0]["tool"] != "run_python" or Path(active[0]["task"]) != task:
        raise ValueError("controller tool journal does not match the pending tool")

    changed, updated = [], []
    for entry in config["implementation_source_manifest"]:
        current = Path(entry["path"]).resolve()
        name = current.relative_to(ROOT).as_posix()
        if file_hash(source / "search/runtime_snapshot" / name) != entry["sha256"]:
            raise ValueError("frozen runtime does not match its manifest: " + name)
        replacement = receipt(current)
        if replacement["sha256"] != entry["sha256"]:
            if name not in REPAIRABLE:
                raise ValueError("unrelated code changed since this run: " + name)
            changed.append(name)
        updated.append(replacement)
    if set(changed) != REPAIRABLE:
        raise ValueError("the expected input fixes are not installed")
    config = dict(config, run_dir=str(destination / "search"), implementation_source_manifest=updated)
    validate(config)
    if not matching_receipt(config):
        raise ValueError("the original model preflight receipt no longer matches")
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("recovery does not copy symbolic links")
    shutil.copytree(source, destination,
                    ignore=shutil.ignore_patterns("runtime_snapshot", "__pycache__", "owner.lock"))
    pending_marker=destination / "workflow_upgrade_pending.json"
    _atomic(pending_marker, canonical(dict(source=str(source), repair="analysis_input")))
    if file_hash(history_path) != history_hash or file_hash(session_path) != session_hash:
        raise RuntimeError("original run changed during copy")
    for event in history:
        if event["kind"] == "manifest":
            event["data"] = config
    _atomic(destination / "search/facts.jsonl", "".join(canonical(r) + "\n" for r in history))
    _atomic(destination / "search_config.json", canonical(config))
    freeze_runtime(config["run_dir"], config)

    original=load_json(record_path)
    result = dict(ok=False, accepted=False, script_sha256=script_hash, script_path=original["script_path"],
                  execution_artifact_id="execution:" + record_path.name,
                  error="The Python analysis worker ran out of memory while reading all training matrices; "
                        "the requested script never executed. Use inspect_training_cases for IDs, sizes and scores. "
                        'For actual matrices, request training_cases.json with parameters={"training_instance_ids":["one_case_id"]}.')
    session = Archive(destination / task_relative / "session")
    session.add("tool_completed", dict(call, result=result))
    repair = dict(source=str(source), backed_up_journals=[receipt(history_path), receipt(session_path)],
                  failed_tool_stderr=receipt(stderr_path), repaired_call_id=call["call_id"],
                  prior_model_turns=call["turn"], retained_training_executions=128,
                  changed_files=changed, model_calls=0)
    session.add("analysis_input_recovery", repair)
    engine = AlternatingEngine(config, None)
    if not engine.candidates()["warm_start"]["eligibility"]:
        raise ValueError("the archived training measurement did not restore")
    engine.archive.add("agent_tool_execution_complete", dict(active[0], recovery_status="failed_before_script"))
    engine.archive.add("analysis_input_recovery", repair)

    class OfflineModel:
        archive = engine.archive

        def native_turn(self, *args, **kwargs):
            raise AssertionError("offline recovery cannot contact the model")

        call = native_turn

    model=OfflineModel()
    model.config=config
    frozen=session.of("identity")[0]
    tools=TaskTools(destination/task_relative,{},lambda path: None,runtime_v2=True)
    tools.restore_completed_writes(session.records)
    verifier=ToolSession(destination/task_relative,model,frozen["tools"],model.native_turn,
        role=frozen["role"],system=frozen["system"],payload=frozen["payload"],max_turns=frozen["max_turns"],
        runtime_v2=True,pause_check=lambda:True,context_window_tokens=frozen.get("context_window_tokens"),
        context_storage=tools.store_context_result,completion_tools=frozen.get("completion_tools"),
        checkpoint_tools=frozen.get("checkpoint_tools"),
        observation_formatter=lambda name,result:tool_observation(tools,name,result))
    try:
        verifier.run()
    except TaskPaused:
        pass
    else:
        raise ValueError("offline check did not pause before the next model request")
    repaired_session = Archive(destination / task_relative / "session")
    messages = repaired_session.of("messages")[-1]
    assert any(m.get("tool_call_id") == call["call_id"] and "inspect_training_cases" in m.get("content", "")
               for m in messages)
    _atomic(destination / "analysis_input_recovered.json", canonical(dict(repair, status="ready_to_resume")))
    pending_marker.unlink()
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(recover(args.source, args.destination))
