"""Executable research programs. These are trusted Python, not solver sandboxes."""
import copy
import inspect
import json
import time
from pathlib import Path

from .patch import digest
from .store import Archive, canonical
from .task_tools import _atomic, _schema


DEFAULT_SOURCE = '''def prepare_task(role, payload, materials, history):
    return {"context": {"previous_research": history}, "materials": {}}

def plan_experiments(request, history):
    # The caller has already chosen these experiments; no extra model callback.
    return request["jobs"]

def finish_task(role, submission, history):
    decision = submission
    return {"role": role, "candidate_source_id": decision.get("candidate_source_id"),
            "open_questions": decision.get("open_questions", []),
            "issue": decision.get("issue")}
'''

DATA_SOURCE=DEFAULT_SOURCE+'''\n\ndef rank_data(report, history):
    if not report.get("valid"):
        return None
    return [report["directions"], report["mean_abs_log_ratio"]]

def select_sources(current_source, candidates, history):
    different = [c["source_hash"] for c in candidates if c["source_hash"] != current_source]
    return [current_source, different[-1]] if different else []
'''

# Exact built-in predecessor, retained for explicit versioned repairs only.
# Custom research programs are never rewritten by this migration.
LEGACY_DEFAULT_SOURCE=DEFAULT_SOURCE.replace('decision = submission\n', 'decision = submission.get("decision", submission)\n', 1)
LEGACY_DATA_SOURCE=DATA_SOURCE.replace('decision = submission\n', 'decision = submission.get("decision", submission)\n', 1)


def builtin_contract_upgrade(source,kind='algorithm'):
    old,new=(LEGACY_DATA_SOURCE,DATA_SOURCE) if kind=='data' else (LEGACY_DEFAULT_SOURCE,DEFAULT_SOURCE)
    return new if source==old else None

PLAN_SCHEMA = _schema('run_research_plan',
    'Run an experiment plan produced by the bound executable research program. '
    'request is passed to its plan_experiments(request, history). Read research_program.py '
    'for this version\'s request contract. Each planned call uses the existing real research '
    'tool and returns its original evidence. Progress or inspection alone does not validate a solver submission.',
    {'request': {'type': 'object'}}, ['request'])


class ResearchProgramError(ValueError):
    """An identifiable error in the editable program, not a network/worker fault."""


class ResearchProgram:
    def __init__(self, source, kind='algorithm'):
        started=time.monotonic()
        self.kind=kind
        self.source = source
        self.source_hash = digest(source)
        namespace = {}
        try:
            exec(compile(source, '<research_program:'+self.source_hash+'>', 'exec'), namespace)
            for name, args in [('prepare_task', 4), ('plan_experiments', 2), ('finish_task', 3)]:
                function = namespace.get(name)
                if not callable(function):
                    raise ValueError('research program missing callable '+name)
                inspect.signature(function).bind(*([None]*args))
            if kind=='data':
                inspect.signature(namespace['rank_data']).bind(None,None)
                inspect.signature(namespace['select_sources']).bind(None,None,None)
        except Exception as error:
            raise ResearchProgramError(type(error).__name__+': '+str(error)) from error
        self.functions = namespace
        self.elapsed_seconds=time.monotonic()-started

    def invoke(self,name,*args):
        started=time.monotonic()
        try:
            value=self.functions[name](*copy.deepcopy(args))
            canonical(value)
            return value
        except Exception as error:
            raise ResearchProgramError(name+': '+type(error).__name__+': '+str(error)) from error
        finally:
            self.elapsed_seconds+=time.monotonic()-started

    def prepare(self, role, payload, materials, history):
        value = self.invoke('prepare_task',role,payload,materials,history)
        if not isinstance(value, dict) or set(value)-{'context', 'materials', 'instructions'}:
            raise ResearchProgramError('prepare_task returns context, materials and optional instructions')
        if not isinstance(value.get('context', {}), dict) or not isinstance(value.get('materials', {}), dict):
            raise ResearchProgramError('research context/materials must be objects')
        if not isinstance(value.get('instructions', ''), str):
            raise ResearchProgramError('research instructions must be text')
        if set(value.get('materials', {})) & set(materials):
            raise ResearchProgramError('research program cannot overwrite original task materials')
        for key,item in value.get('materials',{}).items():
            if (not isinstance(key,str) or not isinstance(item,dict) or item.get('type') not in ('text','json')
                    or 'value' not in item or (item['type']=='text' and not isinstance(item['value'],str))):
                raise ResearchProgramError('research material requires an artifact ID and type/value binding')
        return value

    def execute_plan(self, request, history, dispatch):
        jobs = self.invoke('plan_experiments',request,history)
        if not isinstance(jobs, list) or not jobs:
            raise ValueError('plan_experiments must return a nonempty list')
        allowed = {'run_solver_experiment', 'compare_sources', 'continue_comparison', 'run_experiment_batch'}
        if self.kind=='data':allowed.add('measure_data_candidate')
        # Validate the entire plan before its first effect.
        for job in jobs:
            if (not isinstance(job, dict) or set(job) != {'tool', 'arguments'}
                    or job['tool'] not in allowed or not isinstance(job['arguments'], dict)):
                raise ValueError('plan entries require an available experiment tool and arguments')
        executions = []
        for job in jobs:
            result = dispatch(job['tool'], job['arguments'])
            executions.append(dict(**job, result=result))
            # An unresolved failure needs a new decision, not blind continuation.
            if result.get('ok') is False or result.get('error'):
                break
        return dict(program_hash=self.source_hash, executions=executions,
                    remaining_jobs=len(jobs)-len(executions))

    def finish(self, role, submission, history):
        value = self.invoke('finish_task',role,submission,history)
        if not isinstance(value, dict):
            raise ResearchProgramError('finish_task must return a research handoff object')
        return value

    def rank_data(self,report,history):
        value=self.invoke('rank_data',report,history)
        if value is None:return None
        import math
        if not isinstance(value,list) or not value or any(type(v) not in (int,float) or not math.isfinite(v) for v in value):
            raise ResearchProgramError('rank_data returns a nonempty finite numeric list or None')
        return value


class ProgramStore:
    def __init__(self, root,kind='algorithm'):
        if kind not in ('algorithm','data'):raise ValueError('unknown research program kind')
        self.kind=kind
        self.archive = Archive(root)
        if self.archive.of('scope') and self.archive.of('scope')[0]['kind']!=kind:raise ValueError('research registry scope mismatch')
        if not self.archive.of('scope'):self.archive.add('scope',dict(kind=kind))
        if not self.archive.of('activated'):
            initial = self.archive.source(DATA_SOURCE if kind=='data' else DEFAULT_SOURCE)
            self.archive.add('activated', dict(source_hash=initial, reason='initial existing workflow'))
        else:
            previous=self.current()
            repaired=builtin_contract_upgrade(self.archive.read_source(previous),kind)
            if repaired is not None:
                updated=self.archive.source(repaired)
                self.archive.add('builtin_contract_repaired',dict(previous_source_hash=previous,source_hash=updated,
                    reason='finish_task consumes the validated flat task submission; not a measured RSI improvement'))
                self.archive.add('activated',dict(source_hash=updated,reason='built-in submission contract repair'))

    def current(self):
        return self.archive.of('activated')[-1]['source_hash']

    def load(self, source_hash=None):
        return ResearchProgram(self.archive.read_source(source_hash or self.current()),kind=self.kind)

    def propose(self, source, parent_hash, reason):
        self.archive.read_source(parent_hash)
        program = ResearchProgram(source,kind=self.kind)
        self.archive.source(source)
        record=dict(source_hash=program.source_hash, parent_hash=parent_hash, reason=reason)
        if record not in self.archive.of('proposed'):self.archive.add('proposed',record)
        return program.source_hash

    def activate(self, source_hash, selection):
        if selection.get('accepted') is not True or not selection.get('comparison_id'):
            raise ValueError('activation requires an accepted measured comparison')
        self.load(source_hash)
        self.archive.add('activated', dict(source_hash=source_hash, selection=selection))


def bind_program(engine, task_root,kind='algorithm',epoch=None):
    """Pin both task resume and all algorithm roles in the same round to one source."""
    task_root = Path(task_root)
    binding = task_root/'research_program.json'
    if binding.exists():
        saved = json.loads(binding.read_text(encoding='utf-8'))
        program = ResearchProgram(saved['source'],kind=kind)
        if program.source_hash != saved['source_hash']:
            raise ValueError('bound research program changed')
        return program
    config = engine.config
    epoch = epoch if epoch is not None else getattr(engine, 'training_epoch', None)
    if epoch is None:
        epoch = sum(r.get('action') == 'revise' for r in engine.archive.of('action_complete'))+1
    prior = [r for r in engine.archive.of('research_program_bound') if r['epoch'] == epoch and r.get('kind','algorithm')==kind]
    prefix='data_policy' if kind=='data' else 'research_policy'
    repairs=[r for r in engine.archive.of('research_program_repair')
             if r['epoch']==epoch and r.get('kind','algorithm')==kind]
    if repairs:
        source=repairs[-1]['source']
        if digest(source)!=repairs[-1]['source_hash']:
            raise ValueError('research program repair source changed')
    elif prior:
        source = prior[0]['source']
    elif config.get(prefix+'_source'):
        source = config[prefix+'_source']['source']
        if digest(source) != config[prefix+'_source']['source_hash']:
            raise ValueError('research source receipt mismatch')
    else:
        store=ProgramStore(config[prefix+'_registry'],kind=kind)
        source = store.archive.read_source(store.current())
    program = ResearchProgram(source,kind=kind)
    saved = dict(epoch=epoch, source_hash=program.source_hash, source=source)
    if kind!='algorithm':saved['kind']=kind
    if not prior:
        engine.archive.add('research_program_bound', saved)
    _atomic(binding, canonical(saved))
    return program


def program_history(engine):
    return [dict(source_hash=r['source_hash'], role=r['role'], handoff=r['handoff'])
            for r in engine.archive.of('research_program_task_complete')]


def prepare_program_task(engine, root, role, payload, materials):
    kind='data' if role in ('data_designer','data_research_improver') else 'algorithm'
    epoch=payload.get('global_round',getattr(engine,'training_epoch',0)+1) if kind=='data' else None
    program = bind_program(engine, root,kind=kind,epoch=epoch)
    path = Path(root)/'research_program_context.json'
    if path.exists():
        prepared = json.loads(path.read_text(encoding='utf-8'))
        engine.ledger.charge('analysis_seconds',program.elapsed_seconds,tool='research_program_load',
            task=str(root),program_hash=program.source_hash)
    else:
        try:
            prepared = program.prepare(role, payload, materials, program_history(engine))
        finally:
            engine.ledger.charge('analysis_seconds',program.elapsed_seconds,tool='research_program_prepare',
                task=str(root),program_hash=program.source_hash)
        _atomic(path, canonical(prepared))
    updated = dict(materials, **prepared.get('materials', {}))
    updated['research_program.py'] = dict(type='text', value=program.source)
    return program, prepared, updated
