"""Offline, explicit continuation fork of the accepted first-round Data task."""
import copy,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.config import load_json,file_hash,validate
from cef.data import receipt
from cef.store import canonical,Archive
from cef.cli import freeze_runtime
from scripts.cef_alternating_launcher import build_auto_config
from scripts.cef_launcher import matching_receipt
from runCEFAuto import CONFIG

source=ROOT/'experiments/cef_manual_rounds/tsp_s2025_20261110_004744_291083'
target=source.parent/'continued_s2025_20261111'
assert not target.exists(),'continuation already exists; use its resume command'
assert not (source/'search/owner.lock').exists(),'stop active search first'
old=load_json(source/'search_config.json');events=[json.loads(s) for s in (source/'search/facts.jsonl').read_text(encoding='utf-8').splitlines()]
assert load_json(source/'search/result.json')['status']=='waiting_reference'
assert not any(e['kind'] in ('training_epoch','round_complete') for e in events),'this migration is only for the unactivated first round'
assert canonical(next(e['data'] for e in events if e['kind']=='manifest'))==canonical(old)
data=source/'rounds/001/data';proposal=load_json(data/'proposal.json')
task=[json.loads(s) for s in (data/'agent_task/session/facts.jsonl').read_text(encoding='utf-8').splitlines()]
assert canonical([e['data']['value'] for e in task if e['kind']=='submitted'][-1])==canonical(proposal)
for entry in old['implementation_source_manifest']:
    relative=Path(entry['path']).resolve().relative_to(ROOT)
    assert file_hash(source/'search/runtime_snapshot'/relative)==entry['sha256']
fresh,test=build_auto_config(CONFIG,target,2025)
for key in ('evaluation_seed_manifest','solver_time_limit_s','evaluation_workers','warm_start_receipt'):
    assert canonical(old[key])==canonical(fresh[key]),'training settings changed: '+key
assert {k:v for k,v in old['alternating_data_config'].items() if k!='output_dir'}=={k:v for k,v in fresh['alternating_data_config'].items() if k!='output_dir'}
assert canonical(old['data_manifest']['train'])==canonical(fresh['data_manifest']['train'])
config=copy.deepcopy(old)
for key in ('run_dir','implementation_source_manifest','round_benchmark','evaluate_each_round','baseline_benchmark'):
    config[key]=fresh[key]
config['data_manifest']['test']=fresh['data_manifest']['test']
for key in ('evaluation_metric','distance_rule','reference_rule'):
    config['data_manifest'][key]=fresh['data_manifest'][key]
config['reference_manifest']=fresh['reference_manifest']
config=validate(config)
assert matching_receipt(config),'complete-code preflight must remain genuinely compatible'
assert not any(p.is_symlink() for p in source.rglob('*'))
shutil.copytree(source,target)
shutil.move(str(target/'search/runtime_snapshot'),str(target/'search/runtime_snapshot_before_continuation'))
for event in events:
    if event['kind']=='manifest':event['data']=config
    if event['kind']=='data_round_start':event['data']['path']=str(target/'rounds/001/data')
(target/'search/facts.jsonl').write_text(''.join(canonical(e)+'\n' for e in events),encoding='utf-8',newline='\n')
(target/'search_config.json').write_text(canonical(config),encoding='utf-8',newline='\n')
(target/'test_config.json').write_text(canonical(test),encoding='utf-8',newline='\n')
provenance=dict(source_run=str(source),source_journal=receipt(source/'search/facts.jsonl'),source_config=receipt(source/'search_config.json'),
    accepted_proposal=receipt(data/'proposal.json'),model_requests=0,completed_rounds=0,
    preserved='same accepted Data submission, task logs, initial solver, original training data, seeds, worker/time settings and reference work',
    changes='bounded-path reference evidence; current runtime; old unrounded TSPLIB metric; manual evaluation after each completed round')
(target/'continuation_provenance.json').write_text(canonical(provenance),encoding='utf-8',newline='\n')
Archive(target/'search').add('explicit_continuation',provenance)
freeze_runtime(config['run_dir'],config)
assert file_hash(target/'rounds/001/data/proposal.json')==provenance['accepted_proposal']['sha256']
print('Continuation:',target)
print('Accepted Data task preserved; model requests: 0')
