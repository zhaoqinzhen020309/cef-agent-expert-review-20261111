"""Two complete offline rounds: fake models, real generation/reference/execution.

Formal 64+64 instance shapes and one final TSPLIB29 invocation are exercised.
The fixture solver is deliberately trivial. This tests integration, not quality.
"""
from pathlib import Path
import copy
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from test_cef_alternating import AlgorithmFake,SOURCE
from test_cef_instance_design import GENERATOR
from cef.alternating import AlternatingEngine,DataRoundProvider
from cef.cli import freeze_runtime
from cef.config import load_json
from cef.store import canonical
from scripts.cef_alternating_launcher import build_auto_config,finish_search
from runCEFAuto import CONFIG


class DataFake:
    def __init__(self):self.inputs=[]
    def call(self,role,payload):
        self.inputs.append(copy.deepcopy(payload))
        source=GENERATOR if len(self.inputs)==1 else GENERATOR.replace('rng.random((n_cities, 2))','(rng.random((n_cities, 2)) ** 2)')
        compile(source,'offline_data_fixture','exec')
        return dict(generator_source=source,parameters={},reason='offline integration fixture')


def main():
    folder=ROOT/'acceptance/native_full_replay_20261103_v2';folder.mkdir(exist_ok=False)
    warm=folder/'fixture_solver.py';warm.write_text(SOURCE,encoding='utf-8',newline='\n')
    c,test=build_auto_config(dict(CONFIG,rounds=2,workers=4,common_start_probe=False,initial_solver=warm),folder,2025)
    (folder/'search_config.json').write_text(canonical(c),encoding='utf-8',newline='\n')
    freeze_runtime(c['run_dir'],c)
    algorithm=AlgorithmFake();data=DataFake()
    engine=AlternatingEngine(c,algorithm,DataRoundProvider(c['alternating_data_config'],data))
    start=time.monotonic();result=engine.run()
    if result['status']!='finished':raise AssertionError(result)
    assert len(engine.archive.of('round_complete'))==2
    assert len(engine.archive.of('package'))==2 and algorithm.edits==2
    assert len(data.inputs)==2
    assert data.inputs[1]['previous_results'][-1]['global_round']==1
    assert all(len(e['data_manifest']['train'])==128 for e in [load_json(r['artifact']['path']) for r in engine.archive.of('training_epoch')])
    tested=finish_search(engine,c,test,folder,result)
    assert tested['valid']
    summary=dict(status='passed',seconds=time.monotonic()-start,rounds=2,data_model_calls=len(data.inputs),
        algorithm_editor_calls=algorithm.edits,real_model_requests=0,formal_shape='original64 + supplement64',
        formal_executions=len(engine.archive.of('execution')),final_test_instances=len(test['instances']),
        final_test_valid=tested['valid'],scope='offline fixtures; integration only, no algorithm quality claim')
    (folder/'integration_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
