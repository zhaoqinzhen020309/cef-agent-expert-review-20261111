"""Two recorded provider-only replays. Never execute generated tools/code."""
import asyncio,json,os,sys,time
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.cli import load_env
from cef.model import Model,complete_usage
load_env(ROOT/'.env')
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_143950_702029_recovered_20261108_213824'
OUT=ROOT/'experiments/connectivity_checks'/('native_stream_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
OUT.mkdir(parents=True)
config=json.loads((RUN/'search_config.json').read_text())
last=None;requests={};longest=None
for line in (RUN/'search/facts.jsonl').open(encoding='utf-8'):
    event=json.loads(line)
    if event['kind']=='provider_request':
        last=event['data'];requests[event['seq']]=last
    elif event['kind']=='provider_response' and not event['data'].get('error_chain'):
        if event['data'].get('request_seq') in requests and (longest is None or event['data']['elapsed']>longest[0]):
            longest=(event['data']['elapsed'],requests[event['data']['request_seq']])
if '--historical-long' in sys.argv:
    assert longest
    last=longest[1]
    print('Historical long request elapsed:',longest[0],flush=True)
assert last
model=Model.__new__(Model);model.config=dict(config,console_progress=True)
model.key=os.environ[config['api_key_env']];model.endpoint=config['endpoint']
request=dict(last['request_parameters'],messages=last['messages'],stream=True,stream_options={'include_usage':True})
print('Acceptance:',OUT,flush=True)
results=[]
for index in range(1 if '--historical-long' in sys.argv else 2):
    state=dict(message=None,usage=None,finish=None,request_id=None,provider_response_id=None)
    started=time.monotonic();error=None
    try:
        asyncio.run(model._receive_native(request,180,state))
        assert complete_usage(state['usage'])
        for call in state['message'].get('tool_calls',[]):json.loads(call['function']['arguments'])
    except Exception as exc:error=type(exc).__name__+': '+str(exc)
    (OUT/f'response_{index}.json').write_text(json.dumps(dict(state=state,error=error),ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
    result=dict(index=index,elapsed=time.monotonic()-started,error=error,usage=state['usage'],
                finish=state['finish'],stream_observation=state.get('stream_observation'),
                tool_calls=len((state['message'] or {}).get('tool_calls',[])),
                reasoning_chars=len((state['message'] or {}).get('reasoning_content','')),
                tools_executed=0)
    results.append(result)
    (OUT/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps(result),flush=True)
    if error:raise RuntimeError(error)
print('PASS: complete native responses; no research tool executed',flush=True)
