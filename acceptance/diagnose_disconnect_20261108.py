"""Isolated transport evidence. No search writes, no retries, no secret output."""
import json,os,socket,time,urllib.request,urllib.error,sys
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cef.cli import load_env
load_env(ROOT/'.env')
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_143950_702029_recovered_20261108_213824'
OUT=ROOT/'experiments/connectivity_checks'/('disconnect_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
OUT.mkdir(parents=True)
c=json.loads((RUN/'search_config.json').read_text())
requests={};stats=[];failed=None
for line in (RUN/'search/facts.jsonl').open(encoding='utf-8'):
    e=json.loads(line);d=e['data']
    if e['kind']=='provider_request':requests[e['seq']]=d
    if e['kind']=='provider_response':
        r=requests.get(d.get('request_seq'))
        if not r:continue
        stats.append(dict(seq=e['seq'],role=d['role'],elapsed=d['elapsed'],error=d.get('error_chain'),
                          input_tokens=(d.get('usage') or {}).get('prompt_tokens'),
                          request_bytes=len(json.dumps(r['messages']).encode()),stream=r['request_parameters'].get('stream')))
        if d.get('error_chain'):failed=r
identity={k:c.get(k) for k in ('endpoint','route','request_timeout_s','model_snapshot','model_sampling')}
identity['dns']=socket.gethostbyname_ex('api.deepseek.com')
identity['auth_available']=bool(os.environ.get(c['api_key_env']))
(OUT/'history.json').write_text(json.dumps(dict(identity=identity,requests=stats),indent=2),encoding='utf-8',newline='\n')
print('OUTPUT',OUT,flush=True)
print('IDENTITY',json.dumps(identity),flush=True)
print('FAILURES',json.dumps([s for s in stats if s['error']]),flush=True)
assert failed and identity['auth_available']
base=dict(failed['request_parameters']);base['messages']=failed['messages']
base.update(base.pop('extra_body',{}))
results=[]
for stream in (False,True):
    body=dict(base,stream=stream)
    if stream:body['stream_options']={'include_usage':True}
    name='stream' if stream else 'nonstream'
    result=dict(mode=name,started=datetime.now().isoformat(),bytes=0,events=[],usage=None)
    start=time.monotonic();raw=bytearray()
    try:
        req=urllib.request.Request(c['endpoint'].rstrip('/')+'/chat/completions',data=json.dumps(body).encode(),
            headers={'Authorization':'Bearer '+os.environ[c['api_key_env']],'Content-Type':'application/json'})
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req,timeout=180) as response:
            result['headers_elapsed']=time.monotonic()-start
            result['status']=response.status
            result['headers']={k:v for k,v in response.headers.items() if k.lower() in ('server','transfer-encoding','content-type','x-cache','x-amz-cf-id','x-request-id','connection')}
            print(name,'HEADERS',result['headers_elapsed'],result['headers'],flush=True)
            while True:
                block=response.read1(65536)
                if not block:break
                raw.extend(block)
                result['events'].append(dict(seconds=round(time.monotonic()-start,3),bytes=len(block)))
                if time.monotonic()-start>180:raise TimeoutError('diagnostic total deadline')
        if stream:
            result['done']=b'data: [DONE]' in raw
            for line in raw.splitlines():
                if line.startswith(b'data: {'):
                    item=json.loads(line[6:])
                    if item.get('usage'):result['usage']=item['usage']
        else:
            item=json.loads(raw);result['usage']=item.get('usage')
            result['finish_reason']=item.get('choices',[{}])[0].get('finish_reason')
        result['complete']=True
    except Exception as error:
        result['error']=type(error).__name__+': '+str(error)
    result['elapsed']=time.monotonic()-start;result['bytes']=len(raw)
    (OUT/(name+'.body')).write_bytes(raw)
    (OUT/(name+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8',newline='\n')
    results.append(result)
    print('RESULT',name,{k:v for k,v in result.items() if k not in ('headers','events')},flush=True)
(OUT/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8',newline='\n')
