"""Read-only network diagnosis; never prints authentication or runs a search."""
import json,sys,time,urllib.request,urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_010857_877677'
c=json.loads((RUN/'search_config.json').read_text())
print('identity',{k:c.get(k) for k in ('endpoint','route','model_snapshot')})
requests=[];responses=[]
for line in (RUN/'data_agent/facts.jsonl').open(encoding='utf-8'):
    if '"kind": "provider_request"' in line: requests.append(json.loads(line)['data'])
    elif '"kind": "provider_response"' in line: responses.append(json.loads(line)['data'])
last=requests[-1]
print('last_request',dict(count=len(requests),messages=len(last['messages']),bytes=len(json.dumps(last).encode()),
                          previous_bytes=len(json.dumps(requests[-2]).encode())))
print('last_error',responses[-1].get('error_chain'))
results=[]
for name,handler in [('no_http_proxy',urllib.request.ProxyHandler({})),('system_http_proxy',urllib.request.ProxyHandler())]:
    opener=urllib.request.build_opener(handler)
    for endpoint in ['/models','/user/balance']:
        started=time.monotonic()
        req=urllib.request.Request(c['endpoint'].rstrip('/')+endpoint)
        try:
            with opener.open(req,timeout=20) as r: status,body,headers=r.status,r.read(2000),dict(r.headers)
        except urllib.error.HTTPError as r: status,body,headers=r.code,r.read(2000),dict(r.headers)
        except Exception as e:
            results.append(dict(route=name,path=endpoint,error=repr(e)));continue
        results.append(dict(route=name,path=endpoint,status=status,body=body.decode('utf-8',errors='replace'),
                            headers={k:v for k,v in headers.items() if k.lower() in ('server','content-type','x-cache','x-amz-cf-id')},seconds=time.monotonic()-started))
print(json.dumps(results,ensure_ascii=False,indent=2))
(ROOT/'acceptance/cloudfront_route_diagnosis.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
