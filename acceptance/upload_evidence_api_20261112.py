import subprocess,json,urllib.request,urllib.error,ssl,base64,hashlib,concurrent.futures,threading
from pathlib import Path
root=Path('acceptance/github_expert_export_20261111');state=Path('acceptance/github_blob_upload_20261112.json')
r=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',text=True,capture_output=True,check=True)
v=dict(x.split('=',1) for x in r.stdout.splitlines() if '=' in x)
headers={'Authorization':'Bearer '+v['password'],'Accept':'application/vnd.github+json','Content-Type':'application/json'}
ctx=ssl.create_default_context();ctx.load_verify_locations('C:/Program Files/Git/mingw64/etc/ssl/certs/ca-bundle.crt')
base='https://api.github.com/repos/zhaoqinzhen020309/cef-agent-expert-review-20261111/'
def api(path,data=None,method=None):
 req=urllib.request.Request(base+path,data=None if data is None else json.dumps(data).encode(),headers=headers,method=method)
 with urllib.request.build_opener(urllib.request.ProxyHandler({'https':'http://127.0.0.1:7890'}),urllib.request.HTTPSHandler(context=ctx)).open(req,timeout=60) as q:return json.load(q)
cache=json.loads(state.read_text()) if state.exists() else {};lock=threading.Lock()
def upload(rel):
 b=(root/rel).read_bytes();sha=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
 if cache.get(rel)==sha:return rel,sha
 for attempt in range(8):
  try:
   out=api('git/blobs',{'content':base64.b64encode(b).decode(),'encoding':'base64'})
   if out['sha']!=sha:raise ValueError('blob SHA mismatch')
   with lock:
    cache[rel]=sha;state.write_text(json.dumps(cache),encoding='utf-8');print(f'API verified {len(cache)} files: {Path(rel).name}',flush=True)
   return rel,sha
  except Exception as e:
   print(f'{Path(rel).name} attempt {attempt+1}: {type(e).__name__} {getattr(e,"code","")}',flush=True)
   if attempt==7:raise
ref=api('git/ref/heads/main');parent=ref['object']['sha'];commit=api('git/commits/'+parent)
m=json.loads((root/'updates/20261112/manifest.json').read_text(encoding='utf-8'))
jobs=['updates/20261112/'+x['path'] for x in m['parts'][3:]]+['updates/20261112/manifest.json.gz','updates/20261112/unpack.py','updates/20261112/README_ZH.md']
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:uploaded=list(pool.map(upload,jobs))
tree=api('git/trees',{'base_tree':commit['tree']['sha'],'tree':[{'path':p,'mode':'100644','type':'blob','sha':s} for p,s in uploaded]+[{'path':'updates/20261112/manifest.json','mode':'100644','type':'blob','sha':None}]})
c=api('git/commits',{'message':'Complete verified two-round experiment evidence archive','tree':tree['sha'],'parents':[parent]})
api('git/refs/heads/main',{'sha':c['sha'],'force':False},'PATCH')
print('REMOTE COMPLETE',c['sha'],flush=True)
