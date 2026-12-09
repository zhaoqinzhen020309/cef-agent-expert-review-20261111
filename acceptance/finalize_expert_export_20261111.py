import ast,hashlib,importlib.metadata,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'acceptance/github_expert_export_20261111'
manifest=json.loads((OUT/'manifests/EXPORT_MANIFEST.json').read_text(encoding='utf-8'))
# Preserve the package shim used by the actual Windows process runner.
for name in ('agent_ahd/__init__.py',):
    src=ROOT/name;dst=OUT/'code/0921'/name;dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)
    raw=dst.read_bytes();manifest['entries'].append(dict(path='code/0921/'+name,container='repository',
        source=str(src),source_bytes=len(raw),published_bytes=len(raw),source_sha256=hashlib.sha256(raw).hexdigest(),
        published_sha256=hashlib.sha256(raw).hexdigest(),redacted=False))
parts=[];archive=OUT/'artifacts/round_001_full_trace.zip'
with archive.open('rb') as f:
    i=0
    while raw:=f.read(56*1024*1024):
        i+=1;name=f'round_001_full_trace.zip.part{i:03d}'
        p=OUT/'artifacts'/name;p.write_bytes(raw)
        parts.append(dict(path='artifacts/'+name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
whole=hashlib.sha256()
for p in parts:
    with (OUT/p['path']).open('rb') as f:
        while b:=f.read(1024*1024):whole.update(b)
assert whole.hexdigest()==manifest['zip_sha256']
# Keep the original verified ZIP locally, outside the repository checkout.
saved=ROOT/'acceptance/expert_round_001_trace_full_20261111.zip'
assert not saved.exists()
archive.rename(saved)
manifest['archive_parts']=parts;manifest['file_count']=len(manifest['entries'])
manifest['input_bytes']=sum(r['source_bytes'] for r in manifest['entries'])
(OUT/'manifests/EXPORT_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
versions=[]
for package in ('numpy','openai','httpx','pyscipopt'):
    versions.append(package+'=='+importlib.metadata.version(package))
(OUT/'code/0921/requirements-review.txt').write_text('\n'.join(versions)+'\n',encoding='utf-8',newline='\n')
(OUT/'code/0921/.env.example').write_text('apikey=REPLACE_WITH_YOUR_OWN_DEEPSEEK_KEY\n',encoding='utf-8',newline='\n')
(OUT/'.gitignore').write_text('.env\n__pycache__/\n*.pyc\nround1_trace/\n*.reassembled.zip\n',encoding='utf-8',newline='\n')
for p in (OUT/'code').rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
print(json.dumps(dict(archive_parts=parts,source_files=len(list((OUT/'code').rglob('*.py'))),
    redactions=len(manifest['redactions']),zip_sha256=whole.hexdigest()),indent=2))
