import ast,collections,hashlib,json,os,re,shutil,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'acceptance/github_expert_export_20261111'
OUT=REPO/'updates/20261112'
assert not (OUT/'manifest.json').exists()
OUT.mkdir(parents=True,exist_ok=True)
runs=[ROOT/'experiments/cef_focused_tasks/tsp_s2025_20261112_004712_425467',
      ROOT/'experiments/cef_focused_tasks/continued_s2025_20261112_cumulative']
secrets=[]
for line in (ROOT/'.env').read_text(encoding='utf-8-sig').splitlines():
    if '=' in line and not line.lstrip().startswith('#'):
        k,v=line.split('=',1);v=v.strip().strip('\"\'')
        if any(t in k.lower() for t in ('key','token','password','secret')) and len(v)>10:secrets.append(v.encode())
pattern=re.compile(rb'(?<![A-Za-z0-9_])(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9_])')
entries=[];redactions=[];unparsed=[]
def clean(raw,label):
    if b'\x00' in raw[:4096]:return raw
    old=raw
    for secret in secrets:raw=raw.replace(secret,b'[REDACTED_CREDENTIAL]')
    raw=pattern.sub(b'[REDACTED_CREDENTIAL]',raw)
    if old!=raw:redactions.append(label)
    return raw
def digest(raw):return hashlib.sha256(raw).hexdigest()
def item(path,label):
    raw=path.read_bytes();published=clean(raw,label)
    entries.append(dict(path=label,source=str(path),bytes=len(published),source_sha256=digest(raw),sha256=digest(published),redacted=raw!=published))
    return published

# Complete first-party workflow, helpers, task implementations and tests; no environment secrets/binaries.
sources=set()
for folder in ('cef','core','problems','agent_ahd','scripts','tests'):
    if (ROOT/folder).exists():sources.update((ROOT/folder).rglob('*.py'))
sources.update(ROOT.glob('*.py'))
for path in sorted(sources):
    if '__pycache__' in path.parts or 'vendor' in path.parts:continue
    label='code/0921/'+path.relative_to(ROOT).as_posix();target=OUT/label;target.parent.mkdir(parents=True,exist_ok=True)
    raw=item(path,label);ast.parse(raw.decode('utf-8-sig'),filename=label);target.write_bytes(raw)
for name in ('AGENTS.md','PROJECT_MEMORY.md'):
    path=ROOT/name;(OUT/'code/0921'/name).write_bytes(item(path,'code/0921/'+name))
for path in (ROOT/'docs').glob('*20261112*'):
    if path.is_file():
        target=OUT/'docs'/path.name;target.parent.mkdir(exist_ok=True);target.write_bytes(item(path,'docs/'+path.name))
for name in ('additional_research_audit.json','analysis.json','tsplib_comparison.csv'):
    p=ROOT/'acceptance/focused_round1_20261112'/name
    if p.exists():
        target=OUT/'analysis/round1'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(item(p,'analysis/round1/'+name))
for p in (ROOT/'acceptance').glob('round2_focused_comparison_20261112.json'):
    target=OUT/'analysis'/p.name;target.write_bytes(item(p,'analysis/'+p.name))

queue=collections.deque(p for r in runs for p in r.rglob('*') if p.is_file())
seen=set();archive=ROOT/'acceptance/two_rounds_20261112.zip'
def references(value):
    if isinstance(value,str):
        if value.lower().startswith(str(ROOT).lower()):
            p=Path(value)
            if p.is_file():queue.append(p)
    elif isinstance(value,dict):
        for v in value.values():references(v)
    elif isinstance(value,list):
        for v in value:references(v)
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
    while queue:
        p=queue.popleft().resolve()
        if p in seen:continue
        seen.add(p)
        if not p.is_relative_to(ROOT) or '__pycache__' in p.parts or p.name.startswith('.env') or p.suffix.lower() in ('.pyc','.dll','.pyd','.exe','.lock','.tmp'):continue
        label='project/'+p.relative_to(ROOT).as_posix()
        raw=item(p,label);z.writestr(label,raw)
        if p.suffix.lower() in ('.json','.jsonl'):
            try:
                if p.suffix.lower()=='.json':references(json.loads(raw))
                else:
                    for line in raw.splitlines():
                        if line.strip():references(json.loads(line))
            except (ValueError,UnicodeError):unparsed.append(dict(path=label,reason='Preserved raw worker/model artifact; not parseable JSON, so no transitive references extracted'))
    print('Archived files',len(seen),flush=True)
parts=[];dest=OUT/'archives';dest.mkdir(exist_ok=True)
with archive.open('rb') as f:
    i=0
    while raw:=f.read(45*1024*1024):
        i+=1;p=dest/f'two_rounds.zip.part{i:03d}';p.write_bytes(raw);parts.append(dict(path=p.relative_to(OUT).as_posix(),bytes=len(raw),sha256=digest(raw)))
manifest=dict(repository='zhaoqinzhen020309/cef-agent-expert-review-20261111',runs=[str(r) for r in runs],entries=entries,
    archive_sha256=digest(archive.read_bytes()),archive_bytes=archive.stat().st_size,parts=parts,redactions=redactions,unparsed_json_artifacts=unparsed,
    note='Current code and historical runtime snapshots are distinct. Absolute paths remain for provenance; archive project/ mirrors the original project relative paths. Vendor binaries and credentials excluded.')
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for e in entries:
        if e['path'].startswith('project/'):assert digest(z.read(e['path']))==e['sha256']
        else:assert digest((OUT/e['path']).read_bytes())==e['sha256']
print(json.dumps(dict(files=len(entries),archive_mb=manifest['archive_bytes']/1024**2,parts=len(parts),redactions=len(redactions))))
