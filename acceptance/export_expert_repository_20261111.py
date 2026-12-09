"""Read-only snapshot exporter; never modifies the running experiment."""
import ast,collections,datetime,hashlib,json,os,re,shutil,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/cef_manual_rounds/continued_s2025_20261111'
OUT=ROOT/'acceptance/github_expert_export_20261111'
assert not OUT.exists(),'export already exists'
OUT.mkdir();(OUT/'artifacts').mkdir();(OUT/'manifests').mkdir()
secrets=set()
env=ROOT/'.env'
if env.exists():
    for line in env.read_text(encoding='utf-8-sig').splitlines():
        if '=' not in line or line.lstrip().startswith('#'):continue
        k,v=line.split('=',1);v=v.strip().strip('\"\'')
        if any(s in k.lower() for s in ('key','token','password','secret')) and len(v)>=12:secrets.add(v.encode())
for k,v in os.environ.items():
    if any(s in k.lower() for s in ('api_key','apikey','access_token','secret','password')) and len(v)>=16:secrets.add(v.encode())
pattern=re.compile(rb'(?<![A-Za-z0-9_])(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9_])')
manifest=[];redactions=[]
def digest(b):return hashlib.sha256(b).hexdigest()
def sanitize(raw,label):
    if b'\x00' in raw[:4096]:return raw
    before=raw
    for secret in sorted(secrets,key=len,reverse=True):raw=raw.replace(secret,b'[REDACTED_CREDENTIAL]')
    raw,n=pattern.subn(b'[REDACTED_CREDENTIAL]',raw)
    if raw!=before:redactions.append(dict(file=label,reason='credential value masked in exported copy only'))
    return raw
def emit(raw,label,origin,archive=None):
    cleaned=sanitize(raw,label)
    if archive:archive.writestr(label,cleaned)
    else:
        p=OUT/label;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(cleaned)
    manifest.append(dict(path=label,container='artifacts/round_001_full_trace.zip' if archive else 'repository',
        source=str(origin),source_bytes=len(raw),published_bytes=len(cleaned),
        source_sha256=digest(raw),published_sha256=digest(cleaned),redacted=raw!=cleaned))
def records(path):
    with path.open('rb') as f:
        for line in f:
            try:yield line,json.loads(line)
            except json.JSONDecodeError:break
events=[r for _,r in records(RUN/'search/facts.jsonl')]
start2=next(r for r in events if r['kind']=='manual_step_requested' and r['data']['target_round']==2)
cut=start2['time'];first=next(r for r in events if r['kind']=='round_complete' and r['data']['round']==1)
def journal(path,label,z):
    raw=b''.join(line for line,r in records(path) if r['time']<cut)
    emit(raw,label,path,z)
def tree(path,prefix,z,filter_time=False):
    if not path.exists():return
    for file in sorted(path.rglob('*')):
        if not file.is_file() or '__pycache__' in file.parts or file.suffix.lower() in ('.pyc','.lock','.tmp'):continue
        if filter_time and file.stat().st_mtime>=cut:continue
        emit(file.read_bytes(),prefix+'/'+file.relative_to(path).as_posix(),file,z)

# Core workflow and dependencies, excluding vendored binaries and private env files.
code=set((ROOT/'cef').glob('*.py'))|set((ROOT/'cef/seeds').rglob('*.py'))
code|=set((ROOT/'core').glob('*.py'))
code|={p for p in (ROOT/'scripts').glob('*.py') if 'cef' in p.name.lower()}
for name in ('runCEFAuto.py','runCEF.py','runDataAgent.py','resumeCEFTools.py','resumeCEF.py',
             'resumeCEFData.py','resumeCEFSubmission.py','watchCEF.py','cef_log_output.py'):
    if (ROOT/name).exists():code.add(ROOT/name)
for p in sorted(code):emit(p.read_bytes(),'code/0921/'+p.relative_to(ROOT).as_posix(),p)
tests=[p for p in (ROOT/'tests').glob('test_cef_*.py')]
for p in tests:emit(p.read_bytes(),'code/0921/tests/'+p.name,p)
for name in ('PROJECT_MEMORY.md','AGENTS.md'):
    emit((ROOT/name).read_bytes(),'code/0921/'+name,ROOT/name)
doc=next((ROOT/'docs').glob('CEF_*20261111.md'))
emit(doc.read_bytes(),'docs/PROJECT_EXPERT_BRIEFING_ZH.md',doc)
emit(doc.read_bytes(),'README.md',doc)

archive=OUT/'artifacts/round_001_full_trace.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9,allowZip64=True) as z:
    tree(RUN/'rounds/001','rounds/001',z)
    for task in ('step_0_planner','step_0_editor'):
        tree(RUN/'search/agent_tasks'/task,'search/agent_tasks/'+task,z)
    for part in ('search','data_agent','measurements'):
        journal(RUN/part/'facts.jsonl',part+'/facts.jsonl',z)
    for name in ('progress.log','console.raw.log'):
        # Keep original first-round console prefix, before Round 2 command entry.
        raw=(RUN/name).read_bytes()
        marker=raw.find(b'Round 2 | manual')
        if marker<0:marker=raw.find(b'Round 2/')
        if marker>=0:raw=raw[:marker]
        emit(raw,name,RUN/name,z)
    for name in ('search_config.json','test_config.json','continuation_provenance.json'):
        emit((RUN/name).read_bytes(),name,RUN/name,z)
    for name in ('search/integration_summary.json','search/round_feedback/001.json','search/training_epochs/001.json'):
        p=RUN/name
        if p.exists():emit(p.read_bytes(),name,p,z)
    # Snapshot blobs are immutable content-addressed values. Include those existing
    # before round 2; full first-round tool artifact trees are already copied above.
    for folder in ('snapshots','sources'):
        tree(RUN/'search'/folder,'search/'+folder,z,filter_time=True)
    tree(RUN/'round_benchmarks/001','round_benchmarks/001',z)
    tree(RUN/'starting_solver_tsplib29_unrounded_20261111_102715_190307','baseline/starting_solver_tsplib29_unrounded',z)
    # These frozen sources describe current runtime. Also publish round-1 source
    # versions of the two files changed later for automatic reconnection.
    tree(RUN/'search/runtime_snapshot','runtime/current_frozen',z)
    tree(RUN/'search/runtime_snapshot_before_continuation','runtime/before_continuation',z)
    for name in ('model.py','tool_session.py'):
        p=ROOT/'acceptance/network_reconnect_20261111/saved_run_before/cef'/name
        emit(p.read_bytes(),'runtime/round1_overrides/cef/'+name,p,z)
    # Underlying original64 and frozen supplement are small enough to retain, so
    # actual training coordinates/references remain available without prompt parsing.
    original=json.loads((RUN/'search_config.json').read_text(encoding='utf-8'))['data_manifest']['train'][:64]
    for row in original:
        p=Path(row['path']);emit(p.read_bytes(),'training/original64/'+p.name,p,z)
    p=Path(json.loads((RUN/'search_config.json').read_text(encoding='utf-8'))['warm_start_source'])
    emit(p.read_bytes(),'baseline/warm_start_solver.py',p,z)
    emit(json.dumps(first,ensure_ascii=False,indent=2).encode(),'round1_complete_event.json',RUN/'search/facts.jsonl',z)
    emit(json.dumps(dict(cutoff_before_round2_request=cut,round1_complete_time=first['time'],
        note='Shared JSONL streams are exact original-line prefixes by timestamp, retaining original sequence numbers; sessions/workspaces are complete; current configs include explicit later transport repair.'),indent=2).encode(),'EXPORT_BOUNDARY.json','exporter',z)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
report=dict(created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    source_run=str(RUN),round1_complete_time=first['time'],cutoff=cut,file_count=len(manifest),
    input_bytes=sum(r['source_bytes'] for r in manifest),zip_bytes=archive.stat().st_size,
    zip_sha256=digest(archive.read_bytes()),redactions=redactions,entries=manifest)
(OUT/'manifests/EXPORT_MANIFEST.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print(json.dumps({k:report[k] for k in ('file_count','input_bytes','zip_bytes','zip_sha256','redactions')},ensure_ascii=False,indent=2))
