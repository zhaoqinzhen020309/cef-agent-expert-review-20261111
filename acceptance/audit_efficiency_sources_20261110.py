"""Snapshot-bound source review and frozen legacy-test comparison, no APIs."""
import ast,hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'acceptance/exploration_efficiency_20261110_review';OUT.mkdir(exist_ok=True)
BACKUPS=ROOT.parent/'backups'
summaries=[]
for name in ('cef_before_measured_loop_20261109_230051','cef_before_exploration_efficiency_20261109_235606'):
    with zipfile.ZipFile(BACKUPS/name/'code.zip') as archive:
        changes=[]
        for entry in archive.infolist():
            if entry.is_dir():continue
            path=ROOT/entry.filename
            old=archive.read(entry)
            if not path.is_file() or path.read_bytes()!=old:
                changes.append(dict(path=entry.filename,before=hashlib.sha256(old).hexdigest(),
                    after=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None))
        summaries.append(dict(backup=name,changes=changes))
        if 'exploration_efficiency' in name:
            snapshot=Path(tempfile.mkdtemp(prefix='cef_frozen_pre_efficiency_'))
            for entry in archive.infolist():
                target=(snapshot/entry.filename).resolve()
                if not target.is_relative_to(snapshot):raise ValueError('unsafe archive member')
            archive.extractall(snapshot)
            completed=subprocess.run([sys.executable,'-m','pytest','tests/test_cef_source_evidence.py','-q',
                '--confcutdir='+str(snapshot),'--junitxml='+str(OUT/'baseline_legacy_source_evidence.xml')],
                cwd=snapshot,capture_output=True,text=True)
            (OUT/'baseline_legacy_source_evidence.log').write_text(completed.stdout+completed.stderr,encoding='utf-8',newline='\n')
            summaries[-1]['legacy_test_comparison']=dict(snapshot=str(snapshot),exit_code=completed.returncode,
                explanation='Four tests target removed legacy APIs. Preserve failures; do not restore a retired framework merely to satisfy stale tests.')
            summaries[-1]['legacy_api_sources_unchanged']=all(archive.read(p)==(ROOT/p).read_bytes() for p in ('cef/engine.py','cef/feedback.py'))
(OUT/'source_review.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8',newline='\n')
files=sorted(set((ROOT/'cef').glob('*.py'))|set((ROOT/'scripts').glob('*.py'))|set(ROOT.glob('*.py'))|
    {ROOT/'tests/test_cef_exploration_efficiency.py',ROOT/'tests/test_cef_measured_loop.py'})
sources={}
for path in files:
    raw=path.read_bytes();ast.parse(raw.decode('utf-8-sig'),filename=str(path))
    sources[path.relative_to(ROOT).as_posix()]=hashlib.sha256(raw).hexdigest()
(OUT/'final_sources.json').write_text(json.dumps(dict(python_syntax_valid=True,files=sources),indent=2),encoding='utf-8',newline='\n')
print(json.dumps([dict(backup=s['backup'],changed_files=len(s['changes']),
    legacy_api_sources_unchanged=s.get('legacy_api_sources_unchanged')) for s in summaries]))
