"""Freeze the source diff and syntax evidence for manual-round delivery."""
import ast,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BACKUP=ROOT.parent/'backups/cef_before_manual_rounds_20261110_003002'
OUT=ROOT/'acceptance/manual_rounds_20261110_review';OUT.mkdir(exist_ok=True)
changes=[]
with zipfile.ZipFile(BACKUP/'code.zip') as archive:
    for entry in archive.infolist():
        if entry.is_dir():continue
        path=ROOT/entry.filename;old=archive.read(entry)
        if path.read_bytes()!=old:
            changes.append(dict(path=entry.filename,before=hashlib.sha256(old).hexdigest(),
                after=hashlib.sha256(path.read_bytes()).hexdigest()))
files=sorted(set((ROOT/'cef').glob('*.py'))|set((ROOT/'scripts').glob('*.py'))|set(ROOT.glob('*.py'))|
    {ROOT/'tests/test_cef_manual_rounds.py'})
sources={}
for path in files:
    raw=path.read_bytes();ast.parse(raw.decode('utf-8-sig'),filename=str(path))
    sources[path.relative_to(ROOT).as_posix()]=hashlib.sha256(raw).hexdigest()
result=dict(backup=str(BACKUP),changes=changes,python_syntax_valid=True,current_sources=sources,
    new_files=['tests/test_cef_manual_rounds.py','docs/cef_tool_loop/MANUAL_ROUNDS_PLAN_20261110.md',
        'docs/cef_tool_loop/MANUAL_ROUNDS_GUIDE_20261110.md'],formal_experiment_started=False,deepseek_requests=0)
(OUT/'final_sources.json').write_text(json.dumps(result,indent=2),encoding='utf-8',newline='\n')
print('Source review:',len(changes),'changed existing files;',len(sources),'Python files parsed')
