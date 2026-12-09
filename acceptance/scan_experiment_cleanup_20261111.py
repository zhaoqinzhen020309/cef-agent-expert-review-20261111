"""Read-only experiment inventory; writes reports only, never removes records."""
import csv,json,os,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'acceptance/experiment_cleanup_scan_20261111';OUT.mkdir(exist_ok=True)
stats={};summaries=[];errors=[]
names={'summary.json','result.json','launch_summary.json','validation_summary.json','series.json'}
for area in ('experiments','runs','acceptance'):
    base=ROOT/area
    if not base.exists():continue
    for folder in sorted(p for p in base.iterdir() if p.is_dir() and p!=OUT and not p.is_symlink()):
        entry=dict(path=str(folder),area=area,name=folder.name,bytes=0,files=0,latest_mtime=0,read_errors=0)
        for current,dirs,files in os.walk(folder,followlinks=False):
            dirs[:]=[d for d in dirs if not (Path(current)/d).is_symlink()]
            for name in files:
                p=Path(current)/name
                try:
                    st=p.stat();entry['bytes']+=st.st_size;entry['files']+=1;entry['latest_mtime']=max(entry['latest_mtime'],st.st_mtime)
                    relative=p.relative_to(folder)
                    if area=='experiments' and len(relative.parts)<=4 and (name in names or name.startswith('series_')) and p.suffix=='.json' and st.st_size<2_000_000:
                        data=json.loads(p.read_text(encoding='utf-8-sig'))
                        if isinstance(data,dict):
                            summaries.append(dict(path=str(p),group=folder.name,status=data.get('status'),valid=data.get('valid'),
                                mean_gap_pct=data.get('mean_gap_pct'),metric=data.get('evaluation_metric'),
                                count=data.get('count'),completed_iterations=data.get('completed_iterations'),
                                reason=str(data.get('reason',''))[:400],best_fitness=(data.get('best') or {}).get('fitness') if isinstance(data.get('best'),dict) else None))
                except (OSError,ValueError) as error:
                    entry['read_errors']+=1;errors.append(dict(path=str(p),error=str(error)[:150]))
        stats[str(folder)]=entry

# Scan code/config/docs literals, never huge experimental journals or credentials.
references=[]
skip={'experiments','runs','acceptance','data','vendor','node_modules','.git','__pycache__','runtime_snapshot','.venv'}
for current,dirs,files in os.walk(ROOT,followlinks=False):
    dirs[:]=[d for d in dirs if d not in skip and not (Path(current)/d).is_symlink()]
    for name in files:
        p=Path(current)/name
        if p.suffix.lower() not in {'.py','.json','.md','.yaml','.yml','.toml','.ps1'}:continue
        try:
            if p.stat().st_size>2_000_000:continue
            content=p.read_text(encoding='utf-8-sig').replace('\\\\','/').replace('\\','/')
            for number,line in enumerate(content.splitlines(),1):
                if 'experiments/' not in line:continue
                for match in re.finditer(r'experiments/([A-Za-z0-9_.-]+)(?:/([A-Za-z0-9_.-]+))?',line):
                    references.append(dict(file=str(p),line=number,group=match[1],run=match[2]))
        except (OSError,UnicodeError):pass
for entry in stats.values():
    refs=[r for r in references if r['group']==entry['name']] if entry['area']=='experiments' else []
    entry['reference_count']=len(refs)
    entry['entrypoint_references']=sum(Path(r['file']).parent==ROOT and Path(r['file']).suffix=='.py' for r in refs)
    entry['score_records']=sum(s['group']==entry['name'] and s['mean_gap_pct'] is not None for s in summaries)
    entry['recommendation']='先保留：当前入口引用' if entry['entrypoint_references'] else '旧探索，优先核对清理' if re.search(r'20260[78]',entry['name']) else '需按具体运行核对'
rows=sorted(stats.values(),key=lambda r:r['bytes'],reverse=True)
report=dict(scope=str(ROOT),deleted_files=0,total_bytes=sum(r['bytes'] for r in rows),folders=rows,
    experiment_summaries=summaries,literal_references=references,errors=errors,
    limitations='Literal references are conservative evidence, not a complete dynamic dependency graph. Scores with different metrics are not ranked together.')
(OUT/'inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
with (OUT/'folders.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(json.dumps(dict(total_gib=report['total_bytes']/2**30,folder_count=len(rows),summary_records=len(summaries),
    errors=len(errors),largest=[dict(name=r['area']+'/'+r['name'],gib=round(r['bytes']/2**30,3),files=r['files'],
        refs=r['reference_count'],entry_refs=r['entrypoint_references'],recommendation=r['recommendation']) for r in rows[:18]],report=str(OUT)),ensure_ascii=False,indent=2))
