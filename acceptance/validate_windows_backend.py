"""Real-case Windows backend acceptance. WSL launches forbidden; no LLM calls."""
import sys,json,shutil,subprocess,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.reference_windows import solve_tsp_reference,ensure_backend_ready,backend_manifest
from cef.reference_jobs import validate_reference
from cef.integrated_data import IntegratedDataProvider,validate_rows
from cef.recipes import normalize_rules
from cef.data import receipt
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_010857_877677'
DATA=RUN/'rounds/001/data'
OUT=ROOT/'acceptance/windows_reference_backend_20261108';OUT.mkdir(parents=True,exist_ok=True)
Popen=subprocess.Popen;Run=subprocess.run
launches=[]
def guard(function):
    def call(args,*a,**kw):
        if 'wsl' in Path(args[0]).name.lower():raise AssertionError('WSL must never be called')
        return function(args,*a,**kw)
    return call
before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (RUN/'search/facts.jsonl',RUN/'data_agent/facts.jsonl')}
report=dict(model_requests=0,wsl_calls_allowed=False,original_journals_unchanged=False)
with patch('subprocess.Popen',guard(Popen)),patch('subprocess.run',guard(Run)):
    ensure_backend_ready()
    root=OUT/'real64';root.mkdir(exist_ok=True)
    shutil.copytree(DATA/'generated',root/'generated',dirs_exist_ok=True)
    settings=json.loads((DATA/'stage.json').read_text())['settings']
    plan=json.loads((DATA/'dispatch.json').read_text());rules=normalize_rules(json.loads((DATA/'proposal.json').read_text()))
    provider=IntegratedDataProvider(settings,None);by_version={r['version']:r for r in rules}
    def prepare(item):return provider.prepare_case(root,item,by_version[item['rule_version']],settings)
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=[]
        for r in pool.map(prepare,plan):
            rows.append(r)
            if len(rows)%8==0:print('Windows preparation',len(rows),'/64',flush=True)
    validate_rows(rows)
    with patch('cef.integrated_data.independent_reference',side_effect=AssertionError('completed references must be reused')):
        assert [prepare(item) for item in plan]==rows
    references=[json.loads(Path(r['reference_record']['path']).read_text()) for r in rows]
    report['real64']=dict(passed=True,count=len(rows),elapsed_s=time.monotonic()-started,
        unique_reference_proofs=len({r['reference_work']['proof']['sha256'] for r in references}),
        cache_hits=sum(bool(r.get('cache_hit')) for r in references),cold_resume_reuses_all=True)
    config=json.loads((RUN/'search_config.json').read_text());cases=[]
    for row in config['data_manifest']['train'][:4]:
        with np.load(row['path']) as z:d=np.asarray(z['distance_matrix'])
        cases.append((row['id'],d,row['reference']))
    rng=np.random.default_rng(923)
    grid=np.array([(x/9,y/9) for x in range(10) for y in range(10)])+rng.uniform(-.001,.001,(100,2))
    theta=np.linspace(0,2*np.pi,100,endpoint=False);ring=np.stack([.5+.4*np.cos(theta),.5+.4*np.sin(theta)],axis=1)
    clustered=np.vstack([rng.normal((i%2,i//2),.025,(25,2)) for i in range(4)])
    for name,xy in [('perturbed_grid',grid),('ring',ring),('clustered',clustered)]:
        cases.append((name,np.linalg.norm(xy[:,None]-xy[None,:],axis=2),None))
    def check(item):
        name,d,old=item
        r=solve_tsp_reference(d,seconds=60,checkpoint_path=OUT/'crosschecks'/name/'work.json',console=False)
        validate_reference(d,r,.00001)
        result=dict(id=name,passed=True,objective=r['objective'],lower_bound=r['lower_bound'],bound_gap_pct=r['bound_gap_pct'],seconds=r['seconds'])
        if old is not None:result.update(original_reference=old,difference=r['objective']-old)
        print('Reference crosscheck',name,'passed',round(r['seconds'],3),'s',flush=True)
        return result
    with ThreadPoolExecutor(max_workers=2) as pool:report['crosschecks']=list(pool.map(check,cases))
report['original_journals_unchanged']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in before.items())
assert report['original_journals_unchanged']
report['backend']=backend_manifest()['version']
(OUT/'real_acceptance.json').write_text(json.dumps(report,indent=2),encoding='utf-8',newline='\n')
print(json.dumps(report,indent=2))
