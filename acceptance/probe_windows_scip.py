"""Isolated feasibility probe of the official SCIP TSP constraint-handler pattern."""
import itertools,json,sys,time
from pathlib import Path
import numpy as np
from pyscipopt import Model,Conshdlr,quicksum,SCIP_RESULT

class SEC(Conshdlr):
    def __init__(self,x,n):self.x=x;self.n=n;self.cuts=0
    def components(self,sol=None):
        adjacency=[[] for _ in range(self.n)]
        for (i,j),v in self.x.items():
            if self.model.getSolVal(sol,v)>1e-8:adjacency[i].append(j);adjacency[j].append(i)
        remaining=set(range(self.n));groups=[]
        while remaining:
            stack=[remaining.pop()];group=set(stack)
            while stack:
                for v in adjacency[stack.pop()]:
                    if v in remaining:remaining.remove(v);group.add(v);stack.append(v)
            groups.append(group)
        return groups if len(groups)>1 else []
    def conscheck(self,constraints,solution,check_integrality,check_lp_rows,print_reason,completely,**kwargs):
        return {'result':SCIP_RESULT.INFEASIBLE if self.components(solution) else SCIP_RESULT.FEASIBLE}
    def consenfolp(self,constraints,n_useful_conss,sol_infeasible):
        groups=self.components()
        for s in groups:
            self.model.addCons(quicksum(self.x[min(i,j),max(i,j)] for i,j in itertools.combinations(s,2))<=len(s)-1)
            self.cuts+=1
        return {'result':SCIP_RESULT.CONSADDED if groups else SCIP_RESULT.FEASIBLE}
    def conslock(self,*args):pass

def solve(matrix):
    start=time.monotonic();n=len(matrix);m=Model('TSP');m.hideOutput()
    m.setRealParam('limits/time',30);m.setRealParam('limits/gap',1e-8)
    m.setBoolParam('misc/allowstrongdualreds',False)
    x={(i,j):m.addVar(vtype='B',obj=float(matrix[i,j])) for i,j in itertools.combinations(range(n),2)}
    for i in range(n):m.addCons(quicksum(x[min(i,j),max(i,j)] for j in range(n) if j!=i)==2)
    h=SEC(x,n);m.includeConshdlr(h,'TSP','subtour elimination',chckpriority=-10,enfopriority=-10,needscons=False)
    m.optimize()
    return dict(status=str(m.getStatus()),objective=m.getObjVal(),lower=m.getDualbound(),seconds=time.monotonic()-start,cuts=h.cuts)

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    out=[]
    p=root/'experiments/cef_runtime_v2/tsp_s2025_20261108_010857_877677/rounds/001/data/generated'
    points=json.loads(next(p.glob('*.json')).read_text())['coordinates']
    for name,xy in [('actual',np.asarray(points)),('uniform',np.random.default_rng(2025).random((100,2))),('cluster',np.vstack([np.random.default_rng(i).normal((i%2,i//2),.025,(25,2)) for i in range(4)]))]:
        d=np.linalg.norm(xy[:,None]-xy[None,:],axis=2)
        r=solve(d);r['name']=name;out.append(r);print(json.dumps(r),flush=True)
    (root/'acceptance/windows_scip_probe.json').write_text(json.dumps(out,indent=2),encoding='utf-8',newline='\n')
