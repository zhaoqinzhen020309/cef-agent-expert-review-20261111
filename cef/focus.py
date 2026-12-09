"""Bind a focused research question to observations for the exact submitted source."""
from .patch import digest
from .store import canonical

FIRST_DESCENT = 'tsp_first_descent'


def nearest_route(distance):
    """Deterministic feasible start in the original distance matrix."""
    tour=[0]
    remaining=set(range(1,len(distance)))
    while remaining:
        row=distance[tour[-1]]
        city=min(remaining,key=lambda node:(row[node],node))
        remaining.remove(city)
        tour.append(city)
    return tour


def first_descent_receipt(record):
    progress=record.get('progress') or {}
    if not progress.get('initial_solution_verified'):
        return None
    stage=next((p for p in progress.get('phases',[]) if p.get('stage')==FIRST_DESCENT
                and p.get('event')=='phase_end' and p.get('objective') is not None),None)
    if stage is None:
        return None
    return dict(opening_objective=stage['objective'],opening_elapsed_s=stage['elapsed_s'],
                final_objective=record['objective'] if record.get('valid') else None)


def summarize_focus(reference,candidate,starts):
    left={row['id']:row for row in reference['cases']}
    right={row['id']:row for row in candidate['cases']}
    rows=[]
    for case,route in starts.items():
        a,b=first_descent_receipt(left.get(case,{})),first_descent_receipt(right.get(case,{}))
        row=dict(id=case,start_hash=digest(canonical(route)),reference=a,candidate=b)
        if a is not None and b is not None:
            row['opening_delta']=b['opening_objective']-a['opening_objective']
            if a['final_objective'] is not None and b['final_objective'] is not None:
                row['final_delta']=b['final_objective']-a['final_objective']
        rows.append(row)
    return dict(stage=FIRST_DESCENT,requested=len(rows),measured=sum('opening_delta' in r for r in rows),
                completed=sum('final_delta' in r for r in rows),
                improved=sum(r.get('opening_delta',0)<-1e-12 for r in rows),
                tied=sum('opening_delta' in r and abs(r['opening_delta'])<=1e-12 for r in rows),
                worsened=sum(r.get('opening_delta',0)>1e-12 for r in rows),cases=rows,
                units='route length; candidate minus parent; lower is better')


def focus_delivery(engine):
    focus=engine.config.get('algorithm_focus',{})
    if focus.get('host_measurement')!=FIRST_DESCENT:
        return None
    epoch=next(row for row in engine.archive.of('training_epoch') if row['round']==engine.training_epoch)
    candidates=engine.candidates()
    parent=candidates[epoch['incumbent_id']]['source_hash']
    comparisons=[r for r in engine.archive.of('research_comparison')
                 if r.get('reference_source')=='source:'+parent
                 and r.get('conditions',{}).get('evaluation_hash')==engine.eval_hash
                 and r['conditions'].get('common_start') is True
                 and r['conditions'].get('solver_time_limit_s')==r['conditions'].get('formal_solver_time_limit_s')
                 and r.get('focus_summary',{}).get('stage')==FIRST_DESCENT]
    pivots={r['source_hash']:r for r in engine.archive.of('research_update')
            if r.get('next_action')=='change_direction'}
    items=[]
    for cid, row in candidates.items():
        if cid==epoch['incumbent_id'] or row.get('evaluation_config_hash')!=engine.eval_hash:
            continue
        matches=[r for r in comparisons if r.get('candidate_source')=='source:'+row['source_hash']]
        result=max(matches,key=lambda r:(r['focus_summary']['completed'],r['focus_summary']['measured']),default=None)
        status='not_measured'
        if result:
            counts=result['focus_summary']
            if counts['measured']:
                status='measured' if counts['completed']==counts['requested'] else 'partial'
        item=dict(candidate_id=cid,source_hash=row['source_hash'],status=status,
                  evidence_id=result['artifact_id'] if result else None,
                  summary=result['focus_summary'] if result else None)
        if row['source_hash'] in pivots:
            pivot=pivots[row['source_hash']]
            item['direction_change']={key:pivot[key] for key in
                                      ('question','findings','open_questions','evidence_ids')}
        items.append(item)
    return dict(question=focus['question'],parent_source_hash=parent,candidates=items,
                interpretation='Research measurement status only; complete-program selection is separate.')
