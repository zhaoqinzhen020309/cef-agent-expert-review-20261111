"""Measured research views. These do not rank or promote formal candidates."""
import statistics


def candidate_comparisons(records, source_hash, parent_hash, evaluation_hash, *, allow_common_start=False):
    """Summarize recorded complete-program comparisons for this candidate and evaluation."""
    candidate, parent = 'source:' + source_hash, 'source:' + parent_hash
    comparisons = []
    modes = ('complete run', 'same-path restart') if allow_common_start else ('complete run',)
    for record in records:
        left, right = record.get('reference_source'), record.get('candidate_source')
        conditions = record.get('conditions', {})
        if (candidate not in (left, right) or left == right or record.get('mode') not in modes
                or record.get('continued_from')
                or conditions.get('evaluation_hash') != evaluation_hash):
            continue
        cases = record['cases']
        orientation = 1 if right == candidate else -1
        deltas = [orientation * row['candidate_minus_reference_objective'] for row in cases if row['valid']]
        if not deltas:
            continue
        opponent = left if right == candidate else right
        wins = sum(delta < -1e-12 for delta in deltas)
        losses = sum(delta > 1e-12 for delta in deltas)
        comparisons.append(dict(evidence_id=record['artifact_id'], candidate_source=candidate,
            compared_with=opponent, compared_with_round_parent=opponent == parent,
            valid_pairs=len(deltas), requested_cases=conditions.get('requested_cases', len(cases)),
            case_ids=[row['id'] for row in cases],
            wins=wins, ties=len(deltas)-wins-losses, losses=losses, conditions=conditions,
            question=record.get('question')))
    return comparisons


def paired_view(reference, candidate):
    left={r['id']:r for r in reference['cases']}
    right={r['id']:r for r in candidate['cases']}
    rows=[]
    for key in sorted(left.keys() & right.keys()):
        a,b=left[key],right[key]
        valid=bool(a.get('valid') and b.get('valid'))
        row=dict(id=key,valid=valid,reference_objective=a.get('objective'),
            candidate_objective=b.get('objective'),
            candidate_minus_reference_objective=b['objective']-a['objective'] if valid else None,
            reference_gap_pct=a.get('reference_gap_pct'),candidate_gap_pct=b.get('reference_gap_pct'),
            reference_error=a.get('error'),candidate_error=b.get('error'))
        if 'training_score' in a or 'training_score' in b:
            row.update(reference_training_score=a.get('training_score'),candidate_training_score=b.get('training_score'))
        if 'progress' in a or 'progress' in b:
            row['progress']={'reference':a.get('progress'),'candidate':b.get('progress')}
            row['common_start']=bool(reference.get('conditions',{}).get('common_start') or
                                     candidate.get('conditions',{}).get('common_start'))
        rows.append(row)
    report=dict(cases=rows,paired_cases=len(rows),valid_pairs=sum(r['valid'] for r in rows),
        candidate_better=sum(r['valid'] and r['candidate_minus_reference_objective'] < -1e-12 for r in rows),
        candidate_worse=sum(r['valid'] and r['candidate_minus_reference_objective'] > 1e-12 for r in rows),
        unit='objective difference; gap fields are percentages',
        scope='Observed complete-program comparison on requested cases, not component attribution or formal ranking')
    if any('progress' in row for row in rows):
        report['progress_summary']=summarize_progress_pairs(rows)
    return report


def summarize_progress_pairs(rows):
    summary=dict(both_observed=0, truncated_pairs=0, unmatched_starts=0, candidate_deadlines_with_feasible=0,
                 reference_deadlines_with_feasible=0, deadline_examples=[], checkpoints=[])
    by_time={}
    for row in rows:
        progress=row.get('progress',{})
        reference, candidate=(progress.get(side) or {} for side in ('reference','candidate'))
        summary['truncated_pairs']+=bool(reference.get('truncated') or candidate.get('truncated'))
        if row.get('common_start') and not (reference.get('initial_solution_verified') and candidate.get('initial_solution_verified')):
            summary['unmatched_starts']+=1
            continue
        for side, data in (('reference',reference),('candidate',candidate)):
            if data.get('termination')=='deadline' and data.get('first_feasible') is not None:
                summary[side+'_deadlines_with_feasible']+=1
                if len(summary['deadline_examples'])<3:
                    open_phases=data.get('open_phases',[])
                    summary['deadline_examples'].append(dict(
                        id=row['id'],side=side,first_feasible_s=data['first_feasible']['elapsed_s'],
                        last_open_phase=open_phases[-1] if open_phases else None))
        if reference.get('first_feasible') is not None and candidate.get('first_feasible') is not None:
            summary['both_observed']+=1
        left={item['at_s']:item['objective'] for item in reference.get('checkpoints',[])}
        for point in candidate.get('checkpoints',[]):
            at, b=point['at_s'], point['objective']
            a=left.get(at)
            counts=by_time.setdefault(at,dict(at_s=at,pairs=0,candidate_better=0,candidate_worse=0,
                                              candidate_worse_but_final_win=0))
            if a is None or b is None:
                continue
            counts['pairs']+=1
            counts['candidate_better']+=b<a-1e-12
            counts['candidate_worse']+=b>a+1e-12
            delta=row.get('candidate_minus_reference_objective')
            counts['candidate_worse_but_final_win']+=b>a+1e-12 and delta is not None and delta < -1e-12
    summary['checkpoints']=[by_time[at] for at in sorted(by_time)]
    return summary


def progress_view(archive):
    groups={}
    for r in archive.of('experimental_execution'):
        key=(r['source_hash'],r['id'],r['seed'],str(sorted(r['conditions'].items())) + ('' if r['conditions'].get('evaluation_hash') else ':'+r['experiment_id']))
        groups.setdefault(key,[]).append(r)
    candidates={}
    for (source,case,seed,conditions),records in groups.items():
        item=candidates.setdefault(source,dict(source_id='source:'+source,cases=[],executions=0))
        values=[r['objective'] for r in records if r.get('valid')]
        item['executions']+=len(records)
        item['cases'].append(dict(id=case,solver_seed=seed,observations=len(records),valid=len(values),
            objective_min=min(values) if values else None,objective_max=max(values) if values else None,
            objective_mean=statistics.fmean(values) if values else None))
    report=dict(candidates=list(candidates.values()),
        questions=archive.of('research_update'),
        interpretation='Ranges describe observed repeats only, not confidence intervals. Conditions remain in raw evidence.')
    comparisons=[r for r in archive.of('research_comparison') if 'progress_summary' in r]
    if comparisons:
        report['solver_progress_comparisons']=[
            {key:r[key] for key in ('artifact_id','question','conditions','progress_summary','evidence_ids','reference_source','candidate_source')}
            for r in comparisons[-3:]]
    return report


def data_observations(cases,records):
    import numpy as np
    by_id={}
    for r in records:
        if r.get('valid'):by_id.setdefault(r['instance_id'],[]).append(r)
    result=[]
    for c in cases:
        if c.get('training_group')!='supplement':continue
        observations=by_id.get(c['id'],[])
        xy=c.get('coordinates')
        geometry=None
        if xy is not None:
            points=np.asarray(xy,dtype=float)
            d=np.linalg.norm(points[:,None]-points[None,:],axis=2)
            np.fill_diagonal(d,np.inf)
            nearest=d.min(axis=1)
            geometry=dict(span=np.ptp(points,axis=0).tolist(),nearest_distance_quartiles=np.quantile(nearest,[.25,.5,.75]).tolist())
        result.append(dict(instance_id=c['id'],coordinate_artifact='training_cases.json',coordinates_available=xy is not None,
            generator_seed=c.get('generator_seed'),solver_seed=c['seed'],geometry=geometry,
            measured_gap_pct=[r['fitness'] for r in observations],
            observation_ids=[r.get('observation_id',r['execution_id']) for r in observations]))
        if c.get('training_baseline'):
            result[-1]['measured_training_score_pct']=result[-1].pop('measured_gap_pct')
    return dict(cases=result,scope='Geometry describes instances; measured scores describe observed complete solver performance. Training-score fields use fixed feasible baseline lengths when bound; they are not optimality gaps.')
