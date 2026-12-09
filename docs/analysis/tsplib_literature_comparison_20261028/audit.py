"""Read-only numerical audit of recorded tours and primary-paper tables."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
VAULT = Path('E:/LLM4AD知识库')
RESULTS = ROOT / 'diagnostics/pab_tsplib29_time_comparison_20261028'


def save(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def paper_rows(path, first, last):
    lines = path.read_text(encoding='utf-8').splitlines()
    begin = next(i for i, line in enumerate(lines) if line.startswith(first))
    end = next(i for i in range(begin, len(lines)) if lines[i].startswith(last))
    return [[c.strip() for c in line.strip('|').split('|')] for line in lines[begin:end+1] if line.startswith('|')]


def main():
    manifest = json.loads((RESULTS / 'manifest.json').read_text(encoding='utf-8'))
    instances = {r['id']: r for r in manifest['cases']}
    paper = paper_rows(VAULT / '50_fulltext/2401.02051.md', '| eil51 |', '| Average |')
    eoh = {r[0]: float(r[-1]) for r in paper if r[0] != 'Average'}
    hcjg = paper_rows(VAULT / '50_fulltext/2609.02353.md', '| eil51 |', '| Average |')
    hcjg = {r[0]: dict(hcjg=float(r[-1]), reevo=float(r[-2])) for r in hcjg if r[0] != 'Average'}
    output = []
    for kind in ['before', 'after']:
        records = [json.loads(s) for s in (RESULTS / f'{kind}_results.jsonl').read_text(encoding='utf-8').splitlines()]
        for r in records:
            path = ROOT / 'data/raw/tsplib' / (r['instance_id'] + '.tsp')
            text = path.read_text(encoding='utf-8')
            assert 'EUC_2D' in text
            coordinates = {}
            for line in text.split('NODE_COORD_SECTION', 1)[1].splitlines():
                tokens = line.split()
                if not tokens or tokens[0] == 'EOF':
                    continue
                coordinates[int(tokens[0])-1] = tuple(map(float, tokens[1:3]))
            tour = r['solution']
            assert len(tour) == len(coordinates) and sorted(tour) == list(range(len(tour)))
            edges = [math.dist(coordinates[a], coordinates[b]) for a, b in zip(tour, tour[1:] + tour[:1])]
            integer = sum(math.floor(d + .5) for d in edges)
            continuous = sum(edges)
            ref = instances[r['instance_id']]['reference']
            assert integer == r['objective']
            output.append(dict(version=kind, instance_id=r['instance_id'], reference_integer=ref,
                               integer_length=integer, canonical_gap_pct=(integer/ref-1)*100,
                               continuous_length=continuous,
                               continuous_over_integer_reference_pct=(continuous/ref-1)*100,
                               eoh_paper_gap_pct=eoh[r['instance_id']],
                               hcjg_paper_gap_pct=hcjg[r['instance_id']]['hcjg'],
                               reevo_in_hcjg_paper_gap_pct=hcjg[r['instance_id']]['reevo']))
    summary = {}
    for kind in ['before', 'after']:
        rows = [r for r in output if r['version'] == kind]
        summary[kind] = dict(canonical_mean_gap_pct=statistics.fmean(r['canonical_gap_pct'] for r in rows),
                             continuous_over_integer_mean_pct=statistics.fmean(r['continuous_over_integer_reference_pct'] for r in rows))
    summary['scope'] = 'Same saved tours, rescored only. Continuous/integer mixed-reference numbers are not canonical optimality gaps and not an EoH reproduction.'
    save(OUT / 'metric_audit.json', dict(summary=summary, instances=output))
    with (OUT / 'metric_audit.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps([r for r in output if r['version']=='after' and r['instance_id'] in ['eil51','eil76','rat99','eil101','rat195','d198']], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
