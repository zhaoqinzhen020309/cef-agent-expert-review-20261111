"""Focused extraction of same-family TSPLIB result tables from local full text."""
import csv
import json
from pathlib import Path

VAULT = Path('E:/LLM4AD知识库')
OUT = Path(__file__).resolve().parent
IDS = ['2409.16867', '2410.16309', '2504.05108', '2508.13333',
       '2601.20539', '2601.21239', '2604.04940', '2605.07214',
       '2607.11358', '2609.00023', '2609.37172', '2610.31048']


def main():
    with (VAULT / '20_meta/corpus.csv').open(encoding='utf-8-sig') as f:
        metadata = {r['arxiv_id']: r['title'] for r in csv.DictReader(f)}
    records = []
    for aid in IDS:
        lines = (VAULT / '50_fulltext' / (aid+'.md')).read_text(encoding='utf-8').splitlines()
        tables = []
        for i, line in enumerate(lines):
            if not line.startswith('|') or 'eil51' not in line.lower():
                continue
            left = i
            while left and lines[left-1].startswith('|'):
                left -= 1
            right = i+1
            while right < len(lines) and lines[right].startswith('|'):
                right += 1
            table = dict(first_line=left+1, last_line=right,
                         before=lines[max(0,left-2):left], rows=lines[left:right],
                         after=lines[right:right+2])
            tables.append(table)
        records.append(dict(arxiv=aid, title=metadata[aid], tables=tables))
        print(aid, metadata[aid])
        for table in tables:
            print(' lines', table['first_line'], table['last_line'], 'rows', len(table['rows']))
            print('\n'.join(table['before'])[:500])
            print('\n'.join(table['rows'][:2])[:650])
            print('\n'.join(r for r in table['rows'] if any(w in r.lower() for w in ['average','avg','mean','overall']))[:1300])
            print('\n'.join(table['after'])[:450])
    with (OUT / 'tsplib_table_search.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
