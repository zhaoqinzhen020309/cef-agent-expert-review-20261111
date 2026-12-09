import json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_010857_877677'
for p in sorted((RUN/'rounds/001/data/cases').glob('*'))[:3]:
    print('CASE',p.name, 'prepared', (p/'prepared.json').exists())
    for j in p.glob('*.attempts.jsonl'):print('attempts',j.read_text(encoding='utf-8')[-1800:])
    checkpoint=p/'reference_work.json'
    jobid=hashlib.sha256(str(checkpoint.resolve()).encode()).hexdigest()[:24]
    native=ROOT/'experiments/reference_work_native'/jobid
    for f in native.glob('*/*'):
        if f.name.startswith(('stdout','stderr')):
            raw=f.read_bytes();enc='utf-16-le' if b'\x00' in raw else 'utf-8'
            print(f.name,repr(raw.decode(enc,errors='replace')[-1600:]))
for line in (RUN/'search/facts.jsonl').open(encoding='utf-8'):
    if '"kind": "termination"' in line:print('termination',json.loads(line)['data'].get('reason'))
