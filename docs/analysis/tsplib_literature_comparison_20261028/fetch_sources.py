"""Archive a few public primary-source files; urllib only."""
import hashlib
import json
from pathlib import Path
import re
import urllib.request

OUT = Path(__file__).resolve().parent
sources = OUT / 'public_sources'
sources.mkdir(exist_ok=True)
urls = {
    'eoh_v0_1_readTSPLib.py': 'https://raw.githubusercontent.com/FeiLiu36/EoH/v0.1/examples/user_tsp_gls/utils/readTSPLib.py',
    'eoh_v0_1_prob.py': 'https://raw.githubusercontent.com/FeiLiu36/EoH/v0.1/examples/user_tsp_gls/prob.py',
    'eoh_v0_1_tsp_folder.html': 'https://github.com/FeiLiu36/EoH/tree/v0.1/examples/user_tsp_gls',
}
records = []
for name, url in urls.items():
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'Research-Audit'}), timeout=25) as response:
            data = response.read()
        target = sources / name
        with target.open('xb') as f:
            f.write(data)
        records.append(dict(url=url, path=name, sha256=hashlib.sha256(data).hexdigest(), size=len(data)))
        print(name, len(data))
        if name.endswith('.html'):
            paths = sorted(set(re.findall(r'"path":"([^"]+)"', data.decode('utf-8'))))
            print('\n'.join(paths))
    except Exception as error:
        records.append(dict(url=url, error=type(error).__name__+': '+str(error)))
        print(name, type(error).__name__, str(error))
with (sources / 'fetch_manifest.json').open('x', encoding='utf-8', newline='\n') as f:
    json.dump(records, f, ensure_ascii=False, indent=2)
