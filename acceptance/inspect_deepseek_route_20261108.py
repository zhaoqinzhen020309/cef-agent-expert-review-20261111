"""Read-only proxy routing evidence; never expose proxy or API credentials."""
import json,re,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parents[1]
text=Path('C:/Users/REVIEW_USER/AppData/Roaming/com.follow/clash/config.yaml').read_text(encoding='utf-8')
match=re.search(r'^secret: *(.*)$',text,re.M)
secret=match.group(1).strip().strip('"').strip("'") if match else ''
request=urllib.request.Request('http://127.0.0.1:9090/connections',headers={'Authorization':'Bearer '+secret})
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
value=json.load(opener.open(request,timeout=5))
rows=[dict(host=x['metadata'].get('host'),chains=x.get('chains'),rule=x.get('rule'),
           start=x.get('start'),download=x.get('download'),upload=x.get('upload'))
      for x in value.get('connections',[]) if 'deepseek' in x.get('metadata',{}).get('host','')]
out=root/'experiments/connectivity_checks/disconnect_20261108_222708/route.json'
out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print(json.dumps(rows,ensure_ascii=True))
