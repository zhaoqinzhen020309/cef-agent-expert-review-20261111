from pathlib import Path
import json
import subprocess

root=Path(__file__).resolve().parents[1]
config=Path('C:/Users/REVIEW_USER/.wslconfig')
if config.exists():
    raise RuntimeError('Existing global WSL configuration must be preserved')
config.write_text('[wsl2]\nmemory=2GB\n',encoding='utf-8',newline='\n')
def decode(data):
    return data.decode('utf-16-le' if b'\0' in data else 'utf-8',errors='replace')
try:
    subprocess.run(['wsl.exe','--shutdown'],capture_output=True,timeout=30)
    p=subprocess.run(['wsl.exe','-d','Ubuntu-24.04','--exec','/bin/true'],capture_output=True,timeout=30)
    row=dict(returncode=p.returncode,stdout=decode(p.stdout),stderr=decode(p.stderr),
             config=str(config),previously_existed=False,contents=config.read_text())
    (root/'acceptance/wsl_start_probe_20261104.json').write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(row,ensure_ascii=True))
    if p.returncode:
        config.unlink()
        print('Diagnostic configuration removed; original absence restored.')
except BaseException:
    if config.exists():config.unlink()
    raise
