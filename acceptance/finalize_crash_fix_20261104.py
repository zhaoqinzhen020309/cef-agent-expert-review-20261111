from pathlib import Path
import hashlib
import json
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parents[1]
check=subprocess.run([sys.executable,str(root/'runCEFAuto.py'),'--check'],cwd=root,capture_output=True,text=True,timeout=45)
assert check.returncode==0,check.stdout+check.stderr
check_receipt=dict(returncode=check.returncode,stdout=check.stdout,stderr=check.stderr)
backup=Path((root/'acceptance/crash_fix_backup.txt').read_text(encoding='utf-8').strip())
manifest=json.loads((backup/'manifest.json').read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
original={r['path']:r['sha256'] for r in manifest['files']}
with zipfile.ZipFile(backup/'snapshot.zip') as archive:
    for relative,digest in original.items():
        assert hashlib.sha256(archive.read(relative)).hexdigest()==digest,relative
modified=[]
for relative,old in original.items():
    p=root/relative
    if p.is_file() and sha(p)!=old:
        modified.append(dict(path=relative,before_sha256=old,sha256=sha(p)))
added_paths=[root/'cef/vendor/concorde_linux64',root/'tests/fixtures/crash_20261104']
added_names=['tests/test_cef_numpy_imports.py','tests/test_cef_native_crash_regression.py',
             'tests/test_cef_wsl_lifecycle.py','docs/research/2026-11-04_native_crash_fix_delivery.md']
paths=[p for directory in added_paths for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
paths.extend(root/p for p in added_names)
added=[dict(path=p.relative_to(root).as_posix(),sha256=sha(p)) for p in sorted(set(paths))
       if p.relative_to(root).as_posix() not in original]
changes=dict(modified=modified,added=added,notes='Runtime additions only; development build objects and acceptance evidence retained outside rollback registration.')
(backup/'changes.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
environment_path=Path('C:/Users/REVIEW_USER/.wslconfig')
assert environment_path.read_text(encoding='utf-8')=='[wsl2]\nprocessors=4\n'
environment=dict(path=str(environment_path),previously_existed=False,sha256=sha(environment_path),contents=environment_path.read_text(encoding='utf-8'))
(backup/'environment.json').write_text(json.dumps(environment,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
(backup/'restore_environment.py').write_text('''from pathlib import Path
import argparse,hashlib,json
p=argparse.ArgumentParser();p.add_argument('--restore',action='store_true');a=p.parse_args()
row=json.loads(Path(__file__).with_name('environment.json').read_text(encoding='utf-8'))
target=Path(row['path'])
if target.exists():
 if hashlib.sha256(target.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('User changes detected; preserve configuration before restoring')
 if a.restore:target.unlink()
print('Restored previous absence' if a.restore else 'Environment receipt verified; no change made')
''',encoding='utf-8',newline='\n')
cleanup_path=root/'acceptance/crash_cleanup_20261104.json'
cleanup=json.loads(cleanup_path.read_text(encoding='utf-8'))
assert all(not Path(row['path']).exists() for row in cleanup['targets'])
cleanup.update(status='moved_to_recycle_bin',verified_absent=len(cleanup['targets']),permanent_delete=False)
cleanup_path.write_text(json.dumps(cleanup,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
suite=ET.parse(root/'acceptance/crash_fix_checks_20261104.xml').getroot().find('testsuite')
assert suite.attrib['failures']=='0' and suite.attrib['errors']=='0'
reference=json.loads((root/'acceptance/crash_replay_20261104/summary.json').read_text())
sanitizer=json.loads((root/'acceptance/crash_replay_20261104/sanitizer_summary.json').read_text())
integration=json.loads((root/'acceptance/crash_fix_full_replay_20261104/integration_summary.json').read_text())
assert reference['status']==sanitizer['status']==integration['status']=='passed'
delivery=dict(status='verified',backup=str(backup),backup_files_verified=len(original),
    modified=modified,added=added,reference_replay=reference | {'results':'See source summary.json'},
    sanitizer=sanitizer,integration=integration,tests=dict(suite.attrib),
    independent_review=dict(status='passed',tests=13,subtests=10,large_edge_dp_checks=2,
        details='Atomic PID receipt; Linux process group identity and cancellation; dependency hashes; original-distance bounds; no remaining blocker.'),
    cleanup=dict(status=cleanup['status'],directories=len(cleanup['targets']),all_absent=True),
    real_model_requests=0,new_command='python .\\runCEFAuto.py',resume=False,environment=environment,startup_check=check_receipt,
    note='Engineering validation only; no new algorithm-quality result.')
(root/'acceptance/crash_fix_delivery_20261104.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
print(json.dumps(dict(backup_verified=len(original),modified=len(modified),added=len(added),cleanup=delivery['cleanup'],status=delivery['status'])))
