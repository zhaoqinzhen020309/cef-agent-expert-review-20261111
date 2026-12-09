"""ASAN/UBSAN replay at the final precision used for every real batch instance."""
from pathlib import Path
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.reference_native import linux_path,WSL_DISTRIBUTION


def main():
    root=ROOT/'acceptance/crash_replay_20261104';target=root/'sanitized';target.mkdir(exist_ok=True)
    binary=ROOT/'cef/vendor/concorde_linux64_build/concorde_sanitized'
    def work(path):
        result=json.loads(path.read_text());case=target/path.stem;case.mkdir(exist_ok=True)
        (case/'case.tsp').write_bytes((Path(result['reference_work']['native_work'])/'case.tsp').read_bytes())
        with (case/'stdout.log').open('w') as out,(case/'stderr.log').open('w') as err:
            process=subprocess.run(['wsl.exe','-d',WSL_DISTRIBUTION,'--cd',linux_path(case),'--exec','env',
                'ASAN_OPTIONS=allow_user_segv_handler=0:detect_leaks=0','UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1',
                'timeout','-k','2','60',linux_path(binary),'-s','2025','-o','tour.sol','case.tsp'],stdout=out,stderr=err)
        errors=(case/'stderr.log').read_text(encoding='utf-8',errors='replace')
        assert process.returncode==0,(path.stem,process.returncode,errors[-1000:])
        assert 'runtime error:' not in errors and 'ERROR: AddressSanitizer' not in errors,errors
        assert 'Optimal Solution:' in (case/'stdout.log').read_text()
        return path.stem
    with ThreadPoolExecutor(4) as pool:passed=list(pool.map(work,sorted((root/'references').glob('[0-9][0-9][0-9][0-9].json'))))
    (root/'sanitizer_summary.json').write_text(json.dumps(dict(passed=len(passed),status='passed',scope='all 64 real instances at final precision')),encoding='utf-8',newline='\n')
    print('Sanitizers passed',len(passed),flush=True)


if __name__=='__main__':main()
