"""Run, verify and archive a fresh QST study. Never place a launcher in this file.

Default: full study plus negative tests. CPU only. The final result is recorded
in LAST_RUN.json; notebook cells must use that path, never guess by folder name.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback
from importlib.metadata import version, PackageNotFoundError

FILES=('qsvt_study.py','verify_release.py','strict_checks.py','negative_tests.py',
       'run_release.py','README.md','requirements.txt')
PACKAGES=('numpy','scipy','pandas','matplotlib','numba')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def packages():
    out={}
    for name in PACKAGES:
        try:out[name]=version(name)
        except PackageNotFoundError:out[name]=None
    return out

def run_logged(command, logfile, env):
    with logfile.open('a',encoding='utf-8') as log:
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors='replace',env=env) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            rc=proc.wait()
            if rc:raise RuntimeError(f'Subprocess failed with exit {rc}: {command[1]}')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['quick','full'],default='full')
    parser.add_argument('--phase-cap',type=int,default=20001)
    parser.add_argument('--engine',choices=['auto','numpy','numba'],default='auto')
    parser.add_argument('--numba-threads',type=int,default=2)
    parser.add_argument('--reuse',type=Path)
    parser.add_argument('--self-test',action=argparse.BooleanOptionalAction,default=True)
    args=parser.parse_args()
    if args.phase_cap<5 or args.phase_cap%2==0:parser.error('phase-cap must be odd and at least 5')
    if args.numba_threads<1:parser.error('numba-threads must be positive')
    source=Path(__file__).resolve().parent
    for name in FILES:
        if not (source/name).is_file():raise FileNotFoundError(f'Missing source file: {source/name}')
    provenance={name:sha(source/name) for name in FILES}
    env=os.environ.copy()
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):env[name]='1'
    env['NUMBA_NUM_THREADS']=str(args.numba_threads);env['MPLBACKEND']='Agg'
    config=dict(mode=args.mode,phase_cap=args.phase_cap,engine=args.engine,numba_threads=args.numba_threads)
    resolved=packages()
    if args.reuse:
        out=args.reuse.resolve()
        prior=json.loads((out/'release_provenance.json').read_text())
        if prior['files']!=provenance or prior['runner_config']!=config:
            raise ValueError('Reuse refused: source/verifier/configuration differs. Run fresh.')
        if prior['packages']!=resolved or prior['python']!=platform.python_version():
            raise ValueError('Reuse refused: environment versions differ. Run fresh.')
        for name,digest in provenance.items():
            if sha(out/name)!=digest:raise ValueError('Archived source changed: '+name)
    else:
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        out=Path.cwd()/f'QST_{args.mode}_{stamp}';out.mkdir(exist_ok=False)
        for name in FILES:shutil.copy2(source/name,out/name)
        (out/'release_provenance.json').write_text(json.dumps(dict(
            files=provenance,runner_config=config,packages=resolved,python=platform.python_version()),indent=2))
        (out/'environment.json').write_text(json.dumps(dict(
            python=sys.version,platform=platform.platform(),packages=resolved,
            threads={k:env[k] for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS')}
        ),indent=2))
        (out/'requirements-lock.txt').write_text('\n'.join(f'{k}=={v}' for k,v in resolved.items() if v)+'\n')
    result=dict(directory=str(out),mode=args.mode,status='RUNNING',archive=None)
    pointer=Path.cwd()/'LAST_RUN.json';pointer.write_text(json.dumps(result,indent=2))
    try:
        if not args.reuse:
            run_logged([sys.executable,'-u',str(out/'qsvt_study.py'),'--mode',args.mode,
                        '--phase-cap',str(args.phase_cap),'--engine',args.engine,'--out',str(out)],out/'run.log',env)
        run_logged([sys.executable,'-u',str(out/'verify_release.py'),str(out)],out/'verification.log',env)
        if args.self_test:
            run_logged([sys.executable,'-u',str(out/'negative_tests.py'),str(out)],out/'negative_tests.log',env)
        artifact_hashes={f.name:sha(f) for f in out.iterdir() if f.is_file() and f.name!='artifact_hashes.json'}
        (out/'artifact_hashes.json').write_text(json.dumps(artifact_hashes,indent=2))
        archive=shutil.make_archive(str(out)+'_release','zip',str(out))
        result.update(status='VERIFIED_NUMERICAL_RUN',archive=archive,negative_tests_run=args.self_test)
        pointer.write_text(json.dumps(result,indent=2));print('\nDOWNLOAD:',archive,flush=True)
        return result
    except BaseException as ex:
        result.update(status='FAILED',error=f'{type(ex).__name__}: {ex}')
        pointer.write_text(json.dumps(result,indent=2))
        (out/'runner_failure.json').write_text(json.dumps(result,indent=2))
        raise

if __name__=='__main__':
    main()
