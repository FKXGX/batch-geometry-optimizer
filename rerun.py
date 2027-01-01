"""Re-run in a new directory. No raw records carried forward."""
import sys,shutil,subprocess
from pathlib import Path
if __name__=='__main__':
    target=Path('new_run')
    if not Path('data/isolet.zip').is_file():raise RuntimeError('Run fetch.py first')
    target.mkdir(exist_ok=False)
    shutil.copytree('data',target/'data')
    scripts=['lab.py','develop.py','stage3.py','transfer.py','isolet_run.py','timed.py','retime.py','longer.py','analyze.py']
    for f in scripts:shutil.copy(f,target/f)
    for f in scripts:
        args=['tune','test'] if f=='transfer.py' else []
        subprocess.run([sys.executable,'-u',f,*args],cwd=target,check=True)
