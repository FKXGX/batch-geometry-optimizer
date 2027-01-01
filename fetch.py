"""Verify original data, downloading missing inputs as needed."""
from pathlib import Path
from urllib.request import urlopen
import hashlib,json,sys
def fetch(verify=False):
    for name,r in json.load(open('datasets.json')).items():
        file=Path('data')/name
        file.parent.mkdir(exist_ok=True)
        if not file.exists():
            if verify:raise FileNotFoundError(file)
            print('Downloading',name,flush=True)
            data=urlopen(r['url'],timeout=120).read()
            if hashlib.sha256(data).hexdigest()!=r['sha256']:raise ValueError('digest mismatch '+name)
            file.write_bytes(data)
        assert hashlib.sha256(file.read_bytes()).hexdigest()==r['sha256'],name
        print('Verified',name)
if __name__=='__main__':fetch('--verify' in sys.argv)
