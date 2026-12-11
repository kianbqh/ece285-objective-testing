"""After a locked diagnosis, verify the two historical source snapshots and rebuild the blind interface.

Place this file beside case_api.py, the disclosed key.json and commitment.json.
Use --repo to reconstruct from an existing git mirror, or fetch the pinned public raw source.
"""
import argparse
import ast
import copy
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def expect(actual, wanted, label):
    if actual != wanted:
        raise ValueError(f"SHA256 mismatch for {label}: {actual}, required {wanted}")

def rebuild_payload(raw):
    text = raw.decode('utf8')
    lines = text.splitlines()
    start = next(i for i,l in enumerate(lines) if l.startswith('class DiffusionModel:'))
    end = next(i for i in range(start+1,len(lines)) if lines[i].startswith('def '))
    losses = [l.strip() for l in lines if l.lstrip().startswith('loss = nn.MSELoss')]
    assert len(losses)==1
    tree = ast.parse('\n'.join(lines[start:end] + losses))
    klass = tree.body[0]
    sample = next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='sample')
    loops = [n for n in ast.walk(sample) if isinstance(n,ast.For)]
    assert len(loops)==1
    step = ast.parse('def instrument_step(self, model, x, i, labels, device):\n n_samples = x.shape[0]\n return x').body[0]
    step.body[1:1] = copy.deepcopy(loops[0].body)
    loss = ast.parse('def instrument_loss(predicted_noise, target_noise):\n return None').body[0]
    loss.body[0].value = copy.deepcopy(tree.body[1].value)
    for n in ast.walk(klass):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='cuda' and not n.args:
            n.func.attr='to'
            n.args=[ast.Name(id='DEVICE',ctx=ast.Load())]
    for fn in [klass,*[n for n in ast.walk(klass) if isinstance(n,ast.FunctionDef)]]:
        if isinstance(fn.body[0],ast.Expr) and isinstance(fn.body[0].value,ast.Constant) and isinstance(fn.body[0].value.value,str):
            fn.body.pop(0)
    module=ast.fix_missing_locations(ast.Module(body=[klass,step,loss],type_ignores=[]))
    return (ast.unparse(module)+'\n').encode('utf8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, help='Optional local Git clone of the public repository')
    parser.add_argument('--write-missing',action='store_true',help='Install absent verified A.py/B.py in the case adapter data directory')
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    key_bytes=(here/'key.json').read_bytes()
    expect(sha(key_bytes),json.loads((here/'commitment.json').read_bytes())['commitment_sha256'],'sealed key')
    key=json.loads(key_bytes)
    out=here.parents[2]/'.local/silent-ddpm-20261211/backup-sealed'
    for label, details in key['by_label'].items():
        if args.repo:
            raw=subprocess.check_output(['git','-C',str(args.repo),'show',details['revision']+':'+key['source_path']])
        else:
            slug=key['repository'].split('github.com/')[1]
            url=f"https://raw.githubusercontent.com/{slug}/{details['revision']}/{key['source_path']}"
            with urllib.request.urlopen(url,timeout=60) as response:
                raw=response.read()
        expect(sha(raw),details['full_source_sha256'],label+' Git source')
        payload=rebuild_payload(raw)
        expect(sha(payload),details['adapter_payload_sha256'],label+' compiled source')
        path=out/(label+'.py')
        if path.exists():
            expect(sha(path.read_bytes()),sha(payload),str(path))
        elif args.write_missing:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:
                f.write(payload)
        print(f"{label}: {details['role']}, {details['revision']}, source and extracted operations verified")

if __name__=='__main__':
    main()
