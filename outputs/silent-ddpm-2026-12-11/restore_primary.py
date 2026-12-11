"""Reconstruct the disclosed A/B inputs from upstream Git and the committed manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import stat
import subprocess

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-repo",type=Path,help="Existing clone, or fetch the pinned Git commits automatically.")
    p.add_argument("--output-root",type=Path,help="Defaults to the original project-local specimen directory.")
    args=p.parse_args()
    here=Path(__file__).resolve().parent
    study=here.parents[1]/".local/silent-ddpm-20261211"
    root=(args.output_root or study/"opaque").resolve()
    c=json.loads((here/"target-commitment.json").read_bytes())
    raw=(here/"target-reveal.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==c["answer_sha256"]
    key=json.loads(raw)
    if args.source_repo:
        repo=args.source_repo.resolve()
    else:
        repo=study/"reproduction-clone"
        if not (repo/".git").exists():
            repo.mkdir(parents=True,exist_ok=True)
            subprocess.run(["git","init","--quiet",str(repo)],check=True)
        has_parent=subprocess.run(["git","-C",str(repo),"cat-file","-e",key["parent"]+"^{commit}"],capture_output=True)
        if has_parent.returncode:
            subprocess.run(["git","-C",str(repo),"fetch","--quiet","--depth","2",key["repository"],key["fixed"]],check=True)
    def git(*args):
        return subprocess.check_output(["git","-C",str(repo),*args])
    assert git("rev-parse",key["fixed"]+"^").decode().strip()==key["parent"]
    for label,rev in key["labels"].items():
        raw=(here/f"target-tree-{label}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==c["tree_manifests_sha256"][label]
        manifest=json.loads(raw)
        tracked=set(s.decode() for s in git("ls-tree","-rz","--name-only",rev).split(b"\0") if s)
        assert tracked==set(manifest)
        for name,entries in manifest.items():
            target=(root/label/name).resolve()
            assert target.is_relative_to(root/label)
            target.parent.mkdir(parents=True,exist_ok=True)
            oid=git("rev-parse",f"{rev}:{name}").decode().strip()
            assert oid==entries["oid"]
            if not target.exists():
                target.write_bytes(git("cat-file","blob",oid))
            # Refuse to overwrite unexpected pre-existing content.
            assert hashlib.sha256(target.read_bytes()).hexdigest()==entries["sha256"],name
            target.chmod(stat.S_IREAD)
        print(f"{label}: verified {len(manifest)} files")

if __name__=="__main__":
    main()
