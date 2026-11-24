"""Prepare the E2 targets: pinned copies of Pythae and lucidrains, clean and with each catalog error injected.

    python phase2/e2/prepare_targets.py --dest phase2/e2/targets

For each target this clones the repository at the pinned commit once (`<dest>/<target>/_pristine`) and then
makes one copy per version: `clean` and the four catalog errors of its family. Each error is a single textual
change to the library's real loss path, defined below and frozen before any adapter is written. Every change
must match exactly one place in the pinned source, or the script stops. The diff of every copy is saved next
to it as `injection.diff`, and `targets.json` records commits and hashes.

The copies are git-ignored. Re-running reuses existing copies unless --force is given.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import pathlib
import shutil
import subprocess

TARGETS = {
    "pythae": {
        "url": "https://github.com/clementchadebec/benchmark_VAE.git",
        "commit": "6419e21",  # 2024-07-17, main at the time of freezing (unchanged since)
        "family": "vae",
        "file": "src/pythae/models/beta_vae/beta_vae_model.py",
        "anchor": "            (recon_loss + self.beta * KLD).mean(dim=0),",
        "errors": {
            "beta_all": "            (self.beta * (recon_loss + KLD)).mean(dim=0),",
            "kl_omitted": "            (recon_loss).mean(dim=0),",
            "kl_sign": "            (recon_loss - self.beta * KLD).mean(dim=0),",
            "detach_recon": "            (recon_loss.detach() + self.beta * KLD).mean(dim=0),",
        },
    },
    "lucidrains": {
        "url": "https://github.com/lucidrains/denoising-diffusion-pytorch.git",
        "commit": "c8155b1",  # 2026-09-29, version 2.3.4
        "family": "ddpm",
        "file": "denoising_diffusion_pytorch/denoising_diffusion_pytorch.py",
        # Each error replaces one line of GaussianDiffusion.p_losses (pred_noise objective).
        "errors": {
            "target_x0": ("        if self.objective == 'pred_noise':\n            target = noise\n",
                          "        if self.objective == 'pred_noise':\n            target = x_start\n"),
            "reduction_sum": ("        loss = reduce(loss, 'b ... -> b', 'mean')\n\n        loss = loss * extract(",
                              "        loss = reduce(loss, 'b ... -> b', 'sum')\n\n        loss = loss * extract("),
            "target_bias": ("        if self.objective == 'pred_noise':\n            target = noise\n",
                            "        if self.objective == 'pred_noise':\n            target = noise + 0.1\n"),
            "detach_pred": ("        model_out = self.model(x, t, x_self_cond)\n\n        if self.objective == 'pred_noise':",
                            "        model_out = self.model(x, t, x_self_cond).detach()\n\n        if self.objective == 'pred_noise':"),
        },
    },
}


def run(*cmd, cwd=None) -> str:
    return subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.STDOUT)


def replacements(spec: dict) -> dict[str, tuple[str, str]]:
    if "anchor" in spec:
        return {name: (spec["anchor"], new) for name, new in spec["errors"].items()}
    return dict(spec["errors"])


def prepare(dest: pathlib.Path, name: str, force: bool) -> dict:
    spec = TARGETS[name]
    root = dest / name
    pristine = root / "_pristine"
    if force and root.exists():
        shutil.rmtree(root)
    if not pristine.exists():
        root.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "-q", spec["url"], str(pristine))
        run("git", "checkout", "-q", spec["commit"], cwd=pristine)
    head = run("git", "rev-parse", "HEAD", cwd=pristine).strip()
    if not head.startswith(spec["commit"]):
        raise SystemExit(f"{name}: pristine copy is at {head}, expected {spec['commit']}")
    source = (pristine / spec["file"]).read_text(encoding="utf-8")
    record = {"url": spec["url"], "commit": head, "family": spec["family"], "file": spec["file"],
              "source_sha256": hashlib.sha256(source.encode()).hexdigest(), "versions": {}}
    for version, change in [("clean", None)] + list(replacements(spec).items()):
        copy = root / version
        if not copy.exists():
            shutil.copytree(pristine, copy, ignore=shutil.ignore_patterns(".git"))
        text = source
        if change is not None:
            old, new = change
            if source.count(old) != 1:
                raise SystemExit(f"{name}/{version}: the change matches {source.count(old)} places, expected 1")
            text = source.replace(old, new)
        (copy / spec["file"]).write_text(text, encoding="utf-8", newline="\n")
        diff = "".join(difflib.unified_diff(source.splitlines(True), text.splitlines(True),
                                            fromfile="clean/" + spec["file"],
                                            tofile=version + "/" + spec["file"]))
        (copy / "injection.diff").write_text(diff, encoding="utf-8", newline="\n")
        record["versions"][version] = {"path": str(copy), "changed_lines": sum(
            1 for l in diff.splitlines() if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))),
            "file_sha256": hashlib.sha256(text.encode()).hexdigest()}
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent / "targets")
    ap.add_argument("--targets", nargs="+", choices=list(TARGETS), default=list(TARGETS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    records = {name: prepare(args.dest, name, args.force) for name in args.targets}
    (args.dest / "targets.json").write_text(json.dumps(records, indent=2))
    for name, rec in records.items():
        print(f"{name} @ {rec['commit'][:7]}: " + ", ".join(f"{v} ({r['changed_lines']} lines changed)"
                                                         for v, r in rec["versions"].items()))


if __name__ == "__main__":
    main()
