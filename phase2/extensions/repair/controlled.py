"""Register six synthetic starting programs for the separately reported feedback-eligible cohort."""
import hashlib
import json

from design import OUT, TASKS
from public_check import grade

SEED = 2701
KL = "    k = (c.square() + d.exp() - 1 - d).sum(1) / 2\n"
BCE = '    recon = F.binary_cross_entropy_with_logits(a, b, reduction="none").flatten(1)\n'
SOURCES = {
    "V1": BCE + "    return recon.sum(1).mean()",
    "V2": KL + "    r = (a-b).square().flatten(1).mean(1)\n    return (w * (r + 0.7*k)).sum() / w.sum()",
    "V3": KL + BCE + "    return (recon.mean(1) + w.mean()*k).mean()",
    "D1": "    e = (a-b).square().flatten(1).mean(1)\n    return (w*e).sum() / w.sum()",
    "D2": "    e = (a-b).square().flatten(1).mean(1)\n    return (w*e).sum() / w.sum()",
    "D3": ("    v = d.sqrt()[:, None, None, None]*b + (1-d).sqrt()[:, None, None, None]*c\n"
           "    e = (a-v).square().flatten(1).mean(1)\n    return (w*e).mean()"),
}


def prepare(out):
    feedback = {}
    for task in TASKS:
        uid = f"{task}-{SEED}"
        source = "```python\nimport torch\nimport torch.nn.functional as F\n\ndef objective(a, b, c, d, w):\n" + SOURCES[task] + "\n```"
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        base = dict(program_id=uid, task=task, arm="initial", origin="controlled_fixture",
                    response=source, response_sha256=digest)
        path = out / "calls" / f"{uid}-initial.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != base:
            raise ValueError(f"Existing controlled base changed: {uid}")
        path.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
        result = grade(task, source)
        if not result["ordinary"].startswith("Ran successfully") or result["public_pass"] or not result["reference"].startswith("FAIL"):
            raise ValueError(f"Controlled case does not expose a finite mismatch: {uid}")
        feedback[uid] = result
    path = out / "public_feedback.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != feedback:
        raise ValueError("Controlled public feedback changed")
    path.write_text(json.dumps(feedback, indent=2) + "\n", encoding="utf-8")
    print("Six finite scalar cases have a reference mismatch and a numerical diagnostic.")


if __name__ == "__main__":
    prepare(OUT / "controlled")
