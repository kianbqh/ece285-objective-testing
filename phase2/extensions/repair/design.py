"""Frozen public specifications, generation settings and feedback layout."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "phase2/results/extensions/repair"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SEEDS = (701, 1701)
ARMS = ("A", "B", "C")
SETTINGS = dict(max_new_tokens=384, temperature=0.6, top_p=0.9, top_k=50,
                do_sample=True, num_beams=1)
SYSTEM = (
    "Write one Python function objective(a, b, c, d, w) using PyTorch. "
    "Return just a single Python code block. Use only tensor arithmetic, indexing, tensor "
    "reductions and torch/torch.nn.functional operations. No loop, helper functions, "
    "example, tests, I/O or installation. torch and torch.nn.functional as F are available. "
    "Preserve autograd and input dtype. Do not hard-code input shapes."
)
VAE = (
    "a is the decoder output [B,C,H,W]; b is the image target in [0,1] of the same shape. "
    "c and d are the posterior mean and log variance [B,Z], respectively. w is a positive "
    "vector [B]. K per example is KL of the diagonal Gaussian posterior to the standard normal "
    "summed across latent coordinates. "
)
DIFF = (
    "a is a diffusion model's prediction, b is the sampled noise, and c is the clean image; "
    "all have shape [B,C,H,W]. d contains per-example cumulative alphas in (0,1), shape [B]; "
    "w contains strictly positive per-example weights [B]. "
)
TASKS = {
    "V1": VAE + "Treat a as logits. For each image sum binary cross-entropy with logits "
          "over channels and pixels and add 0.37 times K. Return the arithmetic mean of "
          "these per-image losses over B. Ignore w.",
    "V2": VAE + "Per image sum squared differences between the raw decoder output a and b "
          "over channels and pixels. Add 0.7 times K. Return the weighted average of these "
          "image losses using w and divide by the sum of weights.",
    "V3": VAE + "Treat a as logits. For each image average binary cross-entropy with logits "
          "over channels and pixels. Add that image's w times its K. Return the arithmetic "
          "mean over B. The reconstruction term is unweighted.",
    "D1": DIFF + "Use the supplied noise b as target. For each image average squared "
          "prediction error across channels and pixels, multiply by its w, then take the "
          "arithmetic mean over B (denominator B).",
    "D2": DIFF + "Use clean c as target. For each image average squared prediction error "
          "across channels and pixels, then compute the weighted average using w, "
          "dividing by the sum of weights.",
    "D3": DIFF + "For each image the velocity target is sqrt(d)*b - sqrt(1-d)*c, using "
          "that image's cumulative alpha d. Calculate the mean squared velocity prediction "
          "error over channels and pixels. Multiply by the per-image w, then take the "
          "arithmetic mean over B (denominator B).",
}


def feedback_text(records, arm):
    sections = ["Ordinary execution on a public fixture: " + records["ordinary"]]
    if arm in ("B", "C"):
        sections.append("Comparison against the declared objective: " + records["reference"])
    if arm == "C":
        sections.append("Term-level diagnostic on that fixture: " + records["diagnostic"])
    return "\n".join(sections)


def messages(task, candidate=None, feedback=None):
    initial = [dict(role="system", content=SYSTEM), dict(role="user", content=TASKS[task])]
    if candidate is None:
        return initial
    initial.append(dict(role="assistant", content=candidate))
    initial.append(dict(role="user", content=(
        "You have one revision. Review the specification, your preceding function, and "
        "the following feedback. Return the complete objective function. If the implementation "
        "is already correct you may return it unchanged.\n" + feedback)))
    return initial
