import pytest
import torch

from design import ARMS, TASKS, feedback_text
from public_check import fixture, grade, reference
from safe_program import compile_program


def test_tensor_interpreter_and_torch_import_alias():
    source = """import torch.nn.functional as F
def objective(a, b, c, d, w):
    r = F.binary_cross_entropy_with_logits(a, b, reduction='none').flatten(1).sum(1)
    k = (c.pow(2) + d.exp() - d - 1).sum(dim=-1)*0.5
    return (r + 0.37*k).mean()
"""
    args = fixture("V1")
    assert torch.allclose(compile_program(source)(*args), reference("V1", *args))
    assert grade("V1", source)["public_pass"]


def test_loss_only_agreement_can_have_wrong_gradient():
    source = """def objective(a, b, c, d, w):
    return (((a-b).square().flatten(1).mean(1))*w).mean().detach()
"""
    row = grade("D1", source)
    assert not row["public_pass"]
    assert "Connected gradient groups=0/1" in row["ordinary"]
    assert "FAIL" in row["reference"]
    assert "observed gradient" in row["diagnostic"]


@pytest.mark.parametrize("expr", ["open('x')", "a.__class__", "a.resize_(8000000)", "torch.load('x')"])
def test_generated_expressions_are_not_executed(expr):
    fn = compile_program(f"def objective(a, b, c, d, w):\n    return {expr}")
    with pytest.raises(ValueError):
        fn(*fixture("D1"))


def test_paired_feedback_is_nested():
    feedback = dict(ordinary="o", reference="r", diagnostic="d")
    a, b, c = [feedback_text(feedback, arm) for arm in ARMS]
    assert b.startswith(a + "\n") and c.startswith(b + "\n")
    assert len(TASKS) == 6
