"""Interpret straight-line tensor expressions. Generated Python is never executed or imported."""
import ast
import math
import operator
import re

import torch
import torch.nn.functional as F

LIMIT = 1_000_000
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow}
FUNCTIONS = {f"torch.{name}": getattr(torch, name) for name in (
    "sum", "mean", "exp", "log", "sqrt", "square", "pow", "sigmoid", "log1p", "abs",
    "flatten", "reshape", "div", "mul", "add", "sub", "clamp", "numel")}
for alias in ("F", "torch.nn.functional"):
    for name in ("binary_cross_entropy_with_logits", "binary_cross_entropy", "mse_loss", "softplus",
                 "kl_div", "logsigmoid"):
        FUNCTIONS[f"{alias}.{name}"] = getattr(F, name)
METHODS = {"sum", "mean", "exp", "log", "sqrt", "square", "pow", "sigmoid", "log1p", "abs",
           "flatten", "reshape", "view", "unsqueeze", "squeeze", "dim", "size", "numel", "float",
           "double", "detach", "contiguous", "transpose", "permute", "clamp", "mul", "div", "add", "sub"}


def extract_source(raw):
    if len(raw) > 8000:
        raise ValueError("source exceeds parser budget")
    if "```" not in raw:
        return raw.strip()
    match = re.fullmatch(r"\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n?```\s*", raw, flags=re.S | re.I)
    if not match or "```" in match[1]:
        raise ValueError("expected one complete code block")
    return match[1].strip()


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        name = dotted(node.value)
        if name:
            return name + "." + node.attr
    return ""


def check_size(val):
    if torch.is_tensor(val) and (val.numel() > LIMIT or val.ndim > 8):
        raise ValueError("tensor exceeds evaluator budget")
    return val


def check_broadcast(left, right):
    if torch.is_tensor(left) and torch.is_tensor(right):
        shape = torch.broadcast_shapes(left.shape, right.shape)
        if len(shape) > 8 or math.prod(shape) > LIMIT:
            raise ValueError("broadcast exceeds evaluator budget")


def expression(node, env, aliases):
    get = lambda child: expression(child, env, aliases)
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.Constant):
        if type(node.value) in (float, int) and abs(node.value) <= LIMIT:
            return node.value
        if node.value is None or node.value is Ellipsis or type(node.value) is bool:
            return node.value
        if isinstance(node.value, str) and node.value in ("sum", "none", "mean", "batchmean"):
            return node.value
        raise ValueError("unsupported literal")
    if isinstance(node, (ast.Tuple, ast.List)):
        if len(node.elts) > 16:
            raise ValueError("tuple exceeds evaluator budget")
        return tuple(get(item) for item in node.elts)
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
        val = get(node.operand)
        return -val if isinstance(node.op, ast.USub) else +val
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = get(node.left), get(node.right)
        if not all(torch.is_tensor(item) or type(item) in (int, float, bool) for item in (left, right)):
            raise ValueError("only numeric arithmetic is allowed")
        if isinstance(node.op, ast.Pow) and (type(right) not in (int, float) or abs(right) > 8):
            raise ValueError("power exceeds evaluator budget")
        check_broadcast(left, right)
        result = OPS[type(node.op)](left, right)
        if type(result) is int and abs(result) > LIMIT:
            raise ValueError("integer exceeds evaluator budget")
        return check_size(result)
    if isinstance(node, ast.Slice):
        return slice(*(None if val is None else get(val) for val in (node.lower, node.upper, node.step)))
    if isinstance(node, ast.Subscript):
        val, index = get(node.value), get(node.slice)
        items = index if isinstance(index, tuple) else (index,)
        if any(type(i) not in (int, slice) and i is not None and i is not Ellipsis for i in items):
            raise ValueError("only basic indexing is supported")
        return check_size(val[index])
    if isinstance(node, ast.Attribute) and node.attr in ("shape", "ndim"):
        obj = get(node.value)
        if torch.is_tensor(obj):
            return obj.shape if node.attr == "shape" else obj.ndim
    if isinstance(node, ast.Call):
        if any(kw.arg is None for kw in node.keywords):
            raise ValueError("expanded keyword arguments are unsupported")
        args, kw = [get(x) for x in node.args], {k.arg: get(k.value) for k in node.keywords}
        if any(k in ("out", "inplace") or k.startswith("_") for k in kw):
            raise ValueError("mutation is unsupported")
        name = dotted(node.func)
        first, _, rest = name.partition(".")
        resolved = aliases.get(first, first) + (("." + rest) if rest else "")
        if resolved in FUNCTIONS:
            if len(args) >= 2:
                check_broadcast(args[0], args[1])
            return check_size(FUNCTIONS[resolved](*args, **kw))
        if name == "range" and len(args) <= 3 and all(type(v) is int and abs(v) <= 16 for v in args):
            return range(*args)
        if name in ("tuple", "list") and len(args) == 1 and isinstance(args[0], (range, tuple, torch.Size)):
            return tuple(args[0])
        if name == "len" and len(args) == 1:
            return len(args[0])
        if isinstance(node.func, ast.Attribute) and node.func.attr in METHODS:
            obj = get(node.func.value)
            if torch.is_tensor(obj):
                if node.func.attr in ("add", "mul", "sub", "div") and args:
                    check_broadcast(obj, args[0])
                return check_size(getattr(obj, node.func.attr)(*args, **kw))
        raise ValueError(f"unsupported call {name or getattr(node.func, 'attr', 'expression')}")
    raise ValueError(f"unsupported expression {type(node).__name__}")


def imports(node, aliases):
    if isinstance(node, ast.Import):
        for item in node.names:
            if item.name not in ("torch", "torch.nn.functional"):
                raise ValueError("only torch and functional imports are allowed")
            if item.asname:
                aliases[item.asname] = item.name
        return True
    if isinstance(node, ast.ImportFrom):
        if node.level or node.module not in ("torch", "torch.nn", "torch.nn.functional"):
            raise ValueError("unsupported import")
        for item in node.names:
            full = f"{node.module}.{item.name}"
            if full not in FUNCTIONS and full != "torch.nn.functional":
                raise ValueError("unsupported imported operation")
            aliases[item.asname or item.name] = full
        return True
    return False


def bind(target, val, env):
    if isinstance(target, ast.Name) and not target.id.startswith("_"):
        env[target.id] = val
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(val, (tuple, torch.Size)) and len(target.elts) == len(val):
        for name, value in zip(target.elts, val):
            bind(name, value, env)
    else:
        raise ValueError("unsupported assignment")


def compile_program(raw):
    code = extract_source(raw)
    tree = ast.parse(code)
    if sum(1 for _ in ast.walk(tree)) > 500:
        raise ValueError("AST exceeds evaluator budget")
    aliases, funcs = {}, []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            funcs.append(stmt)
        elif not imports(stmt, aliases):
            raise ValueError("unexpected top-level statement")
    if len(funcs) != 1 or funcs[0].name != "objective":
        raise ValueError("expected exactly one objective function")
    fn = funcs[0]
    if (fn.decorator_list or fn.args.posonlyargs or fn.args.kwonlyargs or fn.args.kwarg
            or fn.args.vararg or fn.args.defaults or [x.arg for x in fn.args.args] != list("abcdw")):
        raise ValueError("expected signature objective(a, b, c, d, w)")

    def objective(a, b, c, d, w):
        env = dict(zip("abcdw", (a, b, c, d, w)))
        local = aliases.copy()
        for stmt in fn.body:
            if imports(stmt, local) or isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                value = expression(stmt.value, env, local)
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for target in targets:
                    bind(target, value, env)
            elif isinstance(stmt, ast.Return):
                return expression(stmt.value, env, local)
            else:
                raise ValueError("unsupported statement " + type(stmt).__name__)
        raise ValueError("missing return")
    return objective
