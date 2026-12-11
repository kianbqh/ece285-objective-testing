"""Black-box probes for one declared DDPM configuration. No source inspection."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from blind_ref import terms, loss as reference_loss

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / 'phase2/extensions/diagnostic'))
from estimator import estimate

PIN = '1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5'
DESIGN = {
    'discovery': [(104729, 7, [0, 1, 23, 99]), (130363, 12, [4, 53, 98]),
                  (155921, 9, [0, 31, 60, 87, 99])],
    'holdout': [(196613, 8, [0, 9, 41, 82, 99]), (262147, 13, [1, 27, 78])],
}

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def compare(rows, name, actual, wanted):
    value = actual.detach().double()
    target = wanted.detach().double()
    row = {'name':name, 'shape':list(value.shape)}
    if value.shape != target.shape:
        row.update(passed=False, reason='shape', expected_shape=list(target.shape))
    elif not bool(torch.isfinite(value).all() and torch.isfinite(target).all()):
        row.update(passed=False, reason='nonfinite')
    else:
        diff = (value - target).abs()
        row.update(max_abs=float(diff.max()), reference_max=float(target.abs().max()),
                   passed=bool(torch.allclose(value,target,atol=2e-6,rtol=2e-5)),
                   strict=bool(torch.allclose(value,target,atol=1e-10,rtol=1e-10)))
    rows.append(row)

def probe(gd, betas, seed, side, times):
    rng = torch.Generator().manual_seed(seed)
    t = torch.tensor(times)
    shape = (len(t), 1, side, side + 2)
    def draw():
        return torch.randn(shape, generator=rng, dtype=torch.float64)
    x0, eps, pattern = draw().tanh(), draw(), draw()
    beta = torch.from_numpy(betas)
    abar = (1-beta).cumprod(0)
    def broadcast(values):
        return values.reshape(-1, 1, 1, 1)
    a, s = broadcast(abar[t].sqrt()), broadcast((1-abar[t]).sqrt())
    xt = a*x0 + s*eps
    rows = []
    def objective(p):
        return gd.training_losses(lambda *_: p, x0, t, noise=eps)['loss']
    def scalar(p):
        return objective(p).mean()
    compare(rows,'q_sample',gd.q_sample(x0,t,noise=eps),xt)
    compare(rows,'loss_at_true_noise',objective(eps),torch.zeros(len(t)))
    compare(rows,'loss_at_plus_0.1',objective(eps+.1),torch.full((len(t),),.01,dtype=torch.float64))
    weights = torch.linspace(.7,1.4,len(t),dtype=torch.float64)
    p = (eps + .13 + .29*pattern).detach().requires_grad_()
    out = objective(p)
    compare(rows,'spatially_varying_loss',out,reference_loss(p,eps))
    grad = torch.autograd.grad((out*weights).sum(),p)[0]
    expected_grad = 2*(p.detach()-eps)*broadcast(weights)/p[0].numel()
    compare(rows,'spatially_varying_output_gradient',grad,expected_grad)
    implied = p.detach() - grad*p[0].numel()/(2*broadcast(weights)) - eps
    zero_map = torch.zeros_like(implied)
    compare(rows,'implied_target_minus_known_noise',implied,zero_map)

    theta = torch.tensor([.23,-.37,.16],dtype=torch.float64,requires_grad=True)
    captured = {}
    def predictor(x,clock):
        captured.update(xt=x.detach().clone(),t=clock.detach().clone())
        return theta[0]*x+theta[1]*broadcast(clock.double()/100)+theta[2]
    actual = gd.training_losses(predictor,x0,t,noise=eps)['loss']
    compare(rows,'native_training_denoiser_input',captured['xt'],xt)
    compare(rows,'native_training_denoiser_time',captured['t'],t)
    other = theta.detach().clone().requires_grad_()
    gold = reference_loss(other[0]*xt+other[1]*broadcast(t.double()/100)+other[2],eps)
    compare(rows,'learnable_denoiser_loss',actual,gold)
    g = torch.autograd.grad((actual*weights).sum(),theta)[0]
    gref = torch.autograd.grad((gold*weights).sum(),other)[0]
    compare(rows,'learnable_denoiser_parameter_gradient',g,gref)
    size = float(gref.abs().max())
    rows.append({'name':'reference_parameter_gradient_has_signal','passed':size>1e-3,'max_abs_reference_gradient':size})

    uniform = estimate(scalar,eps)
    rows.append({'name':'three_point_signed_shift',
                 'passed':uniform['status']=='ok' and abs(uniform['estimate'])<=1e-6,
                 'details':uniform})
    def oracle(*_):
        return eps
    undo = gd.p_mean_variance(oracle,xt,t,clip_denoised=False)
    compare(rows,'reverse_estimated_clean_image',undo['pred_xstart'],x0)
    positive = t>0
    means = x0.clone()
    variances = torch.zeros_like(x0)
    if positive.any():
        _, prev_mean, prev_var = terms(betas,x0[positive],t[positive],eps[positive])
        means[positive] = prev_mean
        variances[positive] = prev_var.expand_as(prev_mean)
    compare(rows,'ddpm_posterior_mean',undo['mean'],means)
    compare(rows,'ddpm_posterior_variance',undo['variance'],variances)
    prev_abar = torch.cat((torch.ones(1,dtype=beta.dtype),abar[:-1]))
    expected_step = broadcast(prev_abar[t].sqrt())*x0 + broadcast((1-prev_abar[t]).sqrt())*eps
    step = gd.ddim_sample(oracle,xt,t,eta=0.,clip_denoised=False)
    compare(rows,'ddim_eta_zero_single_update',step['sample'],expected_step)
    return {'seed':seed,'shape':shape,'times':times,'checks':rows,
            'recommendation':'No uniform intervention indicated' if uniform['status']=='ok' and abs(uniform['estimate'])<=1e-6 else 'Examine full gradient and cross-batch consistency before interpreting offset'}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--upstream',type=Path,required=True)
    ap.add_argument('--stage',choices=list(DESIGN),required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.upstream=args.upstream.resolve()
    rev=subprocess.check_output(['git','-C',str(args.upstream),'rev-parse','HEAD'],text=True).strip()
    if rev!=PIN or subprocess.check_output(['git','-C',str(args.upstream),'diff','HEAD','--name-only']):
        raise ValueError('target pin or tree mismatch')
    if args.out.exists():
        raise FileExistsError(args.out)
    sys.path.insert(0,str(args.upstream))
    torch.set_num_threads(1)
    torch.manual_seed(9143)
    betas=np.linspace(.0005,.02,100,dtype=np.float64)
    record={'stage':args.stage,'utc':datetime.now(timezone.utc).isoformat(),'git_pin':rev,
            'torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version(),
            'device':'CPU','code_sha256':{p.name:digest(p) for p in
               [Path(__file__),HERE/'blind_ref.py',HERE/'01-protocol.md',PROJECT/'phase2/extensions/diagnostic/estimator.py']},
            'batches':[]}
    try:
        from improved_diffusion import gaussian_diffusion as impl
        assert Path(impl.__file__).resolve().is_relative_to(args.upstream)
        gd=impl.GaussianDiffusion(betas=betas,model_mean_type=impl.ModelMeanType.EPSILON,
                                  model_var_type=impl.ModelVarType.FIXED_SMALL,
                                  loss_type=impl.LossType.MSE,rescale_timesteps=False)
        for seed,side,times in DESIGN[args.stage]:
            try:
                result=probe(gd,betas,seed,side,times)
            except Exception as exc:
                result={'seed':seed,'unresolved_error_type':type(exc).__name__}
            record['batches'].append(result)
    except Exception as exc:
        record['unresolved_import_or_configuration_error']=type(exc).__name__
    rows=[r for b in record['batches'] for r in b.get('checks',[])]
    record['totals']={'reported_checks':len(rows),'failed':[r['name'] for r in rows if not r['passed']],
                      'incomplete_batches':len(DESIGN[args.stage])-sum('checks' in b for b in record['batches']),
                      'strict_precision_only':sorted({r['name'] for r in rows if r['passed'] and r.get('strict') is False})}
    args.out.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(record['totals']))
    print([(b['seed'],b.get('unresolved_error_type')) for b in record['batches']])
    if record['totals']['incomplete_batches'] or record['totals']['failed']: sys.exit(2)

if __name__=='__main__':
    main()
