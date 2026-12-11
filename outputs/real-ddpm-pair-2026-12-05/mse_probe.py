"""Exercise the actual training loss with prescribed network predictions. No source reads."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from oracle import coefficients, mse_per_example, output_gradient, q_sample
from target_api import load

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'phase2/extensions/diagnostic'))
from estimator import estimate

SEEDS = {'discovery': [73,191,359], 'holdout':[487,619]}
SHAPES = {73:(4,1,7,9),191:(3,2,8,5),359:(5,1,6,11),487:(3,1,13,8),619:(4,2,5,7)}
BETAS = np.linspace(.001,.028,61,dtype=np.float64)

def check(name, found, wanted):
    a,b=found.detach().double(),wanted.detach().double()
    result={'test':name,'actual_shape':list(a.shape),'expected_shape':list(b.shape)}
    if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return dict(result,ok=False)
    error=(a-b).abs()
    result.update(ok=bool(torch.allclose(a,b,atol=2e-6,rtol=2e-5)),
                  max_abs=float(error.max()),reference_max=float(b.abs().max()))
    if a.numel()<=5:
        result.update(actual=a.tolist(),expected=b.tolist())
    return result

def prev_mean(x0, xt, t):
    ab=torch.as_tensor(1.-BETAS).cumprod(0)
    prev=torch.cat((torch.ones(1,dtype=torch.float64),ab[:-1]))
    a,b=ab[t],torch.as_tensor(BETAS)[t]
    shaped=lambda v:v.reshape(-1,1,1,1)
    return shaped(prev[t].sqrt()*b/(1-a))*x0 + shaped((1-b).sqrt()*(1-prev[t])/(1-a))*xt

def make_fixture(seed):
    gen=torch.Generator().manual_seed(seed)
    draw=lambda:torch.randn(SHAPES[seed],generator=gen,dtype=torch.float32).double()
    x0,eps,z=draw().tanh(),draw(),draw()
    # Distinct time combinations for the two splits; each covers interior and endpoints.
    t=torch.tensor([0, 1+(seed%28),60,57,2][:len(x0)])
    return x0,eps,z,t

def target_for(kind,x0,eps,t,xt):
    return {'eps':lambda:eps,'x_0':lambda:x0,'mean':lambda:prev_mean(x0,xt,t)}[kind]()

def run_case(cls,seed,kind,var):
    x0,eps,z,t=make_fixture(seed)
    expected_x=q_sample(BETAS,x0,t,eps)
    reference=target_for(kind,x0,eps,t,expected_x)
    captured={}
    checks=[]
    result={'seed':seed,'kind':kind,'variance':var,'checks':checks}
    step='construct'
    try:
        gd=cls(betas=BETAS.copy(),model_mean_type=kind,model_var_type=var,loss_type='mse')
        def score(prediction,explicit=True):
            def denoiser(x,clock):
                captured.update(x=x.detach(),t=clock.detach())
                return prediction
            if explicit:
                return gd.train_losses(denoiser,x0,t,noise=eps)
            return gd.train_losses(denoiser,x0,t)
        step='known_target'
        at_target=score(reference)
        checks.append(check('actual_training_xt',captured['x'],expected_x))
        checks.append(check('actual_training_t',captured['t'],t))
        checks.append(check('loss_at_correct_answer',at_target,torch.zeros(len(t))))
        plus=score(reference+.1)
        checks.append(check('loss_at_plus_0.1',plus,torch.full_like(plus,.01)))
        step='map_and_gradient'
        w=torch.linspace(.7,1.3,len(t),dtype=torch.float64)
        p=(reference+.14+.27*z).detach().requires_grad_()
        l=score(p)
        checks.append(check('per_example_loss',l,mse_per_example(p,reference)))
        g=torch.autograd.grad((w*l).sum(),p)[0]
        want=output_gradient(p,reference,w)
        checks.append(check('output_gradient',g,want))
        implied=p.detach()-g*p[0].numel()/(2*w.reshape(-1,1,1,1))
        checks.append(check('implied_target',implied,reference))
        result['implied_minus_declared_mean']=float((implied-reference).mean())
        step='three_point'
        est=estimate(lambda v: score(v).mean(),reference)
        checks.append({'test':'three_point','ok':est['status']=='ok' and abs(est['estimate'])<=1e-6,**est})
        step='trainable_prediction'
        theta=torch.tensor([.21,-.18],dtype=torch.float64,requires_grad=True)
        def net(x,clock):
            captured.update(x=x.detach(),t=clock.detach())
            return theta[0]*x + theta[1]
        current=gd.train_losses(net,x0,t,noise=eps)
        param_grad=torch.autograd.grad(current.mean(),theta)[0]
        ref_theta=theta.detach().clone().requires_grad_()
        correct=mse_per_example(ref_theta[0]*expected_x+ref_theta[1],reference).mean()
        gold_grad=torch.autograd.grad(correct,ref_theta)[0]
        checks.append(check('connected_parameter_gradient',param_grad,gold_grad))
        with torch.no_grad():
            theta-=.01*param_grad
        updated=gd.train_losses(net,x0,t,noise=eps)
        checks.append(check('loss_after_one_step',updated,mse_per_example(theta[0]*expected_x+theta[1],reference)))
        step='implicit_training_noise'
        torch.manual_seed(seed+3001)
        implicit_p=(.24*z+.17).detach().requires_grad_()
        implicit_l=score(implicit_p,explicit=False)
        a,s=coefficients(BETAS,t,x0)
        recovered_noise=(captured['x']-a*x0)/s
        inferred=target_for(kind,x0,recovered_noise,t,captured['x'])
        checks.append(check('implicit_noise_loss',implicit_l,mse_per_example(implicit_p,inferred)))
        ig=torch.autograd.grad(implicit_l.mean(),implicit_p)[0]
        checks.append(check('implicit_noise_gradient',ig,output_gradient(implicit_p,inferred)/len(t)))
    except Exception as exc:
        result.update(stopped_at=step,exception=type(exc).__name__)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--label',choices=['A','B'],required=True)
    ap.add_argument('--stage',choices=SEEDS,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    torch.set_num_threads(1)
    record={'label':a.label,'stage':a.stage,'started_utc':datetime.now(timezone.utc).isoformat(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':[]}
    try:
        cls=load(a.label)
        for seed in SEEDS[a.stage]:
            for kind in ('eps','x_0','mean'):
                for v in ('fixed-small','fixed-large'):
                    record['cases'].append(run_case(cls,seed,kind,v))
            # API acceptance only. Learned-variance output layout is exercised by the KL study.
            try:
                gd=cls(betas=BETAS.copy(),model_mean_type='eps',model_var_type='learned',loss_type='mse')
                x,e,z,t=make_fixture(seed)
                gd.train_losses(lambda xt,clock: torch.cat((e,z),dim=1),x,t,noise=e)
                status='accepted'
            except Exception as exc: status=type(exc).__name__
            record.setdefault('learned_mse_api_only',[]).append(status)
    except Exception as exc:
        record['adapter_exception']=type(exc).__name__
    rows=[c for b in record['cases'] for c in b['checks']]
    record['summary']={'complete_cases':sum('exception' not in b for b in record['cases']),
                       'stops':sorted({str((b['stopped_at'],b['exception'])) for b in record['cases'] if 'exception'in b}),
                       'numeric_checks':len(rows),'failure_types':sorted({c['test'] for c in rows if not c['ok']})}
    a.out.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(a.label,a.stage,record['summary'],record.get('adapter_exception',''))

if __name__=='__main__':
    main()
