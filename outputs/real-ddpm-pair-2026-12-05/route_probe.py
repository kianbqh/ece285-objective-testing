"""Exploratory black-box call tracing, without inspecting source or traceback.

The pass-through wrapper observes public arguments and the public return types. A second
run flips only clip_denoised at the observed boundary, without changing source on disk.
"""
import argparse
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from target_api import load

def error(exc):
    row={'exception':type(exc).__name__}
    if isinstance(exc,AttributeError):
        row.update(missing_attribute=exc.name,receiver_type=type(exc.obj).__name__)
    return row

def types_and_callable(output):
    out={'types':[type(part).__name__ for part in output]}
    if len(output)==4 and callable(output[3]):
        test=torch.tensor([-2.,0.,2.])
        try:out['callable_matches_identity']=bool(torch.equal(output[3](test),test))
        except Exception as exc:out['callable_error']=error(exc)
    return out

def run(cls,seed,kind,loss,force):
    gen=torch.Generator().manual_seed(seed)
    x=(torch.rand((3,1,6,7),generator=gen)-.5)*1.3
    eps=torch.randn(x.shape,generator=gen)
    t=torch.tensor([0,1+seed%8,12])
    gd=cls(betas=np.linspace(.001,.025,15),model_mean_type=kind,model_var_type='fixed-small',loss_type=loss)
    original=gd.p_mean_var
    calls=[]
    net_calls=[]
    def hooked(*args,**kwargs):
        parsed=inspect.signature(original).bind(*args,**kwargs)
        parsed.apply_defaults()
        key='clip_denoised'
        rec={'requested_clip':bool(parsed.arguments[key]),'requested_pred':bool(parsed.arguments['return_pred'])}
        calls.append(rec)
        if force is not None:parsed.arguments[key]=force
        rec['used_clip']=bool(parsed.arguments[key])
        try:
            out=original(*parsed.args,**parsed.kwargs)
            rec.update(types_and_callable(out))
            return out
        except Exception as exc:
            rec.update(error(exc))
            raise
    gd.p_mean_var=hooked
    def predictor(xt,tt):
        net_calls.append(1)
        return eps if kind=='eps' else x if kind=='x_0' else .5*x
    row={'seed':seed,'kind':kind,'loss':loss,'force_clip':force,'calls':calls}
    try:
        actual=gd.train_losses(predictor,x,t,noise=eps)
        row.update(ok=bool(torch.isfinite(actual).all()),values=actual.tolist())
    except Exception as exc:row.update(ok=False,**error(exc))
    row['network_calls']=len(net_calls)
    # Independently ask for the predicted clean image in the direct-mean branch.
    if kind=='mean' and loss=='kl':
        try:row['requested_x0_return']=types_and_callable(original(predictor,gd.q_sample(x,t,noise=eps),t,clip_denoised=False,return_pred=True))
        except Exception as exc:row['requested_x0_return']=error(exc)
    return row

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--label',required=True,choices=['A','B'])
    ap.add_argument('--stage',required=True,choices=['discovery','holdout'])
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    torch.set_num_threads(1)
    cls=load(args.label)
    rows=[run(cls,s,k,l,f) for s in ([73,191,359] if args.stage=='discovery' else [487,619])
          for k in ('eps','x_0','mean') for l in ('mse','kl') for f in (None,True,False)]
    args.out.write_text(json.dumps({'label':args.label,'stage':args.stage,'utc':datetime.now(timezone.utc).isoformat(),'rows':rows},indent=2)+'\n',encoding='utf-8')
    print([(r['kind'],r['ok'],r['calls'],r.get('requested_x0_return')) for r in rows[:18] if r['loss']=='kl' and r['force_clip'] is None])
