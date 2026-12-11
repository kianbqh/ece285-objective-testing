"""Paired training calls: a separable toy denoiser should be indifferent to batch packing.

This is an independent behavioral cross-check. It does not presume that a specific head
is wrong. Inputs, noise, times, weights and per-example predictions are held fixed.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from target_api import load

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--label',choices=('A','B'),required=True)
    ap.add_argument('--stage',choices=('discovery','holdout'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    cls=load(args.label)
    torch.set_num_threads(1)
    results=[]
    for seed in ([73,191,359] if args.stage=='discovery' else [487,619]):
        rng=torch.Generator().manual_seed(seed)
        shape=(4,1,5+(seed%3),9)
        x=torch.randn(shape,generator=rng,dtype=torch.float32).tanh()
        e=torch.randn(shape,generator=rng,dtype=torch.float32)
        t=torch.tensor([0,2,11,24])
        for loss in ('mse','kl'):
            for mode in ('eps','x_0','mean'):
                for var in ('fixed-small','fixed-large','learned'):
                    if loss=='mse' and var=='learned':continue
                    def network(xt,clock):
                        p=.24*xt+.03
                        return torch.cat((p,-.2+.08*xt),dim=1) if var=='learned' else p
                    row={'seed':seed,'loss':loss,'mode':mode,'var':var}
                    where='construct'
                    try:
                        gd=cls(betas=np.linspace(.003,.033,25),model_mean_type=mode,model_var_type=var,loss_type=loss)
                        where='batch'
                        bat=gd.train_losses(network,x,t,noise=e)
                        where='singleton'
                        singles=torch.cat([gd.train_losses(network,x[j:j+1],t[j:j+1],noise=e[j:j+1]) for j in range(4)])
                        row.update(batch_shape=list(bat.shape),singles_shape=list(singles.shape))
                        row['ok']=(bat.shape==singles.shape and bool(torch.allclose(bat,singles,atol=2e-6,rtol=2e-5)))
                        if bat.shape==singles.shape:
                            row['max_abs']=float((bat-singles).abs().max())
                    except Exception as exc:
                        row.update(exception=type(exc).__name__,stopped_at=where)
                    results.append(row)
    record={'label':args.label,'stage':args.stage,'utc':datetime.now(timezone.utc).isoformat(),'rows':results}
    args.out.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print({'records':len(results),'pass':sum(r.get('ok') is True for r in results),
           'mismatch':sum(r.get('ok') is False for r in results),'exceptions':sum('exception' in r for r in results)})
if __name__=='__main__':
    main()
