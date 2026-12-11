"""Post-probe cross-over to separate reverse drift from reverse innovation scale."""
import torch
from diagnose import g, mix, oracle, score, build, save, SEEDS


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    truth=mix((131072,),g(874)).sort().values
    out={}
    for T,b_end in [(80,.15),(1000,.02)]:
        cases={label:build(label,steps=T,beta_start=.0001,beta_end=b_end,schedule="linear",device="cpu") for label in "AB"}
        z0=torch.zeros(1,1,1,1)
        # Measure the native derivative with respect to a fresh innovation.
        scale={k:torch.tensor([(case.step(z0.clone(),t,z0.clone(),torch.ones_like(z0))-
                                case.step(z0.clone(),t,z0.clone(),z0.clone())).item() for t in range(T)]) for k,case in cases.items()}
        for seed in SEEDS:
            gi=g(seed)
            start=torch.randn((8,1,28,28),generator=gi)
            states={k:start.clone() for k in ("AA","AB","BA","BB")}
            for t in reversed(range(T)):
                z=torch.randn(start.shape,generator=gi)
                ts=torch.full((len(start),),t,dtype=torch.long)
                for k,x in states.items():
                    c=cases[k[0]]
                    eps=oracle(x,ts,c.alpha_bar.flatten())
                    mu=c.step(x,t,eps,torch.zeros_like(x))
                    states[k]=mu+scale[k[1]][t]*z
            for k,x in states.items():
                out[f"{T}-{seed}-{k}"]=score(x.clamp(-1,1),truth)
    save("cross-step-results.json",out)

if __name__=="__main__":
    run()
