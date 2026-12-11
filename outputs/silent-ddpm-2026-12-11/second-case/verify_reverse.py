"""Independent held-out inputs for reverse-coefficient identification; source stays sealed."""
import torch
from diagnose import build, g, save


def verify(label, steps, schedule):
    c=build(label,steps=steps,beta_start=.0001,beta_end=.02,device="cpu",schedule=schedule)
    beta,ab=c.betas.flatten(),c.alpha_bar.flatten()
    x=torch.randn((9,1,3,3),generator=g(704))
    eps=torch.randn(x.shape,generator=g(705))
    z=torch.randn(x.shape,generator=g(706))
    rows=[]
    for i in [0,1,steps//7,steps//2,steps-1]:
        b=beta[i]; a=1-b; prev=ab[i-1] if i else torch.tensor(1.)
        clean=((x-(1-ab[i]).sqrt()*eps)/ab[i].sqrt()).clamp(-1,1)
        bases=[x.flatten(),clean.flatten(),z.flatten()]
        observed=c.step(x.clone(),i,eps.clone(),z.clone()).flatten()
        coeff=torch.linalg.lstsq(torch.stack(bases,1),observed).solution
        proper=[(a.sqrt()*(1-prev)/(1-ab[i])).item(),(b*prev.sqrt()/(1-ab[i])).item(),(b*(1-prev)/(1-ab[i])).sqrt().item()]
        alternative=[a.sqrt().item(),(b/a.sqrt()).item(),b.sqrt().item() if i else 0.]
        if i==0:
            proper=[0.,1.,0.]
        err=lambda w: float((torch.stack(bases,1)@torch.tensor(w)-observed).abs().max())
        rows.append({"t":i,"regressed_coefficients":coeff.tolist(),"fitted_linear_residual":err(coeff.tolist()),
                     "posterior_formula_error":err(proper),"local_formula_error":err(alternative),
                     "posterior_coefficients":proper,"local_coefficients":alternative})
    return rows

if __name__=="__main__":
    save("reverse-verification.json",{f"{l}-{s}-{n}":verify(l,n,s) for l in "AB" for s,n in [("linear",120),("linear",1000),("cosine",83)]})
