"""Frozen week-one necessary-condition contracts, not complete verification."""
import torch
def gradients(loss, params):
    params=[p for p in params if p.requires_grad]
    if not params:return [],[]
    gs=torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True) if loss.requires_grad else [None]*len(params)
    return [torch.zeros_like(p) if g is None else g for p,g in zip(params,gs)],params
def residual(lhs,rhs,atol=1e-7,rtol=1e-5):
    if not lhs:return {"status":"inconclusive","reason":"no_active_parameters","passed":False}
    lhs=torch.cat([x.reshape(-1) for x in lhs]);rhs=torch.cat([x.reshape(-1) for x in rhs])
    finite=bool(torch.isfinite(lhs).all() and torch.isfinite(rhs).all())
    err=float(torch.linalg.vector_norm(lhs-rhs));scale=max(float(torch.linalg.vector_norm(lhs)),float(torch.linalg.vector_norm(rhs)))
    passed=finite and err<=atol+rtol*scale
    return {"status":"pass" if passed else "fail","passed":passed,"absolute_l2":err,"scale_l2":scale,"relative_l2":err/max(scale,1e-12),"tolerance":atol+rtol*scale,"finite":finite}
def vae_beta_invariance(loss_at_beta,decoder_params,atol=1e-7,rtol=1e-5):
    g1,_=gradients(loss_at_beta(.2),decoder_params)
    g2,_=gradients(loss_at_beta(1.3),decoder_params)
    result=residual(g1,g2,atol,rtol)
    result["contract"]="vae_beta_decoder_invariance"
    # Zero responses satisfy the equation vacuously. Report, do not call a bug.
    result["vacuous_zero_response"]=bool(g1) and all(bool((g==0).all()) for g in g1+g2)
    return result
def ddpm_noise_response(candidate_call,x,noise,t,params,weights,atol=1e-7,rtol=1e-5,seed=285):
    # Independent declared schedule, not read from the candidate's target code.
    betas=torch.linspace(1e-4,.02,1000,dtype=x.dtype,device=x.device)
    ab=torch.exp(torch.cumsum(torch.log1p(-betas),0))[t].reshape(-1,1,1,1)
    a=ab.sqrt();s=(1-ab).sqrt()
    generator=torch.Generator(device=noise.device).manual_seed(seed)
    delta=.03*torch.randn(noise.shape,device=noise.device,dtype=noise.dtype,generator=generator).clamp(-2,2)*(x.abs()<.9)
    xp=x-(s/a)*delta;ep=noise+delta
    first=candidate_call(x,noise,t);second=candidate_call(xp,ep,t)
    expected_xt=a*x+s*noise
    actual_input_residual=max(float((first["xt"]-second["xt"]).abs().max()),float((first["xt"]-expected_xt).abs().max()))
    if actual_input_residual>1e-8:
        return {"contract":"ddpm_fixed_xt_gradient_response","status":"inconclusive","passed":False,"reason":"actual_model_input_not_preserved","input_max_residual":actual_input_residual}
    g1,active=gradients(first["loss"],params);g2,_=gradients(second["loss"],params)
    n=x.numel()
    probe=(first["prediction"]*delta*weights.reshape(-1,1,1,1)).sum()
    vjp,_=gradients(probe,params)
    result=residual([b-a for a,b in zip(g1,g2)],[-2*v/n for v in vjp],atol,rtol)
    result.update({"contract":"ddpm_fixed_xt_gradient_response","input_max_residual":actual_input_residual,"delta_l2":float(delta.norm()),"expected_gradient_delta_l2":float(torch.cat([(-2*v/n).reshape(-1) for v in vjp]).norm())})
    return result

