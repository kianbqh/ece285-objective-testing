"""Controlled week-one GPU pilot. Labels are used only for reporting."""
import os,pathlib,json,time,hashlib,traceback,argparse,csv,gc
ROOT=pathlib.Path(__file__).resolve().parent
for k,v in {"TEMP":"tmp","TMP":"tmp","HF_HOME":"cache/huggingface","TORCH_HOME":"cache/torch"}.items():
    p=ROOT/v;p.mkdir(parents=True,exist_ok=True);os.environ[k]=str(p)
os.environ["OMP_NUM_THREADS"]="4";os.environ["MKL_NUM_THREADS"]="4";os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import numpy as np,torch
from torchvision.datasets import MNIST,CIFAR10
from torchvision.transforms import ToTensor
import vae_models as vae,ddpm_models as ddpm,contracts,math_baselines as ref
SPEC=json.loads((ROOT/"pilot_preregistration.json").read_text())
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
def sync():
    if torch.cuda.is_available():torch.cuda.synchronize()
def timed(fn):
    sync();start=time.perf_counter();out=fn();sync()
    return out,time.perf_counter()-start
def dataset(family):
    if family=="vae":return MNIST(str(ROOT/"data"),train=True,download=False,transform=ToTensor())
    mirror=ROOT/"data/cifar10_pilot.npz"
    if mirror.exists():
        arr=np.load(mirror)
        return torch.from_numpy(arr["images"]).permute(0,3,1,2).float()/255.
    return CIFAR10(str(ROOT/"data"),train=True,download=False,transform=ToTensor())
def images(ds,indices,family):
    samples=[ds[i] if isinstance(ds,torch.Tensor) else ds[i][0] for i in indices]
    x=torch.stack(samples)
    return x if family=="vae" else x*2-1
def ordinary(loss,params):
    gs,active=contracts.gradients(loss,params)
    finite=bool(torch.isfinite(loss)) and all(bool(torch.isfinite(g).all()) for g in gs)
    norm=float(torch.cat([g.reshape(-1) for g in gs]).norm()) if gs else 0.
    return {"passed":finite and norm>1e-12,"status":"pass" if finite and norm>1e-12 else "fail","loss":float(loss.detach()),"gradient_l2":norm,"zero_parameter_tensors":sum(bool((g==0).all()) for g in gs),"active_parameter_tensors":len(active)}
class FunctionalProxy:
    def __init__(self,model,mapping):self.model=model;self.mapping=mapping
    def __call__(self,*args,**kwargs):return torch.func.functional_call(self.model,self.mapping,args,kwargs)
def parameter_gradcheck(model,candidate,seed):
    active=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    base=torch.cat([p.detach().reshape(-1) for n,p in active]).clone()
    generator=torch.Generator(device=base.device).manual_seed(seed+1000)
    directions=torch.randint(0,2,(8,base.numel()),device=base.device,generator=generator).to(base.dtype)*2-1
    coefficients=torch.zeros(8,device=base.device,dtype=base.dtype,requires_grad=True)
    def fn(coeff):
        vector=base+coeff@directions
        offset=0;mapping={}
        for n,p in active:
            mapping[n]=vector[offset:offset+p.numel()].view_as(p);offset+=p.numel()
        return candidate(FunctionalProxy(model,mapping))["loss"]
    # Eight dense directions cover all active parameter entries. This is
    # directional gradcheck, not the full coordinate Jacobian. Avoids torch
    # fast_mode's quadratic diagnostic fallback on an expected failed case.
    passed=torch.autograd.gradcheck(fn,(coefficients,),eps=1e-6,atol=1e-4,rtol=1e-3,fast_mode=False,raise_exception=False)
    return {"passed":bool(passed),"status":"pass" if passed else "fail","mode":"8_dense_rademacher_parameter_directions","num_active_scalars":base.numel(),"num_directions":8}
def controlled(outdir, family_filter=None):
    path=outdir/"controlled.jsonl";rows=[]
    with path.open("w",encoding="utf-8") as log:
      for family in ["vae","ddpm"]:
        if family_filter and family!=family_filter:continue
        mod=vae if family=="vae" else ddpm;ds=dataset(family)
        for impl in SPEC["implementations"]:
          for case_group in ["correct","wrong"]:
            for case in SPEC["families"][family][case_group]:
              for seed in SPEC["seeds"]:
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                model=mod.build_model(impl).to(device="cuda",dtype=torch.float64).eval()
                mod.configure_case(model,case)
                x=images(ds,list(range((seed%50)*4,(seed%50)*4+4)),family).cuda().double()
                noise=torch.randn(x.shape[0],8,device="cuda",dtype=torch.float64) if family=="vae" else torch.randn_like(x)
                t=torch.tensor([25,75,125,175],device="cuda",dtype=torch.long)
                params=list(model.parameters())
                if family=="vae":
                    candidate=lambda m:mod.candidate_loss(m,x,noise,case,beta=.7)
                else:
                    candidate=lambda m:mod.candidate_loss(m,x,noise,t,case)
                row={"family":family,"implementation":impl,"case":case,"label":case_group,"seed":seed,"device":"cuda","dtype":"float64","parameter_count":sum(p.numel() for p in params)}
                try:
                    torch.cuda.reset_peak_memory_stats()
                    row["ordinary"],row["ordinary_seconds"]=timed(lambda:ordinary(candidate(model)["loss"],params))
                    row["gradcheck"],row["gradcheck_seconds"]=timed(lambda:parameter_gradcheck(model,candidate,seed))
                    if family=="vae":
                        cf=lambda:contracts.vae_beta_invariance(lambda beta:mod.candidate_loss(model,x,noise,case,beta)["loss"],mod.decoder_parameters(model),**{"atol":1e-7,"rtol":1e-5})
                    else:
                        # Declared weights independent of the candidate helper.
                        weights=.5+t.double()/999 if case=="weighted_mse" else torch.ones_like(t,dtype=torch.float64)
                        cf=lambda:contracts.ddpm_noise_response(lambda xx,ee,tt:mod.candidate_loss(model,xx,ee,tt,case),x,noise,t,params,weights,seed=seed+2000)
                    def compute_math():
                        current=candidate(model)
                        target=ref.vae_reference_loss(current["outputs"],x,.7) if family=="vae" else ref.ddpm_reference_loss(current["prediction"],noise,t,weights)
                        return ref.compare_loss_and_gradients(current["loss"],target,params,atol=1e-7,rtol=1e-5)
                    row["math_baseline"],row["math_baseline_seconds"]=timed(compute_math)
                    row["contract"],row["contract_seconds"]=timed(cf)
                    row["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
                    row["status"]="complete"
                except Exception as e:
                    row["status"]="error";row["error"]=repr(e);row["traceback"]=traceback.format_exc()
                rows.append(row);log.write(json.dumps(row,ensure_ascii=False)+"\n");log.flush()
                print(json.dumps({k:row.get(k) for k in ["family","implementation","case","seed","status"]})+" "+json.dumps({k:row.get(k,{}).get("status") for k in ["ordinary","gradcheck","math_baseline","contract"]}),flush=True)
                del model,params,candidate,x,noise
                gc.collect()
    (outdir/"controlled_summary.json").write_text(json.dumps(summarize(rows),indent=2),encoding="utf-8")
    with (outdir/"controlled.csv").open("w",newline="",encoding="utf-8-sig") as f:
        cols=["family","implementation","case","label","seed","status","ordinary","gradcheck","math_baseline","contract","peak_allocated_bytes"]
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for r in rows:w.writerow({k:r.get(k,{}).get("status") if isinstance(r.get(k),dict) else r.get(k) for k in cols})
    return rows
def summarize(rows):
    summary={"evaluations":len(rows),"distinct_case_names":len({(r["family"],r["case"]) for r in rows}),"note":"Two same-session model implementations with shared candidate objective code; not external independent corpus. Seeds are repeated probes, not independent errors.","methods":{},"case_results":[]}
    for method in ["ordinary","gradcheck","math_baseline","contract"]:
        counts={}
        for label in ["correct","wrong"]:
            rr=[r for r in rows if r["label"]==label]
            counts[label]={s:sum(r.get(method,{}).get("status","error")==s for r in rr) for s in ["pass","fail","inconclusive","error"]}
        summary["methods"][method]=counts
    for family,case in sorted({(r["family"],r["case"]) for r in rows}):
        rr=[r for r in rows if r["family"]==family and r["case"]==case]
        summary["case_results"].append({"family":family,"case":case,"label":rr[0]["label"],"evaluations":len(rr),"statuses":{m:sorted({r.get(m,{}).get("status","error") for r in rr}) for m in ["ordinary","gradcheck","math_baseline","contract"]}})
    return summary
def train(outdir):
    results=[]
    for family in ["vae","ddpm"]:
        torch.manual_seed(20261021);torch.cuda.manual_seed_all(20261021)
        mod=vae if family=="vae" else ddpm;ds=dataset(family)
        # Small fixed pilot subset; no generalization/image quality claim.
        n=min(1024,len(ds));pool=images(ds,list(range(n)),family).cuda()
        model=mod.build_model("a").cuda().train();opt=torch.optim.Adam(model.parameters(),lr=1e-3)
        steps=SPEC["training"]["steps_per_model"];batch=32;times=[];losses=[]
        torch.cuda.reset_peak_memory_stats()
        for step in range(steps):
            idx=torch.randint(n,(batch,),device="cuda");x=pool[idx]
            noise=torch.randn(batch,8,device="cuda") if family=="vae" else torch.randn_like(x)
            t=torch.randint(0,1000,(batch,),device="cuda")
            def one():
                opt.zero_grad(set_to_none=True)
                d=mod.candidate_loss(model,x,noise,"canonical",beta=.7) if family=="vae" else mod.candidate_loss(model,x,noise,t,"canonical")
                d["loss"].backward();opt.step();return float(d["loss"].detach())
            loss,sec=timed(one);times.append(sec);losses.append(loss)
            if step%50==0:print(f"TRAIN {family} {step}/{steps} loss={loss:.6g}",flush=True)
        item={"family":family,"steps":steps,"batch_size":batch,"training_subset_size":n,"seed":20261021,"loss_first20_mean":float(np.mean(losses[:20])),"loss_last20_mean":float(np.mean(losses[-20:])),"step_seconds_median_after20":float(np.median(times[20:])),"wall_kernel_seconds":sum(times),"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"losses":losses,"step_seconds":times,"scope":"short optimization and throughput sanity only, not converged model or quality evidence"}
        results.append(item)
        torch.save({"state_dict":model.state_dict(),"seed":20261021,"steps":steps},outdir/(family+"_pilot.pt"))
        (outdir/"training.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
        del model,opt,pool;gc.collect();torch.cuda.empty_cache()
    return results
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["controlled","train","all"],default="all");p.add_argument("--family",choices=["vae","ddpm"]);p.add_argument("--run-id",default=time.strftime("%Y%m%d_%H%M%S"));args=p.parse_args()
    assert torch.cuda.is_available(),"This pilot requires the authorized local GPU."
    out=ROOT/"results"/args.run_id;out.mkdir(parents=True,exist_ok=False)
    files=list(ROOT.glob("*.py"))+[ROOT/"pilot_preregistration.json",ROOT/"env-spec.json"]
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (out/"run_manifest.json").write_text(json.dumps({"started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"torch":torch.__version__,"gpu":torch.cuda.get_device_name(0),"source_sha256":hashes,"args":vars(args),"status":"running"},indent=2),encoding="utf-8")
    if args.mode in ["controlled","all"]:controlled(out,args.family)
    if args.mode in ["train","all"]:train(out)
    (out/"COMPLETED.json").write_text(json.dumps({"finished_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"scope":"see run_manifest and per-evaluation errors"}),encoding="utf-8")
    print("RUN_FINISHED",out,flush=True)
if __name__=="__main__":main()

