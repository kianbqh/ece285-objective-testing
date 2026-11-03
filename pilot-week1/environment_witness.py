"""Small seeded CUDA kernel and backward witness; not a benchmark result."""
import os, json, platform, hashlib, time, pathlib, importlib.metadata as md
ROOT=pathlib.Path(__file__).resolve().parent
for k,v in {"TEMP":"tmp","TMP":"tmp","HF_HOME":"cache/huggingface","TORCH_HOME":"cache/torch","PIP_CACHE_DIR":"cache/pip"}.items():
    p=ROOT/v;p.mkdir(parents=True,exist_ok=True);os.environ[k]=str(p)
os.environ["OMP_NUM_THREADS"]="4";os.environ["MKL_NUM_THREADS"]="4"
import torch
torch.set_num_threads(4)
assert torch.cuda.is_available(), "CUDA unavailable"
torch.manual_seed(20261021)
model=torch.nn.Sequential(torch.nn.Linear(8,16),torch.nn.SiLU(),torch.nn.Linear(16,2)).cuda()
x=torch.randn(4,8,device="cuda")
loss=model(x).square().mean()
loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
torch.cuda.synchronize()
spec=json.loads((ROOT/"env-spec.json").read_text(encoding="utf-8"))
info={"time_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"python":platform.python_version(),"torch":torch.__version__,"cuda_runtime":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),"gpu_total_bytes":torch.cuda.get_device_properties(0).total_memory,"loss":loss.item(),"finite_backward":True,"kernel_witness":"CUDA_WITNESS_OK","spec_sha256":hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(",",":")).encode()).hexdigest(),"packages":{n:md.version(n) for n in ["torch","torchvision","numpy","transformers","huggingface-hub","safetensors","psutil","pyarrow"]}}
(ROOT/"results").mkdir(exist_ok=True)
(ROOT/"results/environment.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
print("CUDA_WITNESS_OK",json.dumps(info),flush=True)

