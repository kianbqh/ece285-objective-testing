"""Four fixed local coder requests. Generation only; never executes outputs."""
import os,pathlib,json,time
ROOT=pathlib.Path(__file__).resolve().parent
os.environ["HF_HOME"]=str(ROOT/"cache/huggingface");os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TEMP"]=str(ROOT/"tmp");os.environ["TMP"]=str(ROOT/"tmp")
os.environ["OMP_NUM_THREADS"]="4";os.environ["MKL_NUM_THREADS"]="4"
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
TASKS=[
{"id":"C001","family":"vae","seed":101,"spec":"Implement loss_fn(logits, x, mu, logvar, beta). logits and x have shape [B,1,H,W], mu and logvar shape [B,D]. Return a scalar: average over samples of (sum over pixels of Bernoulli reconstruction negative log likelihood from logits + beta times sum over latent dimensions of KL[N(mu,diag(exp(logvar))) || N(0,I)]). beta is a Python scalar. Do not change the relative weighting. Preserve gradients. Use numerically stable PyTorch operations."},
{"id":"C002","family":"vae","seed":102,"spec":"Complete this training loss function: def loss_fn(logits, x, mu, logvar, beta): ... . Input image logits/x [B,1,H,W]; mu/logvar [B,D]. The objective is beta-VAE with analytic diagonal-Gaussian KL to standard normal. Reconstruction is a SUM of BCE-with-logits over image pixels per sample. KL is a SUM over latent dimensions per sample. Only KL is multiplied by beta. Finally take the arithmetic mean over the B samples. B can be odd or 1. Equivalent all-element sum divided by B is allowed. Keep autograd intact."},
{"id":"C003","family":"ddpm","seed":103,"weighted":True,"spec":"Implement def loss_fn(pred, noise, t): for epsilon-prediction diffusion. pred and noise have shape [B,3,H,W]; t is int64 [B] in 0..999. For each example calculate mean squared error over channels and spatial dimensions. Set its weight to 0.5 + t/999. Return the batch arithmetic mean of weight times per-example MSE. Do NOT divide by sum of weights. Use floating-point timestep weights and preserve gradients."},
{"id":"C004","family":"ddpm","seed":104,"weighted":False,"spec":"Complete def loss_fn(pred, noise, t): for a DDPM training objective. pred and noise are [B,3,H,W]; t is an integer vector [B]. The target is the provided noise, not a transformed image. Return scalar MSE: first mean over all channels/pixels separately for each example, then mean over batch. No additional timestep weighting. Preserve gradients. B,H,W may vary."}
]
def main():
    out=ROOT/"results/coder_pilot";out.mkdir(parents=True,exist_ok=False)
    inv=json.loads((ROOT/"results/model_inventory.json").read_text())
    settings={"model":inv["repo"],"revision":inv["revision"],"max_new_tokens":1000,"temperature":.4,"top_p":.95,"repair_rounds":0,"scope":"Four target-function generation requests; not full training-code or frontier-agent benchmark"}
    (out/"locked_tasks.json").write_text(json.dumps({"settings":settings,"tasks":TASKS},indent=2),encoding="utf-8")
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(inv["snapshot_path"],local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(inv["snapshot_path"],local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16,attn_implementation="sdpa").cuda().eval()
    for task in TASKS:
        prompt=[{"role":"system","content":"You are a Python machine learning engineer. Return only Python source in one python code block defining the requested loss_fn and necessary torch imports. No file access, network access, examples, tests, package installation, or training loop."},{"role":"user","content":task["spec"]}]
        (out/(task["id"]+"_request.json")).write_text(json.dumps({"task":task,"messages":prompt,"settings":settings},indent=2),encoding="utf-8")
        torch.manual_seed(task["seed"]);torch.cuda.manual_seed_all(task["seed"])
        text=tok.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True)
        inputs=tok(text,return_tensors="pt").to("cuda")
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        with torch.inference_mode():
            ids=model.generate(**inputs,max_new_tokens=1000,do_sample=True,temperature=.4,top_p=.95,pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize();secs=time.perf_counter()-start
        generated=ids[0,inputs["input_ids"].shape[1]:]
        response=tok.decode(generated,skip_special_tokens=True)
        record={"task_id":task["id"],"response":response,"input_tokens":inputs["input_ids"].shape[1],"output_tokens":generated.numel(),"seconds":secs,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"ended_with_eos":int(generated[-1])==tok.eos_token_id}
        (out/(task["id"]+"_response.json")).write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding="utf-8")
        (out/(task["id"]+"_response.txt")).write_text(response,encoding="utf-8")
        print("CODER_RESPONSE",task["id"],generated.numel(),f"{secs:.2f}s",flush=True)
    (out/"GENERATION_COMPLETED.json").write_text(json.dumps({"requests":4,"scope":settings["scope"]}),encoding="utf-8")
if __name__=="__main__":main()

