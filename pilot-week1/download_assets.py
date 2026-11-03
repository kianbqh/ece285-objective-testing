import os, pathlib, json, time, argparse
ROOT=pathlib.Path(__file__).resolve().parent
for k,v in {"TEMP":"tmp","TMP":"tmp","HF_HOME":"cache/huggingface","HF_XET_CACHE":"cache/huggingface/xet","TORCH_HOME":"cache/torch","PIP_CACHE_DIR":"cache/pip"}.items():
    p=ROOT/v;p.mkdir(parents=True,exist_ok=True);os.environ[k]=str(p)
os.environ["HF_HUB_DISABLE_XET"]="1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"]="1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"]="60"
os.environ["HF_HUB_ETAG_TIMEOUT"]="30"
def main():
    parser=argparse.ArgumentParser();parser.add_argument("kind",choices=["data","model"]);args=parser.parse_args()
    (ROOT/"results").mkdir(exist_ok=True)
    start=time.perf_counter()
    if args.kind=="data":
        import torchvision
        from torchvision.datasets import MNIST,CIFAR10
        from torchvision.transforms import ToTensor
        mn=MNIST(str(ROOT/"data"),train=True,download=True,transform=ToTensor())
        ci=CIFAR10(str(ROOT/"data"),train=True,download=True,transform=ToTensor())
        info={"mnist_count":len(mn),"cifar10_count":len(ci),"torchvision":torchvision.__version__,"source":"torchvision official dataset loaders; built-in checksum validation","seconds":time.perf_counter()-start}
        (ROOT/"results/data_inventory.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        print(json.dumps(info),flush=True)
    else:
        from huggingface_hub import HfApi,snapshot_download
        repo="Qwen/Qwen2.5-Coder-1.5B-Instruct"
        sha=HfApi().model_info(repo,token=False).sha
        print("MODEL_REVISION",sha,flush=True)
        path=snapshot_download(repo_id=repo,revision=sha,token=False,cache_dir=str(ROOT/"cache/huggingface/hub"),allow_patterns=["*.json","*.safetensors","*.txt","*.model","LICENSE","README.md"],max_workers=2)
        info={"repo":repo,"revision":sha,"snapshot_path":path,"seconds":time.perf_counter()-start}
        (ROOT/"results/model_inventory.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        print(json.dumps(info),flush=True)
if __name__=="__main__":main()

