"""CIFAR-10 official organization HF mirror; original archive host was slow."""
import os,pathlib,json,time,hashlib,argparse
ROOT=pathlib.Path(__file__).resolve().parent
os.environ["HF_HOME"]=str(ROOT/"cache/huggingface");os.environ["HF_HUB_DISABLE_XET"]="1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"]="1"
os.environ["TEMP"]=str(ROOT/"tmp");os.environ["TMP"]=str(ROOT/"tmp")
def main():
    p=argparse.ArgumentParser();p.add_argument("--convert",action="store_true");args=p.parse_args()
    inv=ROOT/"results/cifar_mirror.json"
    if not args.convert:
        from huggingface_hub import HfApi,hf_hub_download
        repo="uoft-cs/cifar10";sha=HfApi().dataset_info(repo,token=False).sha
        path=hf_hub_download(repo_id=repo,repo_type="dataset",revision=sha,filename="plain_text/train-00000-of-00001.parquet",cache_dir=str(ROOT/"cache/huggingface/hub"),token=False)
        digest=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
        inv.write_text(json.dumps({"repo":repo,"revision":sha,"path":path,"sha256":digest,"split":"train","reason":"Original CIFAR archive download only ~45KB/s; mirror chosen before evaluating any model."},indent=2),encoding="utf-8")
        print("MIRROR_DOWNLOADED",path,flush=True)
    else:
        import pyarrow.parquet as pq,numpy as np,io
        from PIL import Image
        info=json.loads(inv.read_text());tab=pq.read_table(info["path"])
        subset=tab.slice(0,2048).to_pylist()
        arrays=[np.asarray(Image.open(io.BytesIO(r["img"]["bytes"])).convert("RGB"),dtype=np.uint8) for r in subset]
        np.savez_compressed(ROOT/"data/cifar10_pilot.npz",images=np.stack(arrays),labels=np.array([r["label"] for r in subset]),indices=np.arange(len(subset)))
        info.update({"total_train_rows":len(tab),"pilot_rows":len(subset),"image_shape":list(arrays[0].shape),"pilot_npz":"data/cifar10_pilot.npz"})
        inv.write_text(json.dumps(info,indent=2),encoding="utf-8")
        print("CIFAR_PILOT_READY",json.dumps(info),flush=True)
if __name__=="__main__":main()

