"""Private Kaggle job: training stages 3 (DINOv2 qeq TCN) and 4 (CLIP std TCN) on all 32 held-out folds, same code and
settings as the Mac queue (modern/scripts/overnight.sh), using the T4 extraction outputs (jobs A, retry R, B) as
input. Two lanes (one per GPU), folds split as on the Mac. Results -> /kaggle/working/runs."""
import glob, os, shutil, subprocess, sys, time

T0 = time.time()
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    print(f"$ {c}\n{(r.stdout + r.stderr)[-2500:]}", flush=True)

sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv; nproc; free -g | head -2; df -h /kaggle/working | cat")
W, RUNS, EMB = "/kaggle/working/smai", "/kaggle/working/runs", "/kaggle/tmp_emb"
src = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/classical/src", recursive=True)][0]
shutil.copytree(src, W, dirs_exist_ok=True)
sh(f"pip install -q -r {W}/modern/requirements-kaggle.txt 2>&1 | grep -v 'already satisfied' | tail -2")
env = dict(os.environ, PYTHONPATH=f"{W}/classical/src:{W}/modern/src", HF_HOME="/tmp/hf_cache")

# one embedding root: every complete shard of A, R, B (skip half-written *.tmp.npz of the killed A0 process)
n = {}
for f in glob.glob("/kaggle/input/**/out/*/*/*.npz", recursive=True):
    if f.endswith(".tmp.npz"):
        continue
    ev = "/".join(f.split("/")[-3:-1])
    job = [p for p in f.split("/") if p.startswith("smai-t4")][0]
    os.makedirs(f"{EMB}/{ev}", exist_ok=True)
    dst = f"{EMB}/{ev}/{job}_{os.path.basename(f)}"
    if not os.path.exists(dst):
        os.symlink(f, dst)
        js = f[:-4] + ".json"
        os.symlink(js, dst[:-4] + ".json")
    n[ev] = n.get(ev, 0) + 1
print("linked shards:", n, flush=True)

PY = sys.executable
def prep(enc, var):          # build sketch caches once before two lanes read them (no race)
    code = f"""
import modern, pandas as pd
from pathlib import Path
from modern.data import sequences as S
info = pd.read_parquet('{W}/modern/data/clip_info.parquet').set_index('video_id')
for ds in ('fakeparts', 'genvideo'):
    ids = info[(info.dataset == ds) & (info.role == 'main')].index
    e = S.load_embeddings(Path('{EMB}'), '{enc}', '{var}', ids=ids,
        sketch_cache=Path('{W}/modern/data/cache') / ('{enc}'.replace('/', '__') + '_{var}_' + ds + '_sketch.npy'))
    print(ds, len(e), 'clips')
"""
    r = subprocess.run([PY, "-c", code], env=env, capture_output=True, text=True)
    print((r.stdout + r.stderr)[-800:], flush=True)

import pandas as pd
info = pd.read_parquet(f"{W}/modern/data/clip_info.parquet")
FP = sorted(info[(info.dataset == "fakeparts") & (info.label_clip == "fake") & (info.role == "main")].generator_or_method.unique())
GV = sorted(info[(info.dataset == "genvideo") & (info.label_clip == "fake")].generator_or_method.unique())

def lane_cmds(L, extra):
    f, g = FP[L::2], GV[L::2]
    base = [PY, f"{W}/modern/scripts/train_fold.py", "--emb", EMB, "--out", RUNS, "--device", f"cuda:{L}"] + extra
    return [base + ["--dataset", "fakeparts", "--folds", *f], base + ["--dataset", "genvideo", "--folds", *g]]

for name, enc, var in (("tcn_qeq", "facebook/dinov2-small", "qeq"), ("tcn_clip", "openai/clip-vit-base-patch16", "std")):
    t = time.time()
    prep(enc, var)
    extra = ["--head", "tcn", "--variant", var, "--encoder", enc]
    os.makedirs(f"{RUNS}/logs", exist_ok=True)
    procs = []
    for L in (0, 1):
        script = " && ".join(" ".join(f"'{a}'" for a in c) for c in lane_cmds(L, extra))
        procs.append(subprocess.Popen(script, shell=True, env=env, cwd=W,
                                      stdout=open(f"{RUNS}/logs/{name}_lane{L}.log", "w"), stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs):
        time.sleep(300)
        done = len(glob.glob(f"{RUNS}/*/*/{var}/tcn/*/seed0/metrics.json".replace("/*/*/", "/*/" + enc.replace("/", "__") + "/")))
        print(f"{name}: {done}/32 runs done, {(time.time() - t) / 60:.0f} min", flush=True)
    print(name, "return codes", [p.returncode for p in procs], f"{(time.time() - t) / 60:.0f} min", flush=True)
    sh(f"tail -n 4 {RUNS}/logs/{name}_lane*.log")

shutil.rmtree(W, ignore_errors=True)       # code + caches are not outputs
print(f"total {(time.time() - T0) / 60:.0f} min", flush=True)
