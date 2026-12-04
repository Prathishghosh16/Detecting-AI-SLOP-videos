"""Kaggle smoke test (private): hardware/versions, install pins, 4-clip extraction (2 FakeParts + 2 GenVideo,
both encoders, std+qeq) for Mac-vs-Kaggle parity, encoder throughput. Outputs in /kaggle/working/out."""
import glob, json, os, shutil, subprocess, sys, tarfile, time

T0 = time.time()
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    print(f"$ {c}\n{(r.stdout + r.stderr)[-2500:]}", flush=True)

sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("nproc; free -g | head -2; df -h /kaggle/working /tmp | cat; python --version")
W, OUT = "/kaggle/working/smai", "/kaggle/working/out"
sh("find /kaggle/input -maxdepth 4 | head -40")
tb = glob.glob("/kaggle/input/**/code.tar.gz", recursive=True)
if tb:                                           # archive kept as-is
    tarfile.open(tb[0]).extractall(W)
else:                                            # Kaggle unpacked it: copy the tree that holds classical/ + modern/
    src = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/classical/src", recursive=True)][0]
    shutil.copytree(src, W, dirs_exist_ok=True)
sh(f"pip install -q -r {W}/modern/requirements-kaggle.txt 2>&1 | grep -v 'already satisfied' | tail -5")

hf_ok = False
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    hf_ok = True
except Exception as e:
    print("HF_TOKEN secret NOT available (tick it under Add-ons -> Secrets):", type(e).__name__, flush=True)

env = dict(os.environ, PYTHONPATH=f"{W}/classical/src:{W}/modern/src")
ids = open(f"{W}/modern/results/t3/dryrun_ids.txt").read().split()
pick = [i for i in ids if i.startswith("genvideo/")][:2] + ([i for i in ids if i.startswith("fakeparts/")][:2] if hf_ok else [])
open("/kaggle/working/ids.txt", "w").write("\n".join(pick))
t = time.time()
r = subprocess.run([sys.executable, f"{W}/modern/scripts/run_embed.py", "--ids-file", "/kaggle/working/ids.txt",
                    "--out", OUT, "--encoders", "facebook/dinov2-small", "openai/clip-vit-base-patch16",
                    "--device", "cuda", "--workers", "4", "--tag", "smoke"], env=env, capture_output=True, text=True)
print((r.stdout + r.stderr)[-4000:], f"\nextraction rc={r.returncode} {time.time() - t:.1f}s", flush=True)

bench = r'''
import modern, time, numpy as np, torch, json, transformers, av
from modern.embed.encoders import FrozenEncoder
from modern.embed.extract import embed_frames
x = np.random.default_rng(0).integers(0, 256, (512, 224, 224, 3), dtype=np.uint8)
res = {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__, "av": av.__version__,
       "gpu": torch.cuda.get_device_name(0)}
for m in ("facebook/dinov2-small", "openai/clip-vit-base-patch16"):
    e = FrozenEncoder(m, "cuda"); embed_frames(e, x[:64], 4, 64); torch.cuda.synchronize()
    t = time.time(); embed_frames(e, x, 4, 128); torch.cuda.synchronize()
    res[m] = round(512 / (time.time() - t), 1)
print("BENCH", json.dumps(res))
'''
r = subprocess.run([sys.executable, "-c", bench], env=env, capture_output=True, text=True)
print((r.stdout + r.stderr)[-2000:], flush=True)
open(f"{OUT}/bench.txt", "w").write(r.stdout)

# parity diagnosis: raw decoded frames + 224 inputs of one clip, and encoder outputs on a fixed synthetic input
diag = r'''
import modern, sys, tempfile, numpy as np
from pathlib import Path
import pandas as pd
from classical.config import load_config
from classical.data.download import GenVideoZip
from classical.features.decode import sample_clip
from modern.embed import extract as X
from modern.embed.encoders import FrozenEncoder
c = load_config(); s = c["sampling"]; vid = sys.argv[1]; out = sys.argv[2]
m = pd.read_parquet(modern.PROJECT_ROOT.parent / "classical/data/manifest.parquet").set_index("video_id").loc[vid]
kw = dict(f_star=s["f_star"]["genvideo"], max_seconds=s["max_seconds"], seed=c["seed"], crop_align=s["crop_align"])
with tempfile.TemporaryDirectory() as d:
    p = GenVideoZip(c["datasets"]["genvideo"]["url"]).fetch(m.source_file, d)
    cl = sample_clip(str(p), vid, extra_view=X.views224, **kw)
    rw = sample_clip(str(p), vid, extra_view=lambda f: f.copy(), **kw)
assert np.array_equal(cl.t, rw.t)
x = np.random.default_rng(0).integers(0, 256, (8, 224, 224, 3), dtype=np.uint8)
res = {"raw": rw.extra, "views": cl.extra, "t": cl.t}
for mid in ("facebook/dinov2-small", "openai/clip-vit-base-patch16"):
    e = FrozenEncoder(mid, "cuda")
    tok = e.tokens(x).numpy()
    res[mid.split("/")[1] + "_synthetic_tokens"] = tok
np.savez_compressed(out, **res)
print("DIAG saved", {k: v.shape for k, v in res.items()})
'''
r = subprocess.run([sys.executable, "-c", diag, pick[0], f"{OUT}/diag.npz"], env=env, capture_output=True, text=True)
print((r.stdout + r.stderr)[-1500:], flush=True)
shutil.rmtree(W, ignore_errors=True)            # code + 1.2 GB HF cache are not kept as outputs
print(f"total {time.time() - T0:.0f}s; hf_token={'yes' if hf_ok else 'no'}", flush=True)
