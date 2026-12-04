"""T4 extraction job A (private Kaggle kernel). 3,300 manifest videos -> DINOv2 + CLIP x std + qeq shards.
Two run_embed processes, one per T4 GPU, each on half of the job's ids. Outputs in /kaggle/working/out."""
import glob, os, shutil, subprocess, sys, time

JOB = "A"
T0 = time.time()
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    print(f"$ {c}\n{(r.stdout + r.stderr)[-2000:]}", flush=True)

sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv; nproc; free -g | head -2; df -h /kaggle/working | cat")
W, OUT = "/kaggle/working/smai", "/kaggle/working/out"
src = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/classical/src", recursive=True)][0]
shutil.copytree(src, W, dirs_exist_ok=True)
sh(f"pip install -q -r {W}/modern/requirements-kaggle.txt 2>&1 | grep -v 'already satisfied' | tail -3")
env = dict(os.environ, PYTHONPATH=f"{W}/classical/src:{W}/modern/src", HF_HOME="/tmp/hf_cache",
           HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
try:                                             # T4-a: token if the secret is delivered, else anonymous
    from kaggle_secrets import UserSecretsClient
    env["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN"); print("HF token: yes", flush=True)
except Exception:
    print("HF token: no (anonymous downloads)", flush=True)

ids = open(f"{W}/modern/results/t4/ids_{JOB}.txt").read().split()
os.makedirs(OUT, exist_ok=True)
def launch(g, attempt):
    f = f"/kaggle/working/ids_{JOB}{g}.txt"
    open(f, "w").write("\n".join(ids[g::2]))
    log = open(f"{OUT}/stdout_{JOB}{g}_try{attempt}.log", "w")
    # 4 download workers, 100-video shards: less RAM per process and less lost if a process dies (job A: A0 was
    # SIGKILLed at 975/1650 with 8 workers / 200-video shards). run_embed resumes from the shards already written.
    return subprocess.Popen([sys.executable, f"{W}/modern/scripts/run_embed.py", "--ids-file", f, "--out", OUT,
                             "--encoders", "facebook/dinov2-small", "openai/clip-vit-base-patch16",
                             "--device", f"cuda:{g}", "--workers", "4", "--tag", f"{JOB}{g}t{attempt}", "--shard-size", "100"],
                            env=env, stdout=log, stderr=subprocess.STDOUT)

procs, tries = {g: launch(g, 0) for g in (0, 1)}, {0: 0, 1: 0}
while procs:
    time.sleep(120)
    for g, p in list(procs.items()):
        if p.poll() is None:
            continue
        print(f"process {g} exited with {p.returncode} (try {tries[g]})", flush=True)
        if p.returncode != 0 and tries[g] < 3:                  # killed / crashed -> resume
            tries[g] += 1
            procs[g] = launch(g, tries[g])
        else:
            del procs[g]
    sh(f"tail -qn 1 {OUT}/run_embed_{JOB}*.log; df -h /kaggle/working | tail -1; free -g | sed -n 2p")
sh(f"tail -n 3 {OUT}/run_embed_{JOB}0.log {OUT}/run_embed_{JOB}1.log; wc -l {OUT}/failures.jsonl; du -sh {OUT}/*/*")
shutil.rmtree(W, ignore_errors=True)
for d in glob.glob(f"{OUT}/_scratch_*"):
    shutil.rmtree(d, ignore_errors=True)
print(f"total {time.time() - T0:.0f}s", flush=True)
