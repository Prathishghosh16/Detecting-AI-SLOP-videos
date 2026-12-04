"""CPU-only check: is the HF_TOKEN Kaggle Secret delivered to this kernel, and is it valid? Never prints the value."""
import os, traceback
print("run type:", os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
print("secrets credential env present:", "KAGGLE_USER_SECRETS_TOKEN" in os.environ)
try:
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("HF_TOKEN")
    print("secret delivered: yes; length", len(tok), "; starts with hf_:", tok.startswith("hf_"))
    try:
        from huggingface_hub import whoami
        whoami(token=tok); print("Hugging Face accepts it: yes")
    except Exception as e:
        print("Hugging Face accepts it: no", type(e).__name__)
except Exception as e:
    print("secret delivered: no ->", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
