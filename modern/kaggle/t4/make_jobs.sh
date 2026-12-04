#!/usr/bin/env bash
# Generate the kernel folders t4a/ and t4b/ (private, GPU, internet, code dataset) from t4_job.py.tmpl.
set -euo pipefail
cd "$(dirname "$0")"
for J in A B R; do
  j=$(echo $J | tr A-Z a-z); mkdir -p t4$j
  sed "s/__JOB__/$J/g" t4_job.py.tmpl > t4$j/t4_job.py
  cat > t4$j/kernel-metadata.json <<JSON
{"id": "prathishghosh/smai-t4$j", "title": "smai-t4$j", "code_file": "t4_job.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["prathishghosh/smai-code"], "competition_sources": [], "kernel_sources": []}
JSON
done
