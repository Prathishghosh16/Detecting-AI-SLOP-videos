PY ?= ../.venv/bin/python

.PHONY: venv install test test-slow manifest dryrun

venv:
	cd .. && python3.13 -m venv .venv

install:
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install --only-binary=:all: -r requirements.txt
	$(PY) -m pip install -e . --no-deps

test:
	$(PY) -m pytest -q

test-slow:
	D3_SLOW=1 $(PY) -m pytest -q

manifest:
	$(PY) scripts/build_manifest.py

dryrun:
	$(PY) scripts/run_shard.py --shard 0 --num-shards 1 --ids-file data/dryrun_ids.txt --out results/dryrun/features
