PY ?= ../.venv/bin/python
.PHONY: install test
install:
	$(PY) -m pip install --only-binary=:all: -r requirements.txt
	$(PY) -m pip install -e . --no-deps
test:
	$(PY) -m pytest -q
