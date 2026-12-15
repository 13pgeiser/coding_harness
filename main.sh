#!/bin/bash
set -euo pipefail

# Treat the venv as ready only if its Python interpreter exists and runs.
if [ ! -x ./venv/bin/python ]; then
	rm -rf venv
	python3 -m venv venv
	./venv/bin/pip install -r requirements.txt
fi

./venv/bin/python main.py $@
