.PHONY: setup demo pipeline test lint app screenshots clean help

PY ?= python

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:           ## install the package with app + dev extras
	$(PY) -m pip install -e ".[app,dev]"

demo:            ## full pipeline on offline demo data (about 4 minutes)
	pm25 run-all --demo

pipeline:        ## full pipeline on data already in data/raw (after `pm25 collect`)
	pm25 run-all

test:            ## unit + end-to-end tests
	$(PY) -m pytest

lint:            ## static checks
	ruff check src tests app scripts
	ruff format --check src tests app scripts

app:             ## interactive dashboard
	streamlit run app/streamlit_app.py

screenshots:     ## refresh README dashboard images (needs: pip install -e ".[docs]" && playwright install chromium)
	streamlit run app/streamlit_app.py --server.port 8599 & sleep 10; python scripts/capture_dashboard.py; kill %1

clean:           ## remove generated data (keeps reports/ and docs/)
	rm -rf data/interim data/processed data/features
