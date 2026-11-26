PYTHON ?= python
RELEASE ?= release
REPRODUCED ?= reproduced
MISSING_FLAG := $(if $(wildcard $(RELEASE)/missing_blocks.json),--quota-exhausted)
export PYTHONPATH := src

.PHONY: test draft-assets reproduce

test:
	$(PYTHON) -m pytest -q

draft-assets:
	$(PYTHON) scripts/make_paper_assets.py

reproduce:
	$(PYTHON) scripts/run_analysis.py --raw "$(RELEASE)/parsed-results" --quality-reviews "$(RELEASE)/quality-reviews.json" --out "$(REPRODUCED)/processed" $(MISSING_FLAG)
	$(PYTHON) scripts/make_paper_assets.py --final --processed "$(REPRODUCED)/processed" --out "$(REPRODUCED)/paper" --parity-audit "$(RELEASE)/calibration/parity.json" --audit "$(RELEASE)/calibration/audit-v13.json" --coverage "$(RELEASE)/calibration/interval-coverage-v13.jsonl"
