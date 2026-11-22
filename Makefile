PYTHON ?= python

.PHONY: test draft-assets reproduce

test:
	$(PYTHON) -m pytest -q

draft-assets:
	$(PYTHON) scripts/make_paper_assets.py

reproduce:
	$(PYTHON) scripts/make_paper_assets.py --final
