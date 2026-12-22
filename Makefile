PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: check backend frontend
check: backend frontend
	git diff --check HEAD

backend:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m pytest -q

frontend:
	npm --prefix frontend run build
