.PHONY: all images test hooks

PYTHON := $(shell command -v python3 || echo .venv/bin/python)

all: images test

images:
	$(PYTHON) attractor.py

test:
	demos/dbparts.py
	demos/proofs.py
	demos/heredoc.py

hooks:
	cp hooks/pre-commit .git/hooks/pre-commit
	chmod +x .git/hooks/pre-commit
