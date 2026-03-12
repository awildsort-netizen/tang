.PHONY: all images test hooks

all: images test

images:
	python attractor.py

test:
	demos/dbparts.py
	demos/proofs.py
	demos/heredoc.py

hooks:
	cp hooks/pre-commit .git/hooks/pre-commit
	chmod +x .git/hooks/pre-commit
