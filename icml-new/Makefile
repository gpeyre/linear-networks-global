PYTHON ?= python3

.PHONY: all figure
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build paper.tex
	cp build/paper.pdf paper.pdf

figure:
	$(PYTHON) numerics/half_turn.py
