export TEXINPUTS := .:$(abspath ..):$(TEXINPUTS):
export BIBINPUTS := .:$(abspath ..):$(BIBINPUTS):
export BSTINPUTS := .:$(abspath ..):$(BSTINPUTS):

.PHONY: all
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build nodes.tex
	cp build/nodes.pdf nodes.pdf
