.PHONY: all figures pdf clean

all: figures pdf

figures:
	python3 scripts/generate_figures.py

pdf: runl_paper.tex references.bib figures
	pdflatex -interaction=nonstopmode -halt-on-error runl_paper.tex
	bibtex runl_paper
	pdflatex -interaction=nonstopmode -halt-on-error runl_paper.tex
	pdflatex -interaction=nonstopmode -halt-on-error runl_paper.tex
	pdflatex -interaction=nonstopmode -halt-on-error runl_paper.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk *.synctex.gz
