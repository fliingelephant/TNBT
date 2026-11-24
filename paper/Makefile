.PHONY: all clean

all: main.pdf

main.pdf: main.tex references.bib sections/*.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C
	rm -f main.bbl main.blg mainNotes.bib
