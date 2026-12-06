.PHONY: all clean

all: main.pdf

main.pdf: main.tex references.bib sections/*.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

# Schematic half of the main figure (TikZ). Writes the PDF and a 300 dpi preview.
figures/fig_main_left.pdf: figures/fig_main_left.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error -cd $<
	latexmk -c -cd $<
	pdftoppm -r 300 -png -singlefile $@ $(basename $@)

clean:
	latexmk -C
	rm -f main.bbl main.blg mainNotes.bib
