DOC="scratchpad"

all:
	pdflatex $(DOC)
	bibtex $(DOC)
	pdflatex $(DOC)
	@echo "----------------------------------------"
	@echo "Warnings appearing in log file:"
	@-./filter-warnings.sh $(DOC).log

clean:
	rm -rf *.bbl *.dvi *.log *.bak *.aux *.blg *.idx *.ps *.eps *.toc *.out *.snm *.nav *.xml *.bcf *.spl *.synctex.gz *~
