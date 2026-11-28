DOC="scratchpad"

all:
	pdflatex $(DOC)
	bibtex $(DOC)
	pdflatex $(DOC)
	@echo "----------------------------------------"
	@echo "Warnings appearing in log file:"
	@grep -i warn $(DOC).log  | egrep -v 'Token not allowed in a PDF string' | egrep -v 'destination with the same identifier.*{(figure|equation)' | egrep -v 'Package everypage Warning: ' | egrep -v 'Package: infwarerr '

clean:
	rm -rf *.bbl *.dvi *.log *.bak *.aux *.blg *.idx *.ps *.eps *.toc *.out *.snm *.nav *.xml *.bcf *.spl *.synctex.gz *~
