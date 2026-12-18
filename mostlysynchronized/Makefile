DOC="mostlysynchronized"

# The target "all" is faster, but only intended to be used when you
# have earlier run target "fromscratch", and have only updated the
# .tex file but not the .bib file.

all:
	pdflatex $(DOC)
	@-../tools/filter-warnings.sh $(DOC).log > $(DOC).filteredlog3
	@echo "----------------------------------------"
	@echo "Warnings appearing in log file:"
	@cat $(DOC).filteredlog3

# Starting from only the LaTeX and .bib source files, it takes 3
# pdflatex runs to resolve all citations, with no warnings about
# undefined citations in the log file.

fromscratch:
	pdflatex $(DOC)
	@-../tools/filter-warnings.sh $(DOC).log > $(DOC).filteredlog1
	bibtex $(DOC)
	pdflatex $(DOC)
	@-../tools/filter-warnings.sh $(DOC).log > $(DOC).filteredlog2
	pdflatex $(DOC)
	@-../tools/filter-warnings.sh $(DOC).log > $(DOC).filteredlog3
	@echo "----------------------------------------"
	@echo "Warnings appearing in log file:"
	@cat $(DOC).filteredlog3

clean:
	rm -rf __pycache__ *.pdf *.bbl *.dvi *.log *.bak *.aux *.blg *.idx *.ps *.eps *.toc *.out *.snm *.nav *.xml *.bcf *.spl *.synctex.gz *.filteredlog* *~
