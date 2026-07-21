.PHONY: papers paper-ja paper-en clean-papers

LATEXMK := latexmk
LATEX_FLAGS := -lualatex -interaction=nonstopmode -halt-on-error -file-line-error
PDF_OUTPUT := output/pdf
PDF_TMP := tmp/pdfs

papers: paper-ja paper-en

paper-ja:
	mkdir -p $(PDF_TMP)/ja $(PDF_OUTPUT)
	$(LATEXMK) $(LATEX_FLAGS) -outdir=$(PDF_TMP)/ja research/dark_invariance_ja.tex
	cp $(PDF_TMP)/ja/dark_invariance_ja.pdf $(PDF_OUTPUT)/dark_invariance_ja.pdf

paper-en:
	mkdir -p $(PDF_TMP)/en $(PDF_OUTPUT)
	$(LATEXMK) $(LATEX_FLAGS) -outdir=$(PDF_TMP)/en research/dark_invariance_en.tex
	cp $(PDF_TMP)/en/dark_invariance_en.pdf $(PDF_OUTPUT)/dark_invariance_en.pdf

clean-papers:
	latexmk -C -outdir=$(PDF_TMP)/ja research/dark_invariance_ja.tex || true
	latexmk -C -outdir=$(PDF_TMP)/en research/dark_invariance_en.tex || true
