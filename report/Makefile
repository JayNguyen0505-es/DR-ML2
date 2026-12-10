PYTHON ?= python3
export SOURCE_DATE_EPOCH := 1796860800
export FORCE_SOURCE_DATE := 1
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export NO_ALBUMENTATIONS_UPDATE := 1
export MPLCONFIGDIR := $(CURDIR)/../artifacts/report/mpl
export TEXMFVAR := $(CURDIR)/../artifacts/report/texmf-var
export TEXMFCONFIG := $(CURDIR)/../artifacts/report/texmf-config
export XDG_CACHE_HOME := $(CURDIR)/../artifacts/report/xdg-cache
export TMPDIR := $(CURDIR)/../artifacts/report/tmp
export BIBINPUTS := $(CURDIR):
export BSTINPUTS := $(CURDIR):
BUILD := ../artifacts/report/latex

.PHONY: all tables pdf verify clean
all: tables pdf verify

tables:
	@mkdir -p $(TMPDIR) $(MPLCONFIGDIR) $(TEXMFVAR) $(TEXMFCONFIG) $(BUILD)
	$(PYTHON) -B make_tables.py

pdf:
	@mkdir -p $(TMPDIR) $(TEXMFVAR) $(TEXMFCONFIG) $(BUILD)
	@pdflatex -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) main.tex > $(BUILD)/pass1.log 2>&1 || { tail -25 $(BUILD)/pass1.log; exit 1; }
	@cd $(BUILD) && bibtex main > bibtex.log 2>&1 || { cat bibtex.log; exit 1; }
	@pdflatex -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) main.tex > $(BUILD)/pass2.log 2>&1 || { tail -25 $(BUILD)/pass2.log; exit 1; }
	@pdflatex -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) main.tex > $(BUILD)/pass3.log 2>&1 || { tail -25 $(BUILD)/pass3.log; exit 1; }
	@! rg 'undefined|Overfull \\[hv]box|multiply defined' $(BUILD)/main.log
	@cp $(BUILD)/main.pdf main.pdf
	@pdfinfo main.pdf | rg 'Pages:|Page size:|File size:'

verify:
	$(PYTHON) -B verify_numbers.py

clean:
	rm -f $(BUILD)/main.aux $(BUILD)/main.bbl $(BUILD)/main.blg $(BUILD)/main.log $(BUILD)/main.out $(BUILD)/main.toc
