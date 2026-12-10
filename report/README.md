# Machine Learning 2 report

Read [main.pdf](main.pdf). The report documents the EfficientNet-B7 lineage and the existing four-member ITUNE lock. It explains exact code paths and records unknown historical details explicitly.

From the repository root:

```sh
make -C report PYTHON=python3 all
```

The build uses NumPy, Matplotlib, pdfLaTeX, BibTeX and Poppler (`pdfinfo`, `pdftotext`, `pdfimages`). The existing research Python environment already contains the Python dependencies. No model, GPU, checkpoint, download or licensed dataset is needed for this build. TeX and Matplotlib caches stay under ignored `artifacts/report/`. CSV outputs use LF endings; the PDF uses a fixed report-date epoch and omits a path-dependent trailer ID for stable clean-checkout rebuilds.

- `main.tex`, `sections/`, `refs.bib`: report source and references.
- `make_tables.py`: tables, prose numeric macros, and vector PDF charts from `../results/` only.
- `tables/main_values.csv`: full-precision main table, including all CIs.
- `tables/cell_provenance.json`: individual numeric source locators and display formats.
- `tables/build_manifest.json`: aggregate-input and output fingerprints.
- `verify_numbers.py`, `verification.json`: independent numerical/display verification and its result. CIs and retained adjusted p-values are checked against archived artifacts; the report build does not rerun a private-score bootstrap or reconstruct the original correction from omitted tests.
- `make_example.py`, `figures/preprocessing_example.pdf`: one explicitly requested APTOS source-training illustration. It contains a photographic composite; the remaining plots/diagram contain vector graphics only. No external-test image is used. The image remains subject to its dataset terms.

To rebuild the photographic figure, obtain authorized source manifests and run:

```sh
python3 -B report/make_example.py \
  --manifest /private/path/FULLB_train.csv \
  --paper-manifest /private/path/A_manifest_orig.csv
make -C report PYTHON=python3 all
```

Selection intersects APTOS training membership in both manifests. Raw identity/path/hash information stays in ignored `artifacts/report/example_private.json`; public metadata contains no case IDs. The default report build reuses the committed composite.

`results/report_implementation.json` contains report-specific aggregates and code/config facts. It preserves source report/code hashes, recorded training configurations, source snapshot counts, exact existing locks and transform arguments. `results/report_a_restricted_confusion.json` contains aggregate A confusion matrices from the matching FIX2 restricted scores. These exports contain no case-level labels or predictions. The one-time extraction script is retained in the parent research project at `workers_dgx/ML2TEX/prepare_evidence.py`; a normal report rebuild uses only committed aggregate files.

Full grader reproduction remains subject to the initialization, historical command, patient linkage and target-exposure limits stated in the report and [project limitations](../docs/limitations.md).
