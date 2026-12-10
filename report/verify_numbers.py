#!/usr/bin/env python3
"""Independent aggregate/source/display checks for the course report.

This script never imports the renderer or a network, and performs no model
inference. Archived CIs/p-values are checked against their recorded artifacts;
count-derived metrics are independently recomputed from confusion matrices.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FAILURES = []
CHECKS = 0


def check(condition, label):
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(label)


def close(a, b, label, tol=1e-11):
    check(
        a is not None
        and b is not None
        and math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol),
        label,
    )


def read(rel):
    return json.loads((REPO / rel).read_text())


def csvrows(rel):
    with (REPO / rel).open() as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def display(v, style):
    if v is None:
        return "not recorded"
    patterns = {
        "int": lambda x: str(int(x)),
        "s4": lambda x: format(float(x), "+.4f"),
        "p1": lambda x: format(100 * float(x), ".1f"),
        "f5": lambda x: format(float(x), ".5f"),
        "g": lambda x: format(float(x), "g"),
        "sci": lambda x: format(float(x), ".3g"),
    }
    return patterns.get(style, lambda x: format(float(x), ".4f"))(v)


def source_value(ref):
    if "pointer" in ref:
        x = read(ref["file"])
        for key in ref["pointer"]:
            x = x[key]
        return x
    matches = [
        x for x in csvrows(ref["file"]) if all(x[k] == v for k, v in ref["selector"].items())
    ]
    check(len(matches) == 1, "Unique CSV source: " + str(ref))
    return float(matches[0][ref["field"]])


def from_confusion(cm):
    a = np.asarray(cm, dtype=float)
    n = a.sum()
    truth = a.sum(axis=1)
    pred = a.sum(axis=0)
    weights = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2
    observed = (weights * a).sum() / n
    expected = (weights * np.outer(truth, pred)).sum() / n**2
    return {
        "n": n,
        "accuracy": np.trace(a) / n,
        "qwk": 1 - observed / expected,
        "mild": a[1, 1] / truth[1],
        "referable_sensitivity": a[2:, 2:].sum() / truth[2:].sum(),
        "referable_specificity": a[:2, :2].sum() / truth[:2].sum(),
        "recall": np.diag(a) / truth,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    ledger = json.loads((HERE / "tables/cell_provenance.json").read_text())
    for i, c in enumerate(ledger):
        try:
            value = source_value(c["reference"])
            if value is None:
                check(c["value"] is None, f"Cell {i} null")
            else:
                close(value, c["value"], f"Cell {i} source value", tol=0)
            check(display(value, c["style"]) == c["display"], f"Cell {i} display")
        except (KeyError, IndexError, ValueError) as e:
            check(False, f"Cell {i}: {e}")
    macros = {x["macro"]: x["display"] for x in ledger if x["macro"]}
    macrotext = (HERE / "tables/numbers.tex").read_text()
    for key, val in macros.items():
        check(r"\csname num" + key + r"\endcsname{" + val + "}" in macrotext, "Macro " + key)
    for p in [HERE / "main.tex", *(HERE / "sections").glob("*.tex")]:
        for name in re.findall(r"\\nval\{([^}]+)\}", p.read_text()):
            check(name in macros, "Undefined prose number " + name)
    # Independently choose each model's canonical aggregate source.
    locked = read("results/itune_locked.json")
    ext = read("results/ext_primary_historical.json")
    fix = csvrows("results/legacy_corrected_metrics.csv")
    acm = read("results/report_a_restricted_confusion.json")
    lookup = {
        "MImg": ("messidor/published/full/images", "Messidor-2 images"),
        "MExam": ("messidor/published/full/complete_exams", "Messidor-2 exams"),
        "DDR": ("ddr/published/common_restricted/images", "DDR test"),
        "IDRiD": ("idrid/published/common_restricted/images", "IDRiD test"),
    }
    metricnames = {
        "accuracy": "Accuracy",
        "qwk": "QWK",
        "mild": "Mild recall",
        "any_auc": "Any-DR AUC",
        "referable_auc": "Ref. AUC",
        "referable_sensitivity": "Ref. sens.",
        "referable_specificity": "Ref. spec.",
    }
    mainrows = csvrows("report/tables/main_values.csv")
    figures = json.loads((HERE / "tables/figure_values.json").read_text())
    check(len(mainrows) == 20, "Twenty main model/cohort rows")
    check(len({(r["panel"], r["model"]) for r in mainrows}) == 20, "Unique main rows")
    for row in mainrows:
        panel = row["panel"]
        model = row["model"]
        key, ep = lookup[panel]
        if model == "A" and panel in ["MImg", "MExam"]:
            m = ext["panels"][ep]["models"]["A"]
            n = ext["panels"][ep]["n"]
            cm = m["confusion"]
            point = {k: m["metrics"][v]["point"] for k, v in metricnames.items()}
            ci = {k: m["metrics"][v]["ci"] for k, v in metricnames.items()}
        elif model == "A":
            f = next(
                x
                for x in fix
                if x["panel"] == panel.lower()
                and x["reference"] == "published"
                and x["exclusion_mode"] == "confirmed_plus_ambiguous"
                and x["model"] == "A"
            )
            n = int(f["n"])
            cm = acm[panel.lower()]["confusion"]
            point = {k: float(f[v]) for k, v in metricnames.items()}
            ci = {k: [float(f[v + "_lo"]), float(f[v + "_hi"])] for k, v in metricnames.items()}
        else:
            m = locked["panels"][key]["B7" if model == "B7-512" else model]
            n = m["n"]
            cm = m["confusion"]
            point = {k: m[k] if k != "mild" else m["recall"][1] for k in metricnames}
            ci = {k: m["intervals"][v] for k, v in metricnames.items()}
        prefix = panel + "/" + model
        close(int(row["n"]), n, prefix + " N")
        calc = from_confusion(cm)
        close(calc["n"], n, prefix + " confusion total")
        for k, val in point.items():
            close(float(row[k]), val, prefix + " CSV " + k)
            if k in calc:
                close(calc[k], val, prefix + " recomputed " + k)
            for i, b in enumerate(["lo", "hi"]):
                close(float(row[k + "_" + b]), ci[k][i], prefix + " CI " + k + b)
            check(ci[k][0] <= val + 1e-12 <= ci[k][1] + 1e-12, prefix + " CI contains point " + k)
        plot = next(x for x in figures if x["panel"] == panel and x["model"] == model)
        check(plot["confusion"] == cm, prefix + " plot confusion")
        for k, val in point.items():
            close(plot[k], val, prefix + " plot " + k)
        for k, val in enumerate(calc["recall"]):
            close(plot["recall"][k], val, prefix + " plot recall " + str(k))
        # Check the actual rendered numeric rows, independent of renderer code.
        for filename, keys in [
            ("main_grading.tex", ["accuracy", "qwk", "mild"]),
            (
                "main_screening.tex",
                ["any_auc", "referable_auc", "referable_sensitivity", "referable_specificity"],
            ),
        ]:
            text = (HERE / "tables" / filename).read_text()
            start = text.index("\\textbf{" + plot["cohort"] + "}")
            end = text.find("\\addlinespace", start)
            block = text[start:end]
            vals = []
            for k in keys:
                st = (
                    "p1"
                    if k in ["accuracy", "mild", "referable_sensitivity", "referable_specificity"]
                    else "f4"
                )
                vals.append(
                    display(point[k], st)
                    + " ["
                    + display(ci[k][0], st)
                    + ", "
                    + display(ci[k][1], st)
                    + "]"
                )
            expected = " & ".join([model, *vals]) + r" \\"
            check(expected in block, prefix + " actual TeX " + filename)
    # Cohort class counts are shared, not model dependent.
    for panel in lookup:
        cms = [np.array(x["confusion"]) for x in figures if x["panel"] == panel]
        for cm in cms[1:]:
            check(np.array_equal(cm.sum(1), cms[0].sum(1)), panel + " grade denominator")
    # Count exports remain equal to the pre-existing portable source-count file.
    impl = read("results/report_implementation.json")
    saved = impl["source_counts"]
    original = csvrows("manifests/aggregate_counts.csv")
    normalized = [{**x, "n": int(x["n"]), "grade": int(x["grade"])} for x in original]
    check(saved == normalized, "Source-count export equals portable original")
    source_tex = (HERE / "tables/source_counts.tex").read_text()
    for stage, lab in [
        ("A_original", "A original"),
        ("I_snapshot", "I snapshot"),
        ("FULLB", "FULLB"),
    ]:
        for split, source in sorted(
            {(x["split"], x["source"]) for x in saved if x["stage"] == stage}
        ):
            nums = [
                next(
                    x["n"]
                    for x in saved
                    if x["stage"] == stage
                    and x["split"] == split
                    and x["source"] == source
                    and x["grade"] == c
                )
                for c in range(5)
            ]
            line = " & ".join([lab, split, source, *map(str, nums), str(sum(nums))]) + r" \\"
            check(line in source_tex, "Source count row " + stage + split + source)
    for r in impl["itune_source_counts"]["evaluation_select"]:
        check(
            " & ".join(
                ["ITUNE", "nonpilot select", r["source"], *map(str, r["grades"]), str(r["n"])]
            )
            + r" \\"
            in source_tex,
            "ITUNE nonpilot source count " + r["source"],
        )
    # Independently inspect every secondary numeric table, not only primary rows.
    inventory = (HERE / "tables/data_inventory.tex").read_text()
    for r in impl["source_inventory"]:
        check(
            " & ".join([r["source"] + " official source pool", *map(str, r["grades"]), str(r["n"])])
            + r" \\"
            in inventory,
            "Inventory source " + r["source"],
        )
    for panel in lookup:
        plot = next(x for x in figures if x["panel"] == panel and x["model"] == "ITUNE")
        grades = np.array(plot["confusion"]).sum(axis=1)
        check(
            " & ".join([plot["cohort"], *map(str, grades), str(plot["n"])]) + r" \\" in inventory,
            "Inventory cohort " + panel,
        )
    frozen = (HERE / "tables/frozen_exam.tex").read_text()
    for plot in [x for x in figures if x["panel"] == "MExam"]:
        name = plot["model"]
        cm = np.array(plot["confusion"])
        if name == "ITUNE":
            cuts = impl["itune_lock"]["policy"]["decoder"]["cutoffs"]
        elif name == "B7-512":
            cuts = impl["member_lock"]["models"]["b7"]["cutoffs"]
        else:
            cuts = impl["cutoffs"][name]
        counts = "/".join(
            str(v) for v in [cm[2:, 2:].sum(), cm[2:, :2].sum(), cm[:2, :2].sum(), cm[:2, 2:].sum()]
        )
        line = (
            " & ".join(
                [
                    name,
                    display(cuts[1], "f4"),
                    counts,
                    display(plot["referable_sensitivity"], "p1"),
                    display(plot["referable_specificity"], "p1"),
                ]
            )
            + r" \\"
        )
        check(line in frozen, "Frozen exam table " + name)
    cuttext = (HERE / "tables/cutoffs.tex").read_text()
    cutrows = {k + " historical": v for k, v in impl["cutoffs"].items()}
    cutrows.update(
        {
            lab: impl["member_lock"]["models"][k]["cutoffs"]
            for lab, k in [
                ("A600single", "existing_A"),
                ("I768single", "existing_I"),
                ("B7512single", "b7"),
            ]
        }
    )
    cutrows["ITUNE mean"] = impl["itune_lock"]["policy"]["decoder"]["cutoffs"]
    for label, cuts in cutrows.items():
        check(all(x < y for x, y in zip(cuts, cuts[1:])), "Ordered cutoffs " + label)
        check(
            " & ".join([label, *[display(x, "f4") for x in cuts]]) + r" \\" in cuttext,
            "Cutoff printed row " + label,
        )
    compact = read("results/b7_members_fullb.json")
    compacttex = (HERE / "tables/compact.tex").read_text()
    for label, name in [
        ("A600single", "existing_A"),
        ("I768single", "existing_I"),
        ("B7512single", "b7"),
    ]:
        r = compact["panels"][lookup["MImg"][0]][name]
        lower, upper = r["intervals"]["QWK"]
        q = (
            display(r["qwk"], "f4")
            + " ["
            + display(lower, "f4")
            + ", "
            + display(upper, "f4")
            + "]"
        )
        check(
            " & ".join([label, display(r["accuracy"], "p1"), q, display(r["recall"][1], "p1")])
            + r" \\"
            in compacttex,
            "Compact printed row " + label,
        )
    maplestex = (HERE / "tables/maples.tex").read_text()
    for panel, label, n in [
        ("maples/published/full/images", "Pooled 198", 198),
        ("maples/published_test/full/images", "Nested test 60", 60),
    ]:
        for name in ["Paper", "A", "I", "B7-512", "ITUNE"]:
            if name == "A":
                ep = next(
                    k
                    for k, v in ext["panels"].items()
                    if v["n"] == n and "published" in k and "mask" not in k.lower()
                )
                r = ext["panels"][ep]["models"]["A"]["metrics"]
                acc = r["Accuracy"]["point"]
                q = r["QWK"]["point"]
                lo, hi = r["QWK"]["ci"]
            else:
                r = locked["panels"][panel]["B7" if name == "B7-512" else name]
                acc = r["accuracy"]
                q = r["qwk"]
                lo, hi = r["intervals"]["QWK"]
            printed = display(q, "f4") + " [" + display(lo, "f4") + ", " + display(hi, "f4") + "]"
            check(
                " & ".join([label, name, display(acc, "p1"), printed]) + r" \\" in maplestex,
                "MAPLES printed row " + label + name,
            )
        raw = locked["panels"][panel]["ITUNE"]
        grades = np.array(raw["confusion"]).sum(1)
        ilabel = "MAPLES pooled (optional)" if n == 198 else "MAPLES official test (nested)"
        check(
            " & ".join([ilabel, *map(str, grades), str(n)]) + r" \\" in inventory,
            "MAPLES inventory " + label,
        )
    for kind, table in impl["augmentation_tables"].items():
        output = (HERE / ("tables/augmentation_" + kind + ".tex")).read_text()
        for row in table["rows"]:
            check(" & ".join(row) + r" \\" in output, "Recorded transform row " + kind + row[0])
    for stage, prefix in [("A_original", "A"), ("I_snapshot", "I"), ("FULLB", "FULLB")]:
        for split in ["train", "val", "select", "cal"]:
            expected = sum(x["n"] for x in saved if x["stage"] == stage and x["split"] == split)
            if expected:
                close(
                    impl["report_totals"][prefix + split],
                    expected,
                    "Derived source total " + prefix + split,
                )
    # Canonical locks and portable report snapshots retain their exact numbers.
    check(
        impl["itune_lock"] == read("configs/itune_locked.json"),
        "ITUNE snapshot equals portable lock",
    )
    check(
        impl["member_lock"] == read("configs/b7_members_locked.json"),
        "Member snapshot equals portable lock",
    )
    weights = impl["itune_lock"]["policy"]["weights"]
    check(
        set(weights) == {"I768single", "A600single", "B7512single", "DINO518d4"},
        "Four required members",
    )
    check(all(v == 0.25 for v in weights.values()), "Four exact quarter weights")
    check(
        locked["lock_sha256"] == "dc294a9a11f60e6263391dfb822bb0424c9b9c7c5e14a66f33427224f1404501",
        "Original lock identity",
    )
    for name, c in impl["code_trace"].items():
        check(digest(REPO / c["path"]) == c["sha256"], "Code trace hash " + name)
    a = impl["audit_facts"]
    check(
        a["messidor_release"] - a["ungradable"] - a["maples_ids"] - a["potential_renamed_copies"]
        == a["retained_images"],
        "Messidor exclusion partition",
    )
    check(
        2 * a["complete_exams"] + a["singleton_eyes"] == a["retained_images"],
        "Bilateral plus singleton count",
    )
    check(a["complete_exams"] + a["singleton_eyes"] == a["retained_exams"], "Release-exam count")
    check(
        a["ddr_official_rows"] - a["ddr_ungradable"] == a["ddr_historical_gradable"],
        "DDR ungradable exclusion",
    )
    # ITUNE's 36-test family is immutable even though fewer comparisons are printed.
    paired = csvrows("results/itune_paired.csv")
    check(len(paired) == locked["holm_family_size"] == 36, "Paired family size")
    ordered = sorted(paired, key=lambda r: float(r["permutation_p"]))
    running = 0
    for i, r in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * float(r["permutation_p"])))
        close(running, float(r["holm_p"]), "Independent Holm " + r["panel"] + r["baseline"])
        key = r["panel"]
        raw = locked["panels"][key]
        close(
            raw["ITUNE"]["qwk"] - raw[r["baseline"]]["qwk"],
            float(r["delta_qwk"]),
            "Paired point " + key + r["baseline"],
        )
        if key in {x[0] for x in lookup.values()}:
            vals = [
                display(float(r[k]), "s4") for k in ["delta_qwk", "delta_qwk_lo", "delta_qwk_hi"]
            ]
            check(
                vals[0] + " [" + vals[1] + ", " + vals[2] + "]"
                in (HERE / "tables/paired.tex").read_text(),
                "Paired printed interval " + key + r["baseline"],
            )
    # Archived ROC CIs and all descriptive point fields, including percentages.
    roc = (HERE / "tables/operating.tex").read_text()
    for row in csvrows("results/operating_points.csv"):
        if row["panel"] != "Messidor-2 exams":
            continue
        ci = json.loads(row["ci"])
        check(
            f"[{100*ci[0]:.1f}, {100*ci[1]:.1f}]" in roc,
            "ROC endpoint interval " + row["model"] + row["rule"],
        )
        rule = row["rule"].replace("≥", r"$\geq$").replace("%", r"\%")
        check(
            " & ".join(
                [
                    row["model"],
                    rule,
                    display(float(row["cutoff"]), "f4"),
                    display(float(row["sensitivity"]), "p1"),
                    display(float(row["specificity"]), "p1"),
                    f"[{100*ci[0]:.1f}, {100*ci[1]:.1f}]",
                ]
            )
            + r" \\"
            in roc,
            "Complete ROC printed row " + row["model"] + row["rule"],
        )
    mcnemar = read("results/ext_primary_mcnemar.json")
    mctex = (HERE / "tables/mcnemar.tex").read_text()
    ordered = sorted(mcnemar, key=lambda r: r["p"])
    running = 0
    for i, r in enumerate(ordered):
        n = r["gain"] + r["loss"]
        p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(r["gain"], r["loss"]) + 1)) / 2**n)
        close(p, r["p"], "Independent exact McNemar " + r["panel"] + r["model"])
        running = max(running, min(1.0, (len(ordered) - i) * p))
        close(running, r["holm_p"], "Historical McNemar Holm " + r["panel"] + r["model"])
        if r["panel"] == "Messidor-2 exams":
            line = (
                " & ".join(
                    [
                        r["model"] + " $-$ Paper",
                        str(r["gain"]),
                        str(r["loss"]),
                        display(r["p"], "sci"),
                        display(r["holm_p"], "sci"),
                    ]
                )
                + r" \\"
            )
            check(line in mctex, "McNemar printed row " + r["model"])
    example = read("results/report_example_metadata.json")
    check(
        example["source"] == "APTOS"
        and example["split"] == "train"
        and example["external_images_used"] == 0,
        "Train-only photograph metadata",
    )
    check(
        "screened FULLB train" in example["membership_checks"],
        "Screened source membership check recorded",
    )
    # Byte identities prove displayed charts/tables were produced with these inputs.
    build = json.loads((HERE / "tables/build_manifest.json").read_text())
    for rel, expected in build["input_sha256"].items():
        check(digest(REPO / rel) == expected, "Result input hash " + rel)
    for rel, expected in build["output_sha256"].items():
        check(digest(HERE / rel) == expected, "Rendered artifact hash " + rel)
    for path in (HERE / "figures").glob("*.pdf"):
        if path.name == "preprocessing_example.pdf":
            continue
        listing = subprocess.check_output(["pdfimages", "-list", str(path)], text=True)
        check(
            not any(re.match(r"^\s*\d+\s+\d+\s+", line) for line in listing.splitlines()),
            "Vector chart " + path.name,
        )
    if not args.no_pdf:
        pdf = HERE / "main.pdf"
        check(pdf.is_file(), "Compiled PDF exists")
        if pdf.is_file():
            text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
            compact = re.sub(r"\s+", "", text)
            for row in mainrows:
                vals = []
                for k in ["accuracy", "qwk", "mild"]:
                    st = "f4" if k == "qwk" else "p1"
                    vals.append(
                        display(float(row[k]), st)
                        + " ["
                        + display(float(row[k + "_lo"]), st)
                        + ", "
                        + display(float(row[k + "_hi"]), st)
                        + "]"
                    )
                expected = re.sub(r"\s+", "", " ".join([row["model"], *vals]))
                check(expected in compact, "PDF main row " + row["panel"] + row["model"])
            check("0.92011" in text, "Reported Kaggle score in PDF")
            check("not recorded" in text, "Missing-history disclosure in PDF")
            check(
                "dc294a9a11f60e6263391dfb822bb0424c9b9c7c5e14a66f33427224f1404501" in compact,
                "Original lock in PDF",
            )
            log = REPO / "artifacts/report/latex/main.log"
            if log.exists():
                check(
                    not re.search(
                        r"undefined|Overfull \\[hv]box|multiply defined", log.read_text()
                    ),
                    "No unresolved references or overfull boxes",
                )
    result = {
        "status": "passed" if not FAILURES else "failed",
        "checks": CHECKS,
        "mismatches": len(FAILURES),
        "failures": FAILURES,
        "numeric_cells": len(ledger),
        "main_rows": len(mainrows),
        "scope": "Aggregate arithmetic, source/format equality, frozen policies, table/plot/PDF display; no new inference or private-score bootstrap replay.",
    }
    (HERE / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{CHECKS} checks; {len(FAILURES)} mismatches; {len(ledger)} numeric cells.")
    if FAILURES:
        print("\n".join(FAILURES[:20]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
