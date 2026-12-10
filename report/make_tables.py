#!/usr/bin/env python3
"""Render all aggregate tables/numbers and vector charts from results/ only.

No training, model loading, target calibration, or image inference is performed.
The photographic preprocessing illustration is handled by make_example.py.
"""

from pathlib import Path
import csv
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
os.environ.setdefault("MPLCONFIGDIR", str(REPO / "artifacts/report/mpl"))
import numpy as np  # noqa: E402 (configure local cache/backend before import)
import matplotlib  # noqa: E402 (configure local cache/backend before import)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (configure local cache/backend before import)
from matplotlib.patches import (  # noqa: E402
    FancyBboxPatch,
)  # noqa: E402 (configure local cache/backend before import)

COLORS = {
    "Paper": "#6F7785",
    "A": "#D88B23",
    "I": "#007E87",
    "B7-512": "#3363AD",
    "ITUNE": "#944D8D",
}
PANELS = [
    ("MImg", "messidor/published/full/images", "Messidor-2: audited images", "Messidor-2 images"),
    (
        "MExam",
        "messidor/published/full/complete_exams",
        "Messidor-2: complete exams",
        "Messidor-2 exams",
    ),
    ("DDR", "ddr/published/common_restricted/images", "DDR: restricted test", "DDR test"),
    ("IDRiD", "idrid/published/common_restricted/images", "IDRiD: restricted test", "IDRiD test"),
]
MODELS = ["Paper", "A", "I", "B7-512", "ITUNE"]
METRICS = {
    "accuracy": "Accuracy",
    "qwk": "QWK",
    "mild": "Mild recall",
    "any_auc": "Any-DR AUC",
    "referable_auc": "Ref. AUC",
    "referable_sensitivity": "Ref. sens.",
    "referable_specificity": "Ref. spec.",
}
CELLS = []
OUTPUTS = []


def jload(rel):
    return json.loads((REPO / rel).read_text())


def rows(rel):
    with (REPO / rel).open() as f:
        return list(csv.DictReader(f))


def jref(file, *pointer):
    return {"file": file, "pointer": list(pointer)}


def cref(file, selector, field):
    return {"file": file, "selector": selector, "field": field}


def resolve(ref):
    if "pointer" in ref:
        v = jload(ref["file"])
        for k in ref["pointer"]:
            v = v[k]
        return v
    found = [r for r in rows(ref["file"]) if all(r[k] == v for k, v in ref["selector"].items())]
    assert len(found) == 1, ref
    return float(found[0][ref["field"]])


def fmt(v, style="f4"):
    if v is None:
        return "not recorded"
    if style == "int":
        return str(int(v))
    if style == "s4":
        return f"{float(v):+.4f}"
    if style == "p1":
        return f"{100*float(v):.1f}"
    if style == "f5":
        return f"{float(v):.5f}"
    if style == "g":
        return f"{float(v):g}"
    if style == "sci":
        return f"{float(v):.3g}"
    return f"{float(v):.4f}"


def cell(ref, style="f4", key=None):
    value = resolve(ref)
    display = fmt(value, style)
    CELLS.append(
        {"reference": ref, "value": value, "style": style, "display": display, "macro": key}
    )
    return display


def save(rel, text):
    p = HERE / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    OUTPUTS.append(rel)


def tabular(rel, caption, label, headers, body, spec=None, size="small", note=""):
    spec = spec or ("l" + "r" * (len(headers) - 1))
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        "\\" + size,
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begin{tabular}{" + spec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    if note:
        lines += [
            r"\par\smallskip\begin{minipage}{.98\linewidth}\footnotesize "
            + note
            + r"\end{minipage}"
        ]
    lines += [r"\end{table}"]
    save(rel, "\n".join(lines) + "\n")


def interval(ref, lo, hi, style="f4"):
    return cell(ref, style) + " [" + cell(lo, style) + ", " + cell(hi, style) + "]"


def main():
    data = jload("results/itune_locked.json")
    ext = jload("results/ext_primary_historical.json")
    impl = jload("results/report_implementation.json")
    portable_a = jload("results/report_a_restricted_confusion.json")
    allrows = []
    for panel, panelkey, label, extkey in PANELS:
        for model in MODELS:
            r = {
                "panel": panel,
                "panel_key": panelkey,
                "cohort": label,
                "model": model,
                "refs": {},
                "ci_refs": {},
            }
            if model != "A":
                m = "B7" if model == "B7-512" else model
                raw = data["panels"][panelkey][m]
                base = ["panels", panelkey, m]
                r.update(n=raw["n"], confusion=raw["confusion"], recall=raw["recall"])
                r["nref"] = jref("results/itune_locked.json", *base, "n")
                for key, title in METRICS.items():
                    if key == "mild":
                        value = raw["recall"][1]
                        ref = jref("results/itune_locked.json", *base, "recall", 1)
                    else:
                        value = raw[key]
                        ref = jref("results/itune_locked.json", *base, key)
                    r[key] = value
                    r["refs"][key] = ref
                    r["ci_refs"][key] = [
                        jref("results/itune_locked.json", *base, "intervals", title, k)
                        for k in (0, 1)
                    ]
            elif panel in ("MImg", "MExam"):
                raw = ext["panels"][extkey]
                base = ["panels", extkey, "models", "A"]
                m = raw["models"]["A"]
                cm = np.asarray(m["confusion"])
                r.update(n=raw["n"], confusion=m["confusion"], recall=np.diag(cm) / cm.sum(1))
                r["nref"] = jref("results/ext_primary_historical.json", "panels", extkey, "n")
                for key, title in METRICS.items():
                    r[key] = m["metrics"][title]["point"]
                    r["refs"][key] = jref(
                        "results/ext_primary_historical.json", *base, "metrics", title, "point"
                    )
                    r["ci_refs"][key] = [
                        jref(
                            "results/ext_primary_historical.json", *base, "metrics", title, "ci", k
                        )
                        for k in (0, 1)
                    ]
            else:
                sel = {
                    "panel": panel.lower(),
                    "reference": "published",
                    "exclusion_mode": "confirmed_plus_ambiguous",
                    "model": "A",
                }
                found = [
                    x
                    for x in rows("results/legacy_corrected_metrics.csv")
                    if all(x[k] == v for k, v in sel.items())
                ]
                assert len(found) == 1
                raw = found[0]
                cm = np.array(portable_a[panel.lower()]["confusion"])
                r.update(
                    n=int(raw["n"]),
                    confusion=cm.tolist(),
                    recall=(np.diag(cm) / cm.sum(1)).tolist(),
                )
                r["nref"] = cref("results/legacy_corrected_metrics.csv", sel, "n")
                for key, title in METRICS.items():
                    r[key] = float(raw[title])
                    r["refs"][key] = cref("results/legacy_corrected_metrics.csv", sel, title)
                    r["ci_refs"][key] = [
                        cref("results/legacy_corrected_metrics.csv", sel, title + "_" + k)
                        for k in ("lo", "hi")
                    ]
            r["recall"] = list(r["recall"])
            allrows.append(r)
    # Two readable main tables hold every requested endpoint with its full interval.
    for kind, keys, heads in [
        (
            "grading",
            ["accuracy", "qwk", "mild"],
            [
                "Model",
                "Accuracy (\\%) [95\\% CI]",
                "QWK [95\\% CI]",
                "Mild recall (\\%) [95\\% CI]",
            ],
        ),
        (
            "screening",
            ["any_auc", "referable_auc", "referable_sensitivity", "referable_specificity"],
            [
                "Model",
                "Any-DR AUC [95\\% CI]",
                "Ref. AUC [95\\% CI]",
                "Sensitivity (\\%) [95\\% CI]",
                "Specificity (\\%) [95\\% CI]",
            ],
        ),
    ]:
        body = []
        for panel, pkey, label, _ in PANELS:
            pr = [r for r in allrows if r["panel"] == panel]
            body += [
                r"\multicolumn{"
                + str(len(heads))
                + r"}{l}{\textbf{"
                + label
                + "} ($N="
                + cell(pr[0]["nref"], "int")
                + r"$)} \\"
            ]
            for r in pr:
                vals = [
                    interval(
                        r["refs"][k],
                        *r["ci_refs"][k],
                        style=(
                            "p1"
                            if k
                            in [
                                "accuracy",
                                "mild",
                                "referable_sensitivity",
                                "referable_specificity",
                            ]
                            else "f4"
                        ),
                    )
                    for k in keys
                ]
                body += [r["model"] + " & " + " & ".join(vals) + r" \\"]
            body += [r"\addlinespace[4pt]"]
        tabular(
            "tables/main_" + kind + ".tex",
            (
                "External grading."
                if kind == "grading"
                else "Continuous-score discrimination and frozen referable calls."
            )
            + " Point estimates and pointwise 95\\% confidence intervals.",
            "tab:" + kind,
            heads,
            body,
            size="scriptsize",
            note=r"Paper/I/B7-512/ITUNE: ITUNE locked evaluation. A: historical EXT on Messidor; FIX2 confirmed+ambiguous restriction on DDR/IDRiD. A intervals retain those archived bootstrap runs. No CI is recomputed or pooled across runs. Referable means grade $\geq2$; any DR means grade $\geq1$.",
        )
    # Macro values for prose share the same explicit provenance as the tables.
    for r in allrows:
        for key in METRICS:
            cell(
                r["refs"][key],
                (
                    "p1"
                    if key in ["accuracy", "mild", "referable_sensitivity", "referable_specificity"]
                    else "f4"
                ),
                key=r["panel"] + r["model"].replace("-", "") + key,
            )
    for key, v in impl["audit_facts"].items():
        cell(
            jref("results/report_implementation.json", "audit_facts", key), "int", key="audit" + key
        )
    for key in impl["report_totals"]:
        cell(
            jref("results/report_implementation.json", "report_totals", key),
            "int",
            key="total" + key,
        )
    for key, style in [("qwk", "f5")]:
        cell(
            jref("results/report_implementation.json", "kaggle_reported", key),
            style,
            key="KaggleQWK",
        )
    lockpath = ["itune_lock"]
    for part in ["nested_selection_procedure", "final_candidate_oof"]:
        cell(
            jref("results/report_implementation.json", *lockpath, part, "mean_source_qwk"),
            "f4",
            key=part,
        )
    for key, value in impl["implementation_constants"].items():
        if isinstance(value, (int, float)):
            cell(
                jref("results/report_implementation.json", "implementation_constants", key),
                "g",
                key="impl" + key,
            )
    for model in ["A", "I"]:
        for key in ["epoch", "mean_qwk"]:
            cell(
                jref("results/report_implementation.json", "training", model, "selection", key),
                "int" if key == "epoch" else "f4",
                key=model + "Source" + key,
            )
    for k in range(4):
        cell(
            jref(
                "results/report_implementation.json",
                "itune_lock",
                "policy",
                "decoder",
                "cutoffs",
                k,
            ),
            "f4",
            key="cut" + str(k),
        )
    # Source grade counts; all historical A/I snapshots remain visible.
    body = []
    for stage, display in [
        ("A_original", "A original"),
        ("I_snapshot", "I snapshot"),
        ("FULLB", "FULLB"),
    ]:
        selected = [(i, x) for i, x in enumerate(impl["source_counts"]) if x["stage"] == stage]
        groups = []
        for _, x in selected:
            pair = (x["split"], x["source"])
            if pair not in groups:
                groups.append(pair)
        for split, source in groups:
            vals = []
            for grade in range(5):
                idx = next(
                    i
                    for i, x in selected
                    if x["split"] == split and x["source"] == source and x["grade"] == grade
                )
                vals.append(
                    cell(
                        jref("results/report_implementation.json", "source_counts", idx, "n"), "int"
                    )
                )
            total = sum(int(v) for v in vals)
            body.append(" & ".join([display, split, source, *vals, str(total)]) + r" \\")
    for i, r in enumerate(impl["itune_source_counts"]["evaluation_select"]):
        vals = [
            cell(
                jref(
                    "results/report_implementation.json",
                    "itune_source_counts",
                    "evaluation_select",
                    i,
                    "grades",
                    k,
                ),
                "int",
            )
            for k in range(5)
        ]
        body.append(
            " & ".join(
                [
                    "ITUNE",
                    "nonpilot select",
                    r["source"],
                    *vals,
                    cell(
                        jref(
                            "results/report_implementation.json",
                            "itune_source_counts",
                            "evaluation_select",
                            i,
                            "n",
                        ),
                        "int",
                    ),
                ]
            )
            + r" \\"
        )
    save(
        "tables/source_counts.tex",
        r"""\begin{longtable}{lllrrrrrr}
\caption{Recorded source snapshots, by grade. Counts are images. A/I selected rows and FULLB partitions are distinct.}\label{tab:sourcecounts}\\
\toprule Stage & Split & Source & 0 & 1 & 2 & 3 & 4 & Total \\
\midrule\endfirsthead
\toprule Stage & Split & Source & 0 & 1 & 2 & 3 & 4 & Total \\
\midrule\endhead
""" + "\n".join(body) + r"\bottomrule\end{longtable}" + "\n",
    )
    inventory = []
    for i, r in enumerate(impl["source_inventory"]):
        inventory.append(
            " & ".join(
                [
                    r["source"] + " official source pool",
                    *[
                        cell(
                            jref(
                                "results/report_implementation.json",
                                "source_inventory",
                                i,
                                "grades",
                                k,
                            ),
                            "int",
                        )
                        for k in range(5)
                    ],
                    cell(
                        jref("results/report_implementation.json", "source_inventory", i, "n"),
                        "int",
                    ),
                ]
            )
            + r" \\"
        )
    for panel, _, label, _ in PANELS:
        r = next(r for r in allrows if r["panel"] == panel and r["model"] == "ITUNE")
        cm = np.array(r["confusion"])
        counts = cm.sum(1).tolist()
        inventory.append(" & ".join([label, *map(str, counts), cell(r["nref"], "int")]) + r" \\")
    for panel, label in [
        ("maples/published/full/images", "MAPLES pooled (optional)"),
        ("maples/published_test/full/images", "MAPLES official test (nested)"),
    ]:
        raw = data["panels"][panel]["ITUNE"]
        inventory.append(
            " & ".join([label, *map(str, np.array(raw["confusion"]).sum(1)), str(raw["n"])])
            + r" \\"
        )
    tabular(
        "tables/data_inventory.tex",
        "Dataset inventory and exact reference-grade counts for the reported cohorts.",
        "tab:inventory",
        ["Dataset/split", "0", "1", "2", "3", "4", "Total"],
        inventory,
        size="small",
    )
    # Exact locked cutoff vectors, with historical/compact differences.
    cuts = []
    for name in ["Paper", "A", "I"]:
        cuts.append(
            " & ".join(
                [
                    name + " historical",
                    *[
                        cell(jref("results/report_implementation.json", "cutoffs", name, k), "f4")
                        for k in range(4)
                    ],
                ]
            )
            + r" \\"
        )
    for name, m in [
        ("A600single", "existing_A"),
        ("I768single", "existing_I"),
        ("B7512single", "b7"),
    ]:
        cuts.append(
            " & ".join(
                [
                    name,
                    *[
                        cell(
                            jref(
                                "results/report_implementation.json",
                                "member_lock",
                                "models",
                                m,
                                "cutoffs",
                                k,
                            ),
                            "f4",
                        )
                        for k in range(4)
                    ],
                ]
            )
            + r" \\"
        )
    cuts.append(
        " & ".join(
            [
                "ITUNE mean",
                *[
                    cell(
                        jref(
                            "results/report_implementation.json",
                            "itune_lock",
                            "policy",
                            "decoder",
                            "cutoffs",
                            k,
                        ),
                        "f4",
                    )
                    for k in range(4)
                ],
            ]
        )
        + r" \\"
    )
    tabular(
        "tables/cutoffs.tex",
        "Frozen cutoffs. Compact member cutoffs are standalone diagnostics; ITUNE averages raw member scores and uses its own final vector.",
        "tab:cuts",
        ["Pipeline", r"$t_1$", r"$t_2$", r"$t_3$", r"$t_4$"],
        cuts,
        size="small",
    )
    # All requested main-panel paired QWK comparisons, family unchanged at 36.
    paired = rows("results/itune_paired.csv")
    body = []
    for panel, key, label, _ in PANELS:
        for base in ["Paper", "I", "B7"]:
            sel = {"panel": key, "baseline": base}
            next(r for r in paired if all(r[k] == v for k, v in sel.items()))

            def ref(f):
                return cref("results/itune_paired.csv", sel, f)

            body.append(
                " & ".join(
                    [
                        {
                            "MImg": "Messidor images",
                            "MExam": "Messidor exams",
                            "DDR": "DDR restricted",
                            "IDRiD": "IDRiD restricted",
                        }[panel],
                        "ITUNE $-$ " + ("B7-512" if base == "B7" else base),
                        interval(ref("delta_qwk"), ref("delta_qwk_lo"), ref("delta_qwk_hi"), "s4"),
                        cell(ref("permutation_p"), "f5"),
                        cell(ref("holm_p"), "f5"),
                    ]
                )
                + r" \\"
            )
            for k in ["delta_qwk", "delta_qwk_lo", "delta_qwk_hi", "holm_p"]:
                cell(ref(k), "f5" if k == "holm_p" else "s4", key=panel + base + k)
    tabular(
        "tables/paired.tex",
        "Locked ITUNE paired QWK tests. CIs are pointwise; Holm p-values retain the original 36-comparison family, including sensitivity panels.",
        "tab:paired",
        ["Cohort", "Contrast", r"$\Delta$QWK [95\% CI]", "Swap p", "Holm p"],
        body,
        size="scriptsize",
    )
    # Historical accuracy tests: original six-comparison family is retained.
    mcn = jload("results/ext_primary_mcnemar.json")
    body = []
    for i, r in enumerate(mcn):
        if r["panel"] != "Messidor-2 exams":
            continue

        def ref(f):
            return jref("results/ext_primary_mcnemar.json", i, f)

        body.append(
            " & ".join(
                [
                    r["model"] + " $-$ Paper",
                    cell(ref("gain"), "int"),
                    cell(ref("loss"), "int"),
                    cell(ref("p"), "sci"),
                    cell(ref("holm_p"), "sci"),
                ]
            )
            + r" \\"
        )
    tabular(
        "tables/mcnemar.tex",
        "Historical EXT accuracy McNemar tests on complete Messidor exams. Holm correction retains all six original EXT tests (including historical DDR/IDRiD).",
        "tab:mcnemar",
        ["Contrast", "Gained", "Lost", "Exact p", "Holm p"],
        body,
        size="small",
    )
    # Frozen operating points and descriptive ROC use distinct headings.
    body = []
    for r in [x for x in allrows if x["panel"] == "MExam"]:
        if r["model"] == "ITUNE":
            ref = jref(
                "results/report_implementation.json",
                "itune_lock",
                "policy",
                "decoder",
                "cutoffs",
                1,
            )
        elif r["model"] == "B7-512":
            ref = jref(
                "results/report_implementation.json", "member_lock", "models", "b7", "cutoffs", 1
            )
        else:
            ref = jref("results/report_implementation.json", "cutoffs", r["model"], 1)
        cm = np.array(r["confusion"])
        tp = int(cm[2:, 2:].sum())
        fn = int(cm[2:, :2].sum())
        tn = int(cm[:2, :2].sum())
        fp = int(cm[:2, 2:].sum())
        body.append(
            " & ".join(
                [
                    r["model"],
                    cell(ref, "f4"),
                    f"{tp}/{fn}/{tn}/{fp}",
                    cell(r["refs"]["referable_sensitivity"], "p1"),
                    cell(r["refs"]["referable_specificity"], "p1"),
                ]
            )
            + r" \\"
        )
    tabular(
        "tables/frozen_exam.tex",
        "Frozen referable operating points on complete Messidor exams. Thresholds are fitted on source data.",
        "tab:frozen",
        ["Model", "Cutoff", "TP/FN/TN/FP", "Sensitivity (\\%)", "Specificity (\\%)"],
        body,
        size="small",
    )
    body = []
    for r in rows("results/operating_points.csv"):
        if r["panel"] != "Messidor-2 exams":
            continue
        sel = {k: r[k] for k in ["panel", "model", "rule"]}

        def ref(f):
            return cref("results/operating_points.csv", sel, f)

        rule = r["rule"].replace("≥", r"$\geq$").replace("%", r"\%")
        ci = json.loads(r["ci"])
        body.append(
            " & ".join(
                [
                    r["model"],
                    rule,
                    cell(ref("cutoff"), "f4"),
                    cell(ref("sensitivity"), "p1"),
                    cell(ref("specificity"), "p1"),
                    f"[{100*ci[0]:.1f}, {100*ci[1]:.1f}]",
                ]
            )
            + r" \\"
        )
    tabular(
        "tables/operating.tex",
        "Descriptive target-derived exam ROC points (historical EXT). The interval belongs to the optimized endpoint named in the rule.",
        "tab:roc",
        ["Model", "Empirical rule", "Cutoff", "Sens. (\\%)", "Spec. (\\%)", "Endpoint 95\\% CI"],
        body,
        size="scriptsize",
        note=r"Each bootstrap draw re-optimizes the target ROC. These thresholds use Messidor labels and are never substituted for the frozen source cutoffs. No ITUNE ROC re-selection was performed.",
    )
    # Compact A/I diagnostic panel: different score/cutoff pipelines, never historical aliases.
    members = jload("results/b7_members_fullb.json")
    body = []
    for name, display in [
        ("existing_A", "A600single"),
        ("existing_I", "I768single"),
        ("b7", "B7512single"),
    ]:
        raw = members["panels"][PANELS[0][1]][name]
        base = ["panels", PANELS[0][1], name]
        body.append(
            " & ".join(
                [
                    display,
                    cell(jref("results/b7_members_fullb.json", *base, "accuracy"), "p1"),
                    interval(
                        jref("results/b7_members_fullb.json", *base, "qwk"),
                        *[
                            jref("results/b7_members_fullb.json", *base, "intervals", "QWK", k)
                            for k in (0, 1)
                        ],
                    ),
                    cell(jref("results/b7_members_fullb.json", *base, "recall", 1), "p1"),
                ]
            )
            + r" \\"
        )
    tabular(
        "tables/compact.tex",
        "Compact member diagnostics on audited Messidor images. AREA resize, FP32 mean pooling and Vcal-refitted cutoffs differ from historical A/I.",
        "tab:compact",
        ["Pipeline", "Accuracy (\\%)", "QWK [95\\% CI]", "Mild recall (\\%)"],
        body,
        size="small",
    )
    # Optional published-label MAPLES only; no lesion-derived reference is introduced.
    body = []
    for panel, lab, extlab in [
        ("maples/published/full/images", "Pooled 198", "MAPLES-198, published"),
        ("maples/published_test/full/images", "Nested test 60", "MAPLES official test, published"),
    ]:
        for model in MODELS:
            if model == "A":
                # Find actual historical label rather than assume a presentation alias.
                ep = next(
                    k
                    for k, v in ext["panels"].items()
                    if v["n"] == (60 if "published_test" in panel else 198)
                    and "published" in k
                    and "mask" not in k.lower()
                )
                base = ["panels", ep, "models", "A"]
                raw = ext["panels"][ep]["models"]["A"]
                ar = jref(
                    "results/ext_primary_historical.json", *base, "metrics", "Accuracy", "point"
                )
                qr = jref("results/ext_primary_historical.json", *base, "metrics", "QWK", "point")
                lr = [
                    jref("results/ext_primary_historical.json", *base, "metrics", "QWK", "ci", k)
                    for k in (0, 1)
                ]
            else:
                m = "B7" if model == "B7-512" else model
                base = ["panels", panel, m]
                ar = jref("results/itune_locked.json", *base, "accuracy")
                qr = jref("results/itune_locked.json", *base, "qwk")
                lr = [
                    jref("results/itune_locked.json", *base, "intervals", "QWK", k) for k in (0, 1)
                ]
            body.append(" & ".join([lab, model, cell(ar, "p1"), interval(qr, *lr)]) + r" \\")
    tabular(
        "tables/maples.tex",
        "Optional MAPLES published-grade sensitivity. Official test is a subset of pooled images, and Canadian grades differ from ICDR.",
        "tab:maples",
        ["Panel", "Model", "Accuracy (\\%)", "QWK [95\\% CI]"],
        body,
        size="small",
    )
    # Source checkpoint history, useful for the early-epoch discussion.
    body = []
    for name in ["A", "I"]:
        base = ["training", name, "selection"]
        body.append(
            " & ".join(
                [
                    name,
                    cell(jref("results/report_implementation.json", *base, "epoch"), "int"),
                    cell(jref("results/report_implementation.json", *base, "mean_qwk")),
                ]
            )
            + r" \\"
        )
    body.append(
        " & ".join(
            [
                "B7-512 raw",
                cell(
                    jref(
                        "results/report_implementation.json",
                        "training",
                        "B7-512",
                        "selection",
                        "epoch",
                    ),
                    "int",
                ),
                cell(
                    jref(
                        "results/report_implementation.json",
                        "training",
                        "B7-512",
                        "selection",
                        "rank",
                        0,
                    )
                ),
            ]
        )
        + r" \\"
    )
    body.append(
        " & ".join(
            [
                "ITUNE nested procedure",
                "---",
                cell(
                    jref(
                        "results/report_implementation.json",
                        "itune_lock",
                        "nested_selection_procedure",
                        "mean_source_qwk",
                    )
                ),
            ]
        )
        + r" \\"
    )
    body.append(
        " & ".join(
            [
                "ITUNE maximized OOF criterion",
                "---",
                cell(
                    jref(
                        "results/report_implementation.json",
                        "itune_lock",
                        "final_candidate_oof",
                        "mean_source_qwk",
                    )
                ),
            ]
        )
        + r" \\"
    )
    tabular(
        "tables/source_selection.tex",
        "Source selection quantities. A/I checkpoint validation is reused. B7 ranks fixed-half-integer predictions; ITUNE rows describe different estimands.",
        "tab:sourceqwk",
        ["Pipeline/quantity", "Selected epoch", "Mean-source QWK"],
        body,
        size="small",
    )
    make_method_tables(impl)
    make_charts(allrows, impl)
    # A portable long CSV binds plot bars and all main-table endpoints to raw results.
    with (HERE / "tables/main_values.csv").open("w", newline="") as f:
        fields = [
            "panel",
            "model",
            "n",
            *METRICS.keys(),
            *[f"{k}_{b}" for k in METRICS for b in ["lo", "hi"]],
        ]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in allrows:
            out = {k: r[k] for k in ["panel", "model", "n", *METRICS]}
            for k in METRICS:
                for i, b in enumerate(["lo", "hi"]):
                    out[k + "_" + b] = resolve(r["ci_refs"][k][i])
            w.writerow(out)
    OUTPUTS.append("tables/main_values.csv")
    save(
        "tables/figure_values.json",
        json.dumps(
            [{k: v for k, v in r.items() if k not in ["refs", "ci_refs", "nref"]} for r in allrows],
            indent=2,
        )
        + "\n",
    )
    macros = [
        r"\expandafter\def\csname num" + x["macro"] + r"\endcsname{" + x["display"] + "}"
        for x in CELLS
        if x["macro"]
    ]
    save("tables/numbers.tex", "\n".join(macros) + "\n")
    save("tables/cell_provenance.json", json.dumps(CELLS, indent=2) + "\n")
    inputs = {
        str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (REPO / "results").iterdir()
        if p.suffix in [".json", ".csv"]
    }
    manifest = {
        "input_sha256": inputs,
        "output_sha256": {p: hashlib.sha256((HERE / p).read_bytes()).hexdigest() for p in OUTPUTS},
        "cells": len(CELLS),
    }
    (HERE / "tables/build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Rendered {len(OUTPUTS)} artifacts; {len(CELLS)} source-linked numeric cells.")


def make_method_tables(impl):
    file = "results/report_implementation.json"

    def at(*p):
        return jref(file, *p)

    # Descriptive fields cite the implementation trace index in the report.
    names = [
        [
            "Stage 1",
            "Public timm Noisy Student encoder; new CBAM/head",
            "EyePACS only",
            "600",
            "Source-validation QWK; historical epoch not recorded",
        ],
        [
            "Paper (ICMHI)",
            "Stage 1 checkpoint",
            "APTOS train folds",
            "600",
            "APTOS fold 0, three-view QWK; epoch not recorded",
        ],
        [
            "A (workstream A)",
            "Stage 1, independently of Paper",
            "EyePACS + APTOS + FGADR",
            "600",
            "Mean source QWK; epoch " + cell(at("training", "A", "selection", "epoch"), "int"),
        ],
        [
            "I (workstream I)",
            "A epoch " + cell(at("training", "A", "selection", "epoch"), "int"),
            "Later source snapshot (same three datasets)",
            "768",
            "Mean source QWK; epoch " + cell(at("training", "I", "selection", "epoch"), "int"),
        ],
        [
            "B7-512 (FULLB)",
            "I epoch " + cell(at("training", "I", "selection", "epoch"), "int"),
            "Screened three-source FULLB train",
            "512",
            "Vselect fixed-cutoff mean QWK, then ref. AUC; epoch 1 raw",
        ],
        [
            "DINOv2 member",
            "Public DINOv2 ViT-B/14; new scalar head",
            "Screened three-source FULLB train",
            "518",
            "Vselect; epoch 1 EMA; existing ITUNE member",
        ],
        [
            "ITUNE",
            "Existing A/I/B7-512/DINOv2 weights",
            "Vcal fits policy; nonpilot Vselect ranks it",
            r"600/768/\allowbreak512/518",
            "Nested source search; mean::bootstrap\\_nm",
        ],
    ]
    body = [" & ".join(r) + r" \\" for r in names]
    tabular(
        "tables/lineage_definition.tex",
        "Model names from scratch. Resolution is the square input side. Solid arrows in Figure~\\ref{fig:lineage} denote weight inheritance.",
        "tab:lineage",
        ["Name", "Initialization", "Training / fitting data", "Pixels", "Selection"],
        body,
        spec="p{1.7cm}p{3.3cm}p{3.5cm}p{1.3cm}p{4.4cm}",
        size="scriptsize",
    )
    body = []
    for name in ["Stage1", "Paper"]:
        h = impl["paper_history"][name]
        vals = [
            ("Stage 1" if name == "Stage1" else "Paper"),
            "not recorded; code default "
            + cell(at("paper_history", name, "code_default_epochs"), "int"),
            "not recorded; original default "
            + cell(at("paper_history", name, "original_code_default_batch"), "int"),
            cell(at("paper_history", name, "lr"), "sci")
            + " / "
            + cell(at("paper_history", name, "weight_decay"), "sci"),
            (
                "Constant LR; no scheduler in code"
                if name == "Stage1"
                else "Epoch cosine to $10^{-6}$"
            ),
            h["code_precision"] + " (code)",
        ]
        body.append(" & ".join(vals) + r" \\")
    for name in ["A", "I"]:
        p = ["training", name, "recorded_config"]
        vals = [
            name,
            cell(at(*p, "epochs"), "int") + " completed",
            cell(at(*p, "batch"), "int")
            + r"$\times$"
            + cell(at(*p, "accumulation"), "int")
            + " = 16",
            cell(at(*p, "initial_lr"), "sci") + " / " + cell(at(*p, "weight_decay"), "sci"),
            "Update cosine to " + cell(at(*p, "final_lr"), "sci"),
            "BF16 autocast; FP32 loss",
        ]
        body.append(" & ".join(vals) + r" \\")
    b = ["training", "B7-512"]
    vals = [
        "B7-512",
        cell(at(*b, "recorded_config", "fit", "epochs"), "int")
        + " planned / "
        + cell(at(*b, "completed_epochs"), "int")
        + " completed",
        "8 $\\times$ 4 = " + cell(at("implementation_constants", "fullb_effective_batch"), "int"),
        cell(at(*b, "recorded_config", "fit", "lr"), "sci")
        + " backbone; "
        + cell(at(*b, "recorded_config", "fit", "head_lr"), "sci")
        + " head / "
        + cell(at(*b, "recorded_config", "recipe", "wd"), "sci"),
        "10\\% warmup; cosine to $10^{-6}$",
        "BF16; FP32 residual/head safeguards",
    ]
    body.append(" & ".join(vals) + r" \\")
    d = ["training", "DINOv2 member"]
    vals = [
        "DINOv2 member",
        cell(at(*d, "completed_epochs"), "int") + " completed",
        "16 $\\times$ 2 = " + cell(at("implementation_constants", "fullb_effective_batch"), "int"),
        cell(at(*d, "recorded_config", "fit", "lr"), "sci")
        + " backbone; "
        + cell(at(*d, "recorded_config", "fit", "head_lr"), "sci")
        + " head / "
        + cell(at(*d, "recorded_config", "recipe", "wd"), "g"),
        "10\\% warmup; cosine to $10^{-6}$",
        "BF16; FP32 head safeguards",
    ]
    body.append(" & ".join(vals) + r" \\")
    body.append(
        "ITUNE & No weight updates & FP32 batch 1 per view & Not applicable & Source calibration only & FP32 locked inference \\\\"
    )
    tabular(
        "tables/training_recipe.tex",
        "Training implementation. All weight training uses AdamW and Smooth L1. Batch is microbatch $\\times$ accumulation. Code settings for Stage 1/Paper are not recovered execution logs.",
        "tab:recipe",
        ["Stage", "Epochs", "Batch", "LR / weight decay", "Schedule", "Precision"],
        body,
        spec="p{1.1cm}p{2.1cm}p{2.5cm}p{3.0cm}p{2.7cm}p{2.8cm}",
        size="scriptsize",
        note=r"Stage 1 original batch default is 32; portable YAML uses 8. Paper original epoch default is 20; original README gives a 15-epoch example. Neither proves the saved checkpoint\textquotesingle s invocation. Actual historical epochs/batch are not recorded. A/I activation checkpointing is enabled. B7-512 uses frozen BN statistics and selects raw versus EMA on Vselect. ITUNE averages member scores before ordinal decoding.",
    )
    body = [
        r"Stage 1 & Same EyePACS validation split as checkpoint selection; NM & Single view in code & Not recorded \\",
        r"Paper & APTOS fold 0, mean of original/H/V scores; NM & Three views for source selection; single view for locked external & No EMA in code \\",
        r"A & Pooled three-source validation; NM & Single view for source and locked external & No EMA \\",
        r"I & Pooled I-snapshot validation; NM & Single view for source and locked external & No EMA \\",
        r"B7-512 & Separate FULLB Vcal; exact coordinate QWK search & Single; D4 rejected unless source gain $\geq0.002$ & Raw/EMA tested; raw selected \\",
        r"DINOv2 member & Raw scores enter ITUNE, which has its own Vcal decoder & Eight D4 views; source-selected before ITUNE & Epoch 1 EMA selected \\",
        r"ITUNE & Vcal: average of 16 source-stratified patient-bootstrap NM vectors & A/I/B7 single; DINOv2 eight D4 views & Uses fixed member checkpoints \\",
    ]
    tabular(
        "tables/decoding_tta.tex",
        "Cutoff sources, views and EMA. NM means Nelder--Mead QWK optimization. The B7-512 cutoff optimizer is a different recorded algorithm.",
        "tab:tta",
        ["Pipeline", "Cutoff source / algorithm", "Test-time augmentation (TTA)", "EMA"],
        body,
        spec="p{1.2cm}p{5.4cm}p{5.4cm}p{2.2cm}",
        size="scriptsize",
    )
    captions = {
        "paper": "Original Paper training transforms. Stage 1 uses the same list except that it omits vertical flip. Crop/CLAHE occur before these transforms.",
        "ai": "A/I augmentation on the preprocessed cache. Output is 600 pixels for A and 768 for I. The listed order is the code order.",
        "fullb": "FULLB B7-512 custom augmentation after crop, CLAHE and AREA resize. Randomness is keyed by seed/epoch/occurrence position, not image ID.",
    }
    for kind, table in impl["augmentation_tables"].items():
        tabular(
            "tables/augmentation_" + kind + ".tex",
            captions[kind],
            "tab:aug" + kind,
            table["headers"],
            [" & ".join(r) + r" \\" for r in table["rows"]],
            spec="p{3.3cm}p{9.2cm}r",
            size="scriptsize" if kind == "fullb" else "small",
        )


def make_charts(allrows, impl):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )

    def finish(fig, name):
        p = HERE / "figures" / name
        fig.savefig(p, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
        OUTPUTS.append("figures/" + name)

    fig, axs = plt.subplots(2, 2, figsize=(10, 6.0), sharey=True)
    for ax, (panel, _, label, _) in zip(axs.flat, PANELS):
        rr = [r for r in allrows if r["panel"] == panel]
        x = np.arange(5)
        v = np.array([r["qwk"] for r in rr])
        lo = np.array([resolve(r["ci_refs"]["qwk"][0]) for r in rr])
        hi = np.array([resolve(r["ci_refs"]["qwk"][1]) for r in rr])
        ax.bar(x, v, color=[COLORS[r["model"]] for r in rr], width=0.68)
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#242424", capsize=3, lw=1)
        ax.set_xticks(x, MODELS)
        ax.set_ylim(0, 1.02)
        ax.set_title(label + f" (N={rr[0]['n']:,})", loc="left", fontsize=10)
        ax.set_ylabel("QWK")
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        for i, val in enumerate(v):
            ax.text(i, hi[i] + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout(h_pad=2)
    finish(fig, "qwk_cohorts.pdf")
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.3))
    chosen = [r for r in allrows if r["panel"] == "MImg"]
    for ax, r in zip(axs.flat, chosen):
        cm = np.array(r["confusion"])
        norm = cm / cm.sum(1, keepdims=True)
        ax.pcolormesh(
            np.arange(6) - 0.5,
            np.arange(6) - 0.5,
            norm,
            vmin=0,
            vmax=1,
            cmap="Blues",
            rasterized=False,
        )
        ax.set_ylim(4.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xlabel("Predicted grade")
        ax.set_ylabel("Reference grade")
        ax.set_title(r["model"], color=COLORS[r["model"]], fontweight="bold")
        for i in range(5):
            for j in range(5):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if norm[i, j] > 0.55 else "#152438",
                    fontsize=9,
                )
    axs.flat[-1].axis("off")
    axs.flat[-1].text(
        0,
        0.75,
        "Audited Messidor-2 images\n\nCell labels: image counts\nColor: within-row proportion\n\nRows: reference ICDR 0–4\nColumns: predicted ICDR 0–4",
        va="top",
        linespacing=1.7,
    )
    fig.tight_layout()
    finish(fig, "confusion_messidor.pdf")
    fig, ax = plt.subplots(figsize=(9, 3.7))
    x = np.arange(5)
    width = 0.15
    for idx, r in enumerate(chosen):
        ax.bar(
            x + (idx - 2) * width,
            100 * np.array(r["recall"]),
            width,
            label=r["model"],
            color=COLORS[r["model"]],
        )
    ax.set_xticks(x, ["0: no DR", "1: mild", "2: moderate", "3: severe", "4: proliferative"])
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.17), frameon=False)
    fig.tight_layout()
    finish(fig, "class_recall.pdf")
    # Pure vector lineage: arrows mark inherited weights; dashed edges mark score fusion.
    fig, ax = plt.subplots(figsize=(10.3, 4.8))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5)
    ax.axis("off")
    nodes = {
        "Stage1": (0.2, 3.2, 1.65, 1.0, "Stage 1\nEyePACS pretrain\nB7 + CBAM, 600 px", "#E9EBEF"),
        "Paper": (2.45, 3.7, 1.95, 1.0, "Paper / ICMHI\nAPTOS fine-tune\n600 px", COLORS["Paper"]),
        "A": (
            2.45,
            1.95,
            1.95,
            1.0,
            "A: multi-source\n600 px, epoch 6\nEyePACS + APTOS + FGADR",
            COLORS["A"],
        ),
        "I": (4.95, 1.95, 1.8, 1.0, "I: fine-tune A\n768 px, epoch 5", COLORS["I"]),
        "B7": (
            7.25,
            1.95,
            2.0,
            1.0,
            "B7-512 / FULLB\nfine-tune I\n512 px, epoch 1 raw",
            COLORS["B7-512"],
        ),
        "DINO": (
            4.55,
            0.15,
            2.1,
            1.0,
            "DINOv2 member\n518 px, eight D4 views\nexisting locked weights",
            "#E8EBF1",
        ),
        "ITUNE": (
            7.4,
            0.1,
            2.7,
            1.2,
            "ITUNE: mean raw scores\nA + I + B7 + DINOv2\n0.25 per member\n16-bootstrap NM cutoffs",
            COLORS["ITUNE"],
        ),
    }
    for key, (x, y, w, h, label, col) in nodes.items():
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=.05,rounding_size=.08", fc=col, ec="white", lw=1
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=8,
            color="white" if key in ["Paper", "A", "I", "B7", "ITUNE"] else "#18233B",
        )

    def arrow(a, b, style="-", rad=0):
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops={
                "arrowstyle": "->",
                "color": "#405269",
                "lw": 1.3,
                "linestyle": style,
                "connectionstyle": f"arc3,rad={rad}",
            },
        )

    arrow((1.9, 3.8), (2.4, 4.15))
    arrow((1.7, 3.2), (2.4, 2.65))
    arrow((4.45, 2.45), (4.9, 2.45))
    arrow((6.8, 2.45), (7.2, 2.45))
    arrow((8.3, 1.9), (8.7, 1.35), "--")
    arrow((6.7, 0.65), (7.35, 0.65), "--")
    arrow((5.6, 1.9), (7.9, 1.35), "--")
    arrow((3.6, 1.9), (7.4, 1.0), "--", -0.2)
    ax.text(
        0.2,
        0.35,
        "Solid arrows: inherited grading weights\nDashed arrows: raw-score inputs to ITUNE",
        fontsize=8,
        color="#405269",
        linespacing=1.6,
    )
    finish(fig, "lineage.pdf")
    # Recorded source histories, no external feedback.
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    for ax, name in zip(axs[:2], ["A", "I"]):
        h = impl["training"][name]["history"]
        ax.plot([x["epoch"] for x in h], [x["mean_qwk"] for x in h], marker="o", color=COLORS[name])
        win = impl["training"][name]["selection"]
        ax.scatter(
            [win["epoch"]], [win["mean_qwk"]], s=90, facecolors="none", edgecolors="black", zorder=3
        )
        ax.set_title(name + ": source mean QWK")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("QWK")
        ax.grid(alpha=0.2)
    h = impl["training"]["B7-512"]["source_history"]
    axs[2].plot(
        [x["epoch"] for x in h],
        [x["raw_qwk"] for x in h],
        marker="o",
        label="Raw",
        color=COLORS["B7-512"],
    )
    axs[2].plot(
        [x["epoch"] for x in h], [x["ema_qwk"] for x in h], marker=".", label="EMA", color="#A8B6C8"
    )
    axs[2].set_title("B7-512: fixed-cutoff source QWK")
    axs[2].set_xlabel("Epoch")
    axs[2].grid(alpha=0.2)
    axs[2].legend(frameon=False)
    fig.tight_layout()
    finish(fig, "source_history.pdf")


if __name__ == "__main__":
    main()
