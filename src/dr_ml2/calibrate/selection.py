"""Nested source selection from ITUNE; score IO is supplied by the caller."""

import time
import numpy as np
import pandas as pd
from pathlib import Path
from dr_ml2.runtime import read, save, sha, csv, status, group_keys, fold, deadline
from .itune import fit_all, rank, learn, mean_qwk


def align(frame, scores):
    assert not scores.duplicated(["source", "id"]).any()
    idx = pd.MultiIndex.from_frame(scores[["source", "id"]])
    positions = idx.get_indexer(pd.MultiIndex.from_frame(frame[["source", "id"]]))
    assert np.all(positions >= 0), "Missing source predictions"
    aligned = scores.iloc[positions]
    assert np.array_equal(aligned.grade.to_numpy(), frame.grade.to_numpy())
    values = aligned.score.to_numpy(float)
    assert np.isfinite(values).all()
    return values


def select(input_dir, output_dir, streams):
    global WORK
    WORK = Path(output_dir)
    WORK.mkdir(parents=True, exist_ok=True)
    input_dir = Path(input_dir)
    identity = {str(p.relative_to(input_dir)): sha(p) for p in input_dir.rglob("*.csv")}
    identity["streams"] = streams
    identity["implementation_sha256"] = {
        str(p.name): sha(p) for p in (Path(__file__), Path(__file__).with_name("itune.py"))
    }
    if (WORK / "inputs.json").exists():
        if read(WORK / "inputs.json") != identity:
            raise ValueError("Changed source-selection inputs")
    else:
        save(WORK / "inputs.json", identity)
    if (WORK / "LOCK.json").exists():
        return read(WORK / "LOCK.json")
    sel = load_frame(input_dir / "evaluation_select.csv")
    cal = load_frame(input_dir / "cal.csv")
    sm = matrix(sel, streams, "select", input_dir)
    cm = matrix(cal, streams, "cal", input_dir)
    sf = fold(group_keys(sel))
    cf = fold(group_keys(cal))
    si = fold(group_keys(sel), 43)
    ci = fold(group_keys(cal), 43)
    all_oof = {}
    nested = np.zeros(len(sel), int)
    fold_results = []

    def subset(m, t):
        return {k: v[t] for k, v in m.items()}

    # Saved predictions are reusable CPU boundaries. They include input/code identity.
    for outer in range(3):
        deadline()
        ct = cf != outer
        st = sf != outer
        test = ~st
        checkpoint = WORK / f"source_cv/outer{outer}.json"
        if checkpoint.exists():
            out = read(checkpoint)
        else:
            outer_predictions = fit_all(
                cal.loc[ct], subset(cm, ct), sel.loc[test], subset(sm, test), streams
            )
            inner_oof = {k: np.zeros(st.sum(), int) for k in outer_predictions}
            indices = np.flatnonzero(st)
            for inner in range(3):
                ctrain = ct & (ci != inner)
                stest = st & (si == inner)
                if not stest.any():
                    continue
                preds = fit_all(
                    cal.loc[ctrain], subset(cm, ctrain), sel.loc[stest], subset(sm, stest), streams
                )
                loc = np.isin(indices, np.flatnonzero(stest))
                for k, p in preds.items():
                    inner_oof[k][loc] = p
            winner, table = rank(sel.loc[st], inner_oof, streams)
            out = dict(
                outer=outer,
                inner_winner=winner,
                inner_ranking=table,
                outer_predictions=outer_predictions,
                outer_select_n=int(test.sum()),
                cal_fit_n=int(ct.sum()),
                outer_mean_source_qwk=mean_qwk(sel.loc[test], outer_predictions[winner])[0],
            )
            save(checkpoint, out)
        for k, p in out["outer_predictions"].items():
            if k not in all_oof:
                all_oof[k] = np.zeros(len(sel), int)
            all_oof[k][test] = p
        nested[test] = out["outer_predictions"][out["inner_winner"]]
        fold_results.append({k: v for k, v in out.items() if k != "outer_predictions"})
        status(f'Nested source fold {outer+1}/3 committed; inner winner={out["inner_winner"]}.')
    winner, table = rank(sel, all_oof, streams)
    provider, decoder = winner.split("::")
    policy = learn(cal, cm, provider, decoder)
    # No target scores have been loaded or generated above this boundary.
    lock = dict(
        candidate=winner,
        policy=policy,
        streams=streams,
        selection_ranking=table,
        nested_selection_procedure=dict(
            mean_source_qwk=mean_qwk(sel, nested)[0],
            per_source=mean_qwk(sel, nested)[1],
            folds=fold_results,
        ),
        final_candidate_oof=dict(
            mean_source_qwk=mean_qwk(sel, all_oof[winner])[0],
            per_source=mean_qwk(sel, all_oof[winner])[1],
            qualification="maximized source criterion, not an unbiased performance estimate",
        ),
        source_evaluation_n=len(sel),
        calibration_n=len(cal),
        locked_time=time.time(),
        external_started=False,
        input_sha256={str(p.relative_to(input_dir)): sha(p) for p in input_dir.rglob("*.csv")},
    )
    audit = sel[["id", "source", "patient", "grade"]].copy()
    audit["outer_fold"] = sf
    audit["inner_fold"] = si
    audit["nested_selected_pred"] = nested
    for k, p in all_oof.items():
        audit[k] = p
    csv(WORK / "source_oof_predictions.csv", audit)
    csv(
        WORK / "source_calibration_folds.csv",
        cal[["id", "source", "patient", "grade"]].assign(outer_fold=cf, inner_fold=ci),
    )
    save(WORK / "LOCK.json", lock)
    status(
        f'ONE source policy locked: {winner}; ITUNE/LOCK.json sha256={sha(WORK/"LOCK.json")}; nested mean-source QWK={lock["nested_selection_procedure"]["mean_source_qwk"]:.6f}.'
    )
    return lock


def load_frame(path):
    return pd.read_csv(path, dtype={"id": str, "patient": str, "source": str})


def matrix(frame, streams, split, input_dir):
    return {name: align(frame, load_frame(input_dir / name / (split + ".csv"))) for name in streams}
