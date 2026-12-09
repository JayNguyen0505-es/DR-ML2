"""AMEND5: source-QWK patience five, gated by seven completed epochs."""


def stopping(history, patience=5, min_epochs=7):
    best = float("-inf")
    stale = 0
    for row in history:
        value = max(float(rank[0]) for rank in row["candidates"].values())
        if value > best:
            best = value
            stale = 0
        else:
            stale += 1
    return dict(
        stop=len(history) >= min_epochs and stale >= patience,
        stale_epochs=stale,
        patience=patience,
        min_epochs=min_epochs,
        best_mean_source_qwk=best if history else None,
        completed_epochs=len(history),
    )
