"""Derive a compact Markdown view from the shipped locked numbers."""

import argparse
from pathlib import Path
from dr_ml2.runtime import read


def render(root):
    it = read(root / "itune_locked.json")
    lines = [
        "| Panel | N | Paper QWK | I QWK | B7 QWK | ITUNE QWK [95% CI] |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for p in [
        "messidor/published/full/images",
        "messidor/published/full/complete_exams",
        "ddr/published/common_restricted/images",
        "idrid/published/common_restricted/images",
        "maples/published/full/images",
        "maples/published_test/full/images",
    ]:
        d = it["panels"][p]
        v = d["ITUNE"]
        ci = v["intervals"]["QWK"]
        lines.append(
            f'| {p} | {v["n"]} | {d["Paper"]["qwk"]:.4f} | {d["I"]["qwk"]:.4f} | {d["B7"]["qwk"]:.4f} | {v["qwk"]:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] |'
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output")
    a = p.parse_args()
    text = render(Path(__file__).resolve().parents[1] / "results")
    if a.output:
        dest = Path(a.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
    else:
        print(text, end="")
