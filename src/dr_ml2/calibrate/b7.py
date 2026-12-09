"""FULLB single/D4 source policy gate and independent Vcal cutoff fitting."""

from dr_ml2.calibrate.selection import align
from dr_ml2.evaluate.metrics import fit_cutoffs, ranking, describe
from dr_ml2.runtime import group_keys


def select_policy(selection, calibration, single, d4, cal_single, cal_d4):
    if set(selection.source) != {"APTOS", "EyePACS", "FGADR"} or set(calibration.source) != set(
        selection.source
    ):
        raise ValueError("Three source datasets required")
    if set(group_keys(selection)) & set(group_keys(calibration)):
        raise ValueError("Select/cal patient overlap")
    a = align(selection, single)
    b = align(selection, d4)
    ar = ranking(selection, a)
    br = ranking(selection, b)
    policy = "d4" if br[0] >= ar[0] + 0.002 else "single"
    c = align(calibration, cal_d4 if policy == "d4" else cal_single)
    cuts = fit_cutoffs(calibration.grade, c)
    return dict(
        policy=policy,
        single_rank=list(ar),
        d4_rank=list(br),
        cutoffs=cuts.tolist(),
        source_rank=list(ranking(selection, b if policy == "d4" else a)),
        calibration_fixed=describe(calibration.grade, c),
        calibration_fitted=describe(calibration.grade, c, cuts),
    )
