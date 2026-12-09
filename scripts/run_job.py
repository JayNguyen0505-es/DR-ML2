"""Detached-stage finalizer: resumable stage, automatic report and DONE marker."""

import argparse
import time
import traceback
from pathlib import Path
from dr_ml2.runtime import load_config, save

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["stage1", "stage2", "a", "i", "b7", "infer"], required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--report", required=True)
    a = p.parse_args()
    started = time.time()
    config = load_config(a.config)
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    try:
        if a.stage == "infer":
            from dr_ml2.evaluate.infer import run

            run(config)
        else:
            from dr_ml2.train.run import run_stage

            run_stage(a.stage, config)
        save(
            a.report,
            dict(stage=a.stage, status="complete", seconds=time.time() - started, config=config),
        )
        (out / "JOB_DONE").touch()
    except BaseException as error:
        save(
            a.report,
            dict(
                stage=a.stage,
                status="failed",
                seconds=time.time() - started,
                error=repr(error),
                traceback=traceback.format_exc(),
                config=config,
            ),
        )
        raise
