"""Fixed compact schedule; committed effective batches and exact state continuation."""

import gc
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from dr_ml2.runtime import configure_device, seed_all, amp, sha, save_json, status
from dr_ml2.recipes import MODELS
from dr_ml2.models.compact import create, score, groups
from dr_ml2.models.transfer import packed_to_cuda
from dr_ml2.data.compact import Images, Occurrences, loader, views
from dr_ml2.evaluate.metrics import ranking
from .early_stop import stopping

DEVICE = "cpu"


def setup(seed):
    seed_all(seed)


def check_memory():
    pass


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.pth")
    torch.save(payload, temp)
    with temp.open("rb") as f:
        import os

        os.fsync(f.fileno())
    temp.replace(path)


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if DEVICE == "cuda" else None,
    )


def restore_rng(r):
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["torch"])
    if DEVICE == "cuda":
        torch.cuda.set_rng_state_all(r["cuda"])


class EMA:
    def __init__(self, net):
        self.n = 0
        self.shadow = {k: v.detach().clone() for k, v in net.state_dict().items()}

    @torch.no_grad()
    def update(self, net):
        self.n += 1
        d = min(0.999, (1 + self.n) / (10 + self.n))
        parameters = set(dict(net.named_parameters()))
        for k, v in net.state_dict().items():
            if k in parameters and v.is_floating_point():
                self.shadow[k].lerp_(v, 1 - d)
            else:
                self.shadow[k].copy_(v)


@torch.inference_mode()
def predict(net, name, frame, size, pre, policy="single", workers=2):
    net.eval()
    scores = []
    for x, _, _ in loader(Images(frame, size, pre), workers=workers, batch=1):
        x = x.to(DEVICE).contiguous(memory_format=torch.channels_last)
        value = torch.stack([score(net(v), name) for v in views(x, policy)]).mean(0)
        if not torch.isfinite(value).all():
            raise FloatingPointError("Nonfinite FP32 predictions")
        scores.extend(value.cpu().tolist())
        check_memory()
    return np.asarray(scores, dtype=np.float64)


def cpu_state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def run(config):
    global DEVICE
    DEVICE = configure_device(config)
    c = config["fit"]
    name = c["model"]
    size = c["size"]
    epochs = c["epochs"]
    batch = c["batch"]
    key = name
    assert sha(Path(c["initializer"])) == c["initializer_sha256"], "Changed frozen initializer"
    setup(42)
    torch.backends.cudnn.benchmark = False
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        return
    cfg = dict(
        model=name,
        seed=42,
        recipe={**MODELS[name], "pre": c["pre"]},
        fit=c,
        train_sha256=sha(config["train_manifest"]),
        select_sha256=sha(config["select_manifest"]),
        microbatch=batch,
        effective=32,
        initializer_sha256=sha(c["initializer"]),
        torch=torch.__version__,
    )
    if (out / "config.json").exists():
        assert json.loads((out / "config.json").read_text()) == cfg, "Changed fit identity"
    save_json(out / "config.json", cfg)
    train = pd.read_csv(config["train_manifest"], dtype={"id": str})
    val = pd.read_csv(config["select_manifest"], dtype={"id": str})
    net = create(name, size, checkpointing=c["checkpointing"])
    initial = torch.load(c["initializer"], map_location="cpu", mmap=True, weights_only=False)
    if "state" in initial:
        initial = initial["state"]
    net.load_state_dict(initial, strict=True)
    del initial
    net = packed_to_cuda(net) if DEVICE == "cuda" else net.to(DEVICE)
    pg = groups(net, name, 0)
    for g in pg:
        ishead = math.isclose(g["lr"], MODELS[name]["head_lr"][0])
        g["lr"] = c["head_lr"] if ishead else c["lr"]
    opt = torch.optim.AdamW(pg, betas=(0.9, 0.999), foreach=True)
    counts = train.groupby(["source", "grade"]).size()
    z = {s: sum(np.sqrt(v) for v in counts.loc[s]) for s in train.source.unique()}
    weights = [
        1 / (len(z) * z[r.source] * math.sqrt(counts.loc[r.source, r.grade]))
        for r in train.itertuples()
    ]
    sampler = Occurrences(weights, 42, multiplier=2.0)
    nupdates = math.ceil(len(train) * 2 / 32)
    total = nupdates * epochs
    warm = max(1, int(total * 0.1))

    def factor(step, lr):
        if step < warm:
            return (step + 1) / warm
        f = min(1.0, (step - warm) / max(1, total - warm))
        return 1e-6 / lr + (1 - 1e-6 / lr) * 0.5 * (1 + math.cos(math.pi * f))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, [lambda u, lr=g["lr"]: factor(u, lr) for g in opt.param_groups]
    )
    ema = EMA(net)
    epoch = updates = 0
    history = []
    best = None
    loss_sum = seen = 0
    epoch_train_seconds = 0.0
    latest = out / "latest.pth"
    if latest.exists():
        r = torch.load(latest, map_location="cpu", mmap=True, weights_only=False)
        assert r["config"] == cfg
        net.load_state_dict(r["model"])
        opt.load_state_dict(r["optimizer"])
        scheduler.load_state_dict(r["scheduler"])
        for k, v in r["ema"].items():
            ema.shadow[k].copy_(v)
        ema.n = r["ema_n"]
        sampler.load_state_dict(r["sampler"])
        restore_rng(r["rng"])
        epoch = r["epoch"]
        updates = r["updates"]
        history = r["history"]
        best = r["best"]
        loss_sum = r["loss_sum"]
        seen = r["seen"]
        epoch_train_seconds = r["epoch_train_seconds"]
        del r
        gc.collect()
    # Policy is separate from cfg so existing resumable state retains its identity.
    save_json(
        out / "early_stop_policy.json",
        dict(**stopping(history), planned_epochs=epochs, policy="source-QWK patience5 minimum7"),
    )
    dl = loader(
        Images(train, size, c["pre"], training=True, seed=42),
        sampler,
        workers=config.get("workers", 4),
        batch=batch,
    )

    def save():
        atomic_save(
            latest,
            dict(
                config=cfg,
                epoch=epoch,
                updates=updates,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                ema=ema.shadow,
                ema_n=ema.n,
                sampler=sampler.state_dict(),
                rng=rng_state(),
                history=history,
                best=best,
                loss_sum=loss_sum,
                seen=seen,
                epoch_train_seconds=epoch_train_seconds,
            ),
        )

    save()
    session_start = time.monotonic()
    session_images = 0
    last_clock = time.monotonic()
    while epoch < epochs and not stopping(history)["stop"]:
        if sampler.order is None or sampler.epoch != epoch:
            sampler.start_epoch(epoch)
            loss_sum = seen = 0
            epoch_train_seconds = 0.0
        net.train()
        for m in net.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
        opt.zero_grad(set_to_none=True)
        group = 0
        denominator = 0
        last_clock = time.monotonic()
        for x, y, index in dl:
            if group == 0:
                denominator = min(32, len(sampler))
            x = x.to(DEVICE).contiguous(memory_format=torch.channels_last)
            y = y.to(DEVICE)
            with amp(DEVICE, "bf16"):
                output = net(x)
            loss = torch.nn.functional.smooth_l1_loss(
                score(output, name), y.float(), reduction="sum"
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            (loss / denominator).backward()
            group += len(y)
            sampler.commit(len(y))
            loss_sum += float(loss.detach())
            seen += len(y)
            session_images += len(y)
            if group == denominator:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                ema.update(net)
                opt.zero_grad(set_to_none=True)
                group = 0
                updates += 1
                epoch_train_seconds += time.monotonic() - last_clock
                last_clock = time.monotonic()
                if updates % 25 == 0:
                    save()
                    elapsed = time.monotonic() - session_start
                    save_json(
                        out / "live.json",
                        dict(
                            epoch=epoch + 1,
                            epochs=epochs,
                            updates=updates,
                            cursor=sampler.cursor,
                            session_images=session_images,
                            session_seconds=elapsed,
                            images_per_second=session_images / max(1, elapsed),
                            train_seconds=epoch_train_seconds,
                            projected_epoch_train_hours=epoch_train_seconds
                            / max(1, seen)
                            * (len(train) * 2)
                            / 3600,
                        ),
                    )
                    if updates == 25:
                        status(
                            f"Compact {key} first-epoch timing sample: {session_images/max(1,elapsed):.2f} img/s; projected full train epoch {epoch_train_seconds/max(1,seen)*(len(train)*2)/3600:.2f}h; complete timing pending."
                        )
                        pass
                    print(
                        f"{key} epoch={epoch+1}/{epochs} updates={updates} cursor={sampler.cursor}",
                        flush=True,
                    )
                    last_clock = time.monotonic()
            check_memory()
        assert group == 0, "Incomplete optimizer group"
        save()
        validation_start = time.monotonic()
        atomic_save(
            out / f"epoch_{epoch+1:03d}.pth",
            dict(raw=net.state_dict(), config=cfg, epoch=epoch + 1),
        )
        raw = cpu_state(net)
        candidates = {}
        for variant, state in [("raw", raw), ("ema", ema.shadow)]:
            net.load_state_dict(state)
            s = predict(net, name, val, size, c["pre"])
            rank = ranking(val, s)
            pd.DataFrame(dict(id=val.id, source=val.source, grade=val.grade, score=s)).to_csv(
                out / f"e{epoch+1:03d}_{variant}.csv", index=False
            )
            candidates[variant] = list(rank)
            if best is None or rank > tuple(best["rank"]):
                best = dict(rank=list(rank), epoch=epoch + 1, variant=variant, size=size)
                atomic_save(
                    out / "best.pth",
                    dict(state=net.state_dict(), config=cfg, epoch=epoch + 1, variant=variant),
                )
                save_json(out / "selection.json", best)
        net.load_state_dict(raw)
        del raw
        validation_seconds = time.monotonic() - validation_start
        row = dict(
            epoch=epoch + 1,
            global_epoch=epoch + 1,
            updates=updates,
            seen=seen,
            loss=loss_sum / max(1, seen),
            candidates=candidates,
            train_seconds=epoch_train_seconds,
            validation_seconds=validation_seconds,
            epoch_seconds=epoch_train_seconds + validation_seconds,
            time=time.time(),
        )
        history.append(row)
        save_json(out / "history.json", history)
        status(
            f'Compact {key} epoch {epoch+1}/{epochs}: {row["epoch_seconds"]/3600:.3f} GPU-active h incl source validation; best source QWK={best["rank"][0]:.4f}.'
        )
        epoch += 1
        loss_sum = seen = 0
        epoch_train_seconds = 0.0
        save()
        pass
    stopped = stopping(history)
    assert len(history) == epochs or stopped["stop"]
    assert history[-1]["updates"] == len(history) * nupdates
    save_json(
        out / "completion.json",
        dict(
            **stopped,
            planned_epochs=epochs,
            reason=(
                "source QWK patience exhausted" if stopped["stop"] else "planned schedule complete"
            ),
            policy="source-QWK patience5 minimum7",
        ),
    )
    save_json(
        out / "timing.json",
        dict(
            epochs=len(history),
            planned_epochs=epochs,
            total_seconds=sum(r["epoch_seconds"] for r in history),
            history=history,
        ),
    )
    (out / "DONE").touch()
