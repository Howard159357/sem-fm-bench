"""train.py — train one (backbone, adapt, shot, seed) run on Carinthia-S and append ONE row to results/raw_csv/.

    python train.py seed=0 backbone=resnet50 adapt=full_ft shot=full
    python train.py backbone=dinov2_vitb14 adapt=lora adapt.rank=16 shot=4 seed=1 shot_seed=1
    python train.py -m seed=0,1,2

Pipeline: data/carinthia.CarinthiaSeg (right crop, mask >= 128, reflect pad to the backbone's multiple; loss and
metrics only on valid pixels) -> adapt/<adapt>.build_segmentor -> AdamW + warmup/cosine, BCE+Dice -> best-val
(macro Dice, classes 1/3/4) checkpoint -> test metrics via eval.py -> CSV row with seed, shot_seed, backbone, adapt,
shot, train GPU-hours, inference ms/img, trainable params. Checkpoints/logs go to $SEMI_AI_RUNS/sem-fm-bench/<run>/.

Schedule: `adapt.epochs` epochs, but at least `min_steps` optimizer steps (k-shot sets have 5-50 images, so the
epoch count is raised: 1-shot -> ~400 epochs of 1 step). Validation runs at most `max_evals` times per run, evenly
spaced in steps, plus at the end.

Model selection (`select_rule` CSV column): full shot -> `val_best` (best val macro Dice over the
run); k-shot -> `last` (the final checkpoint after the fixed step budget, so the 460 labelled val images are NOT used
to pick a few-shot model). For k-shot the val-best checkpoint is ALSO evaluated on test and written to
`appendix_csv` (results/raw_csv/segmentation_valselect.csv, select_rule=val_best) from the same run; the gap between
the two rows measures the selection leakage and is reported as a supplementary table only.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
import eval as ev  # noqa: E402
import preprocess as pp  # noqa: E402
from carinthia import CarinthiaSeg, kshot_items, load_index, load_split_items  # noqa: E402
from semfm_paths import RUNS  # noqa: E402


def set_seed(seed: int) -> None:
    import random

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build_model(cfg: DictConfig):
    """-> (model, n_trainable, params_note, param_groups or None (None = one AdamW group at adapt.lr))."""
    name, adapt, pre = cfg.backbone.name, cfg.adapt.name, bool(cfg.pretrained)
    if name.startswith("sam2"):                      # SAM2 arms (zero_shot / encoder_ft / lora + ablations): backbones/sam2.py
        from backbones.sam2 import build_from_cfg, count_trainable

        m, groups, note = build_from_cfg(cfg)
        rank_note = f";rank={cfg.adapt.rank}" if adapt == "lora" else ""
        return m, count_trainable(m), rank_note + note, groups
    if adapt == "full_ft":
        from adapt.full_ft import build_segmentor, count_trainable

        m = build_segmentor(name, pretrained=pre, seed=int(cfg.seed))     # seed picks the per-split MAE
        note = f";mae=mae_vitb16_carinthia_s{int(cfg.seed)}" if name == "mae_carinthia" else ""
        ld = cfg.adapt.get("layer_decay")
        if ld is not None:                                                # layer-wise lr decay (ViT arms only)
            from adapt.full_ft import VIT_FULL_FT, layer_decay_groups

            if name not in VIT_FULL_FT:
                raise ValueError(f"adapt.layer_decay is only defined for the ViT full_ft arms {VIT_FULL_FT}, not {name}")
            groups = layer_decay_groups(m, float(cfg.adapt.lr), float(cfg.adapt.weight_decay), float(ld))
            return m, count_trainable(m), note + f";layer_decay={float(ld)}", groups
        return m, count_trainable(m), note, None
    if adapt == "linear_head":
        from adapt.linear_head import build_segmentor, count_trainable

        m = build_segmentor(name, pretrained=pre)
        return m, count_trainable(m), "", None
    if adapt == "lora":
        from adapt.lora import build_segmentor, count_trainable

        rank = int(cfg.adapt.rank)
        alpha = None if cfg.adapt.get("alpha") is None else int(cfg.adapt.alpha)
        m = build_segmentor(name, rank=rank, alpha=alpha, dropout=float(cfg.adapt.get("dropout", 0.0)), pretrained=pre)
        return m, count_trainable(m), f";rank={rank};alpha={alpha if alpha is not None else 2 * rank}", None
    raise NotImplementedError(f"adapt={adapt} not implemented for backbone {name}")


def forward_model(model, x, mask=None):
    """model(x), or model(x, mask=...) for arms that consume the truth mask (SAM2 oracle-prompt ablation only)."""
    return model(x, mask=mask) if getattr(model, "needs_mask", False) else model(x)


def variant_of(cfg: DictConfig) -> str:
    """CSV `variant` column: '' for an arm's main setting, else the ablation tag (SAM2 prompt / encoder / decoder)."""
    if str(cfg.backbone.name).startswith("sam2"):
        from backbones.sam2 import variant_from_cfg

        return variant_from_cfg(cfg)
    if cfg.adapt.name == "full_ft" and cfg.adapt.get("layer_decay") is not None:   # layer-wise lr decay tag
        return f"ld{float(cfg.adapt.layer_decay):g}"
    return ""


def trainable_state(model) -> dict:
    """state_dict restricted to trainable parameters (+ all buffers) — a linear probe / LoRA checkpoint is then
    ~3 MB instead of the 343 MB frozen ViT. Full fine-tuning keeps everything. Load with strict=False."""
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    buffers = {n for n, _ in model.named_buffers()}
    sd = model.state_dict()
    if names == set(dict(model.named_parameters())):
        return sd
    return {k: v for k, v in sd.items() if k in names or k in buffers}


def load_state(model, path: Path, device) -> None:
    missing, unexpected = model.load_state_dict(torch.load(path, map_location=device), strict=False)
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    bad = [m for m in missing if m not in frozen] + list(unexpected)
    if bad:
        raise RuntimeError(f"checkpoint {path} does not match the model: {bad[:5]}")


def autocast(device, amp: bool):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda")


@torch.no_grad()
def predict(model, loader, device, amp: bool):
    """Yield (id, cls, pred_bool_cropped, gt_bool_cropped) per image, predictions cropped back to the valid area."""
    model.eval()
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with autocast(device, amp):
            logits = forward_model(model, x, batch["mask"].to(device) if getattr(model, "needs_mask", False) else None)
        probs = torch.sigmoid(logits.float()).cpu()
        for i in range(x.shape[0]):
            valid = batch["valid"][i, 0]
            h, w = int(valid.any(dim=1).sum()), int(valid.any(dim=0).sum())
            pred = pp.unpad(probs[i, 0], h, w).numpy() > 0.5
            gt = pp.unpad(batch["mask"][i, 0], h, w).numpy() > 0.5
            yield batch["id"][i], batch["cls"][i], pred, gt


def evaluate(model, loader, device, amp: bool, tol: float) -> tuple[dict, list[dict], float]:
    recs = []
    t0 = time.perf_counter()
    for iid, cls, pred, gt in predict(model, loader, device, amp):
        m = ev.segmentation_metrics(pred, gt, tol=tol)
        m["cls"], m["image"] = cls, iid
        recs.append(m)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_infer = (time.perf_counter() - t0) / max(len(recs), 1) * 1000  # ms/img incl. metrics (upper bound)
    agg = ev.aggregate_by_class(recs, macro_classes=ev.MAIN_MACRO_CLASSES, clean_classes=ev.CLEAN_CLASSES)
    return agg, recs, t_infer


@torch.no_grad()
def time_inference(model, sample: torch.Tensor, device, amp: bool, n: int = 20) -> float:
    model.eval()
    x = sample.to(device)
    for _ in range(3):
        with autocast(device, amp):
            model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        with autocast(device, amp):
            model(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def run_name_of(cfg: DictConfig) -> str:
    base = f"{cfg.backbone.name}_{cfg.adapt.name}_{cfg.shot}_s{cfg.seed}"
    if str(cfg.shot) != "full":
        base += f"_ss{cfg.shot_seed}"
    if cfg.adapt.name == "lora" and int(cfg.adapt.rank) != 8:
        base += f"_r{cfg.adapt.rank}"
    v = variant_of(cfg)
    if v:
        base += "_" + v.replace("+", "_")
    return base


def schedule(n_train: int, batch_size: int, epochs: int, min_steps: int, max_evals: int) -> tuple[int, int, int, int]:
    """-> (effective batch size, steps per epoch, effective epochs, eval-every-N-steps)."""
    bs = max(1, min(batch_size, n_train))
    spe = n_train // bs if n_train >= bs else 1          # drop_last when the set is larger than one batch
    ep = max(epochs, math.ceil(min_steps / spe))
    total = spe * ep
    every = max(spe, math.ceil(total / max(max_evals, 1)))
    return bs, spe, ep, every


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    from torch.utils.data import DataLoader

    set_seed(int(cfg.seed))
    dev = str(cfg.get("device", "auto"))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev)
    run_name = run_name_of(cfg)
    run_dir = RUNS / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg), encoding="utf-8")
    log = open(run_dir / "train.log", "a", encoding="utf-8")

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True); log.write(s + "\n"); log.flush()

    index = load_index()
    if str(cfg.shot) == "full":
        train_items = load_split_items(cfg.split, "train", index)
    else:
        train_items = kshot_items(f"kshot_{Path(cfg.split).stem}.json", int(cfg.shot), int(cfg.shot_seed), index)
    val_items = load_split_items(cfg.split, "val", index)
    test_items = load_split_items(cfg.split, "test", index)
    if cfg.get("limit_items"):   # CPU smoke tests only
        n = int(cfg.limit_items)
        train_items, val_items, test_items = train_items[:n], val_items[:n], test_items[:n]
    # Backbones that need small micro-batches (SAM2-L @ 1024) set backbone.batch_size x backbone.grad_accum; the schedule
    # (steps, epochs, min_steps) is defined on the EFFECTIVE batch so every arm sees the same step budget.
    micro_bs, accum = int(cfg.backbone.get("batch_size", cfg.batch_size)), int(cfg.backbone.get("grad_accum", 1))
    zero_shot = str(cfg.adapt.name) == "zero_shot"
    bs, spe, epochs, eval_every = schedule(len(train_items), micro_bs * accum, int(cfg.adapt.epochs), int(cfg.min_steps), int(cfg.max_evals))
    if zero_shot:
        spe, epochs, eval_every = 0, 0, 0
    micro_bs = max(1, min(micro_bs, len(train_items)))
    say(f"run {run_name} | device {device} | train {len(train_items)} val {len(val_items)} test {len(test_items)} "
        f"| bs {bs} (micro {micro_bs} x accum {accum}) steps/epoch {spe} epochs {epochs} total {spe * epochs} eval every {eval_every} steps")

    pm, cache = int(cfg.backbone.pad_multiple), bool(cfg.get("cache_in_ram", False))
    t0 = time.perf_counter()
    train_ds = CarinthiaSeg(train_items, pm, train=True, seed=int(cfg.seed), cache=cache)
    val_ds, test_ds = CarinthiaSeg(val_items, pm, cache=cache), CarinthiaSeg(test_items, pm, cache=cache)
    if cache:
        say(f"cache {(train_ds.cache_bytes() + val_ds.cache_bytes() + test_ds.cache_bytes()) / 2**30:.2f} GiB in {time.perf_counter() - t0:.1f} s")
    dl = dict(num_workers=int(cfg.num_workers), pin_memory=device.type == "cuda", persistent_workers=False)
    train_dl = DataLoader(train_ds, batch_size=micro_bs, shuffle=True, drop_last=len(train_items) >= micro_bs, **dl)
    val_dl = DataLoader(val_ds, batch_size=micro_bs, shuffle=False, **dl)
    test_dl = DataLoader(test_ds, batch_size=micro_bs, shuffle=False, **dl)

    model, n_trainable, params_note, groups = build_model(cfg)
    model.to(device)
    say(f"trainable params {n_trainable:,}")
    from adapt.full_ft import bce_dice_loss

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(groups if groups else trainable or [torch.nn.Parameter(torch.zeros(1))],
                            lr=float(cfg.adapt.lr), weight_decay=float(cfg.adapt.weight_decay))
    total = spe * epochs
    warm = max(1, int(round(float(cfg.warmup_frac) * total)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    amp = bool(cfg.amp) and device.type == "cuda"

    best, best_step, step, last_eval = -1.0, -1, 0, 0
    ckpt, last_ckpt = run_dir / "best.pt", run_dir / "last.pt"
    kshot = str(cfg.shot) != "full"
    epoch_times = []
    t_train = time.perf_counter()

    def opt_step():
        nonlocal step
        torch.nn.utils.clip_grad_norm_(trainable, 5.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1

    for epoch in range(epochs):
        model.train()
        losses = []
        t_ep = time.perf_counter()
        n_micro = 0
        opt.zero_grad(set_to_none=True)
        for batch in train_dl:
            x, y, v = (batch[k].to(device, non_blocking=True) for k in ("image", "mask", "valid"))
            with autocast(device, amp):
                logits = forward_model(model, x, y if getattr(model, "needs_mask", False) else None)
            loss = bce_dice_loss(logits.float(), y, v)
            (loss / accum).backward()
            n_micro += 1
            losses.append(loss.item())
            if n_micro % accum == 0:
                opt_step()
        if n_micro % accum:            # leftover micro-batches at the end of the epoch still make one step
            opt_step()
        epoch_times.append(time.perf_counter() - t_ep)
        msg = f"epoch {epoch + 1}/{epochs} step {step} loss {np.mean(losses):.4f} lr {sched.get_last_lr()[0]:.2e} ({epoch_times[-1]:.1f} s)"
        if step - last_eval >= eval_every or epoch + 1 == epochs:
            last_eval = step
            agg, _, _ = evaluate(model, val_dl, device, amp, float(cfg.bf1_tol_px))
            score = agg["macro"]["dice"]
            msg += f" | val Dice macro {score:.4f} IoU {agg['macro']['iou']:.4f} fpr_clean {agg['fpr_clean']:.3f}"
            if score > best:
                best, best_step = score, step
                torch.save(trainable_state(model), ckpt)
                msg += " *"
            say(msg)
        elif (epoch + 1) % max(1, epochs // 20) == 0:
            say(msg)
    gpu_hours = (time.perf_counter() - t_train) / 3600
    if zero_shot:                      # no training: val pass only to fill val_dice_macro; train_gpu_hours stays 0
        agg, _, _ = evaluate(model, val_dl, device, amp, float(cfg.bf1_tol_px))
        best, best_step, gpu_hours = agg["macro"]["dice"], 0, 0.0
        say(f"zero-shot | val Dice macro {best:.4f} IoU {agg['macro']['iou']:.4f} fpr_clean {agg['fpr_clean']:.3f}")
    else:
        torch.save(trainable_state(model), last_ckpt)
        say(f"train time {gpu_hours * 3600:.0f} s | mean epoch {np.mean(epoch_times):.1f} s | best val Dice {best:.4f} at step {best_step}")

    if bool(cfg.timing_only):
        say(f"TIMING {run_name}: {gpu_hours:.3f} GPU-h, {np.mean(epoch_times):.1f} s/epoch (no CSV row written)")
        log.close()
        return

    sample = next(iter(test_dl))["image"][:1]
    ms = time_inference(model, sample, device, amp) if device.type == "cuda" else float("nan")
    per_dir = REPO / cfg.per_image_dir
    per_dir.mkdir(parents=True, exist_ok=True)

    def test_and_write(state_path: Path | None, rule: str, sel_step: int, out_csv: Path, suffix: str) -> dict:
        if state_path is not None:
            load_state(model, state_path, device)
        agg, recs, _ = evaluate(model, test_dl, device, amp, float(cfg.bf1_tol_px))
        tags = {"run_id": run_name, "seed": int(cfg.seed), "shot_seed": int(cfg.shot_seed) if kshot else -1,
                "backbone": cfg.backbone.name, "adapt": cfg.adapt.name, "shot": str(cfg.shot), "select_rule": rule,
                "variant": variant_of(cfg), "bf1_tol_px": float(cfg.bf1_tol_px),
                "params": f"epochs={epochs};steps={total};bs={bs};lr={cfg.adapt.lr};select_step={sel_step}{params_note}",
                "val_dice_macro": round(best, 4), "train_gpu_hours": round(gpu_hours, 3), "select_cpu_s": 0.0,
                "infer_ms_per_img": round(ms, 2), "trainable_params": n_trainable}
        row = ev.write_run_row(out_csv, tags, agg)
        with open(per_dir / f"{run_name}{suffix}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
        (run_dir / f"test_metrics{suffix}.json").write_text(json.dumps(dict(row), indent=1, default=str), encoding="utf-8")
        say(f"TEST[{rule}] {run_name}: IoU macro {row['iou_macro']:.4f} Dice {row['dice_macro']:.4f} BF1 {row['bf1_macro']:.4f} "
            f"ASSD {row['assd_macro']:.2f} fpr_clean {row['fpr_clean']:.3f} | {gpu_hours:.2f} GPU-h | {ms:.1f} ms/img | select step {sel_step}")
        return row

    if zero_shot:   # nothing trained, nothing selected
        test_and_write(None, "none", 0, REPO / cfg.out_csv, "")
    elif kshot:   # main table: last checkpoint (no val selection); supplementary: val-best from the same run
        test_and_write(last_ckpt, "last", step, REPO / cfg.out_csv, "")
        test_and_write(ckpt, "val_best", best_step, REPO / cfg.appendix_csv, "_valbest")
    else:
        test_and_write(ckpt, "val_best", best_step, REPO / cfg.out_csv, "")
    if not bool(cfg.save_checkpoint):
        ckpt.unlink(missing_ok=True); last_ckpt.unlink(missing_ok=True)
    log.close()


if __name__ == "__main__":
    main()
