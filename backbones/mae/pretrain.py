"""backbones/mae/pretrain.py — in-domain MAE pre-training on Carinthia.

    python backbones/mae/pretrain.py --mode native              # run (resumes automatically from ckpt_last.pt)
    python backbones/mae/pretrain.py --mode native --smoke      # 3 epochs on 64 images, no export (speed / wiring check)
    python backbones/mae/pretrain.py --plot-only                # loss curve from the run's CSV -> results/figures/mae_loss.png
    touch ../../runs/sem-fm-bench/STOP                          # stop cleanly at the next epoch end (checkpoint first)

Recipe: all Carinthia images, mask ratio 0.75, patch 16, 1000 epochs or a 48 GPU-hour cap, ViT-B -> ../../weights/mae-carinthia.
Images: the 4,590 benchmark images (the audit-log anomaly excluded, same set as every split), right-cropped 476x480 as at
fine-tuning, decoded once and kept on the GPU as uint8 (1.0 GB), so augmentation runs on the GPU and the CPU is idle.
Labels are never read. Input modes (`--mode`):
  native  random 224x224 crops at native pixel scale (no resize) + h/v flips + 90-degree rotations   [default]
  rrc     standard MAE RandomResizedCrop (area 0.2-1, aspect 3/4-4/3) resized to 224 + h-flip
  full    whole image reflect-padded to 480x480 + flips/rotations (4.6x more tokens)
Recipe (MAE paper, ViT-B): AdamW betas (0.9, 0.95), weight decay 0.05 (not on biases / norms / tokens), base lr 1.5e-4
x batch/256, 40 warm-up epochs then cosine to 0, batch 256, bf16 autocast, norm_pix_loss, decoder 512-d x 8 blocks.
Checkpoints: $RUNS/mae_carinthia/ckpt_last.pt every `--ckpt-every` epochs (atomic replace; model + optimiser + epoch +
RNG), encoder snapshots enc_e{E}.pth every `--snapshot-every` epochs, per-epoch loss in loss.csv. On finish (1000
epochs or the GPU-hour cap): exported encoder -> $WEIGHTS/mae-carinthia/mae_vitb16_carinthia.pth (timm vit_base_patch16,
pos-embed for 480x480) + mae_vitb16_carinthia.json (config, epochs, final loss, sha256, git commit), loss CSV copied to
results/raw_csv/mae_pretrain_loss.csv and the loss figure to results/figures/mae_loss.png.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data"))
from backbones.mae.model import MAE, export_encoder  # noqa: E402
from semfm_paths import RUNS, WEIGHTS  # noqa: E402

OUT_DIR = RUNS / "mae_carinthia"
WEIGHT_DIR = WEIGHTS / "mae-carinthia"
EXPORT = WEIGHT_DIR / "mae_vitb16_carinthia.pth"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def benchmark_image_paths(split_seed: int | None = None) -> list[tuple[str, Path]]:
    """(id, image path), sorted by id. split_seed None: the 4,590 benchmark images (index minus
    data/annotation_anomalies.csv). split_seed s: only the TRAIN images of split A_seed{s}.json (its val and test
    images are excluded, so the seed's fine-tuning never evaluates on an image its MAE has seen)."""
    from carinthia import load_index, load_split_items

    index = load_index()
    if split_seed is not None:
        split = f"A_seed{split_seed}.json"
        train = load_split_items(split, "train", index)
        held = {it.image_id for part in ("val", "test") for it in load_split_items(split, part, index)}
        assert not held & {it.image_id for it in train}, f"{split}: train overlaps val/test"
        return sorted((it.image_id, it.image_path) for it in train)
    excl = {r["image"] for r in csv.DictReader(open(REPO / "data" / "annotation_anomalies.csv", newline="", encoding="utf-8"))}
    return sorted((i, it.image_path) for i, it in index.items() if i not in excl)


def export_path(split_seed: int | None) -> Path:
    return WEIGHT_DIR / ("mae_vitb16_carinthia.pth" if split_seed is None else f"mae_vitb16_carinthia_s{split_seed}.pth")


def load_images_u8(paths: list[Path], device) -> torch.Tensor:
    """(N, H, W) uint8 on `device`, right-cropped exactly as at fine-tuning (data/preprocess.load_image)."""
    from preprocess import load_image

    arr = np.stack([load_image(p) for p in paths])
    return torch.from_numpy(arr).to(device)


def _normalise(x01: torch.Tensor) -> torch.Tensor:
    x = x01[:, None].expand(-1, 3, -1, -1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def _flip_rot(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Per-sample random h-flip, v-flip and 90-degree rotation of square (B, S, S) tensors."""
    B = x.shape[0]
    r = torch.randint(0, 2, (B, 3), generator=gen, device="cpu")
    out = torch.empty_like(x)
    for i in range(B):
        t = x[i]
        if r[i, 0]:
            t = t.flip(-1)
        if r[i, 1]:
            t = t.flip(-2)
        if r[i, 2]:
            t = t.transpose(-1, -2)
        out[i] = t
    return out


def make_batch(imgs: torch.Tensor, idx: torch.Tensor, mode: str, size: int, gen: torch.Generator) -> torch.Tensor:
    """uint8 (N, H, W) on GPU -> normalised (B, 3, S, S) float32 for the given mode."""
    src = imgs[idx].float() / 255.0                                       # (B, H, W)
    B, H, W = src.shape
    if mode == "native":
        ys = torch.randint(0, H - size + 1, (B,), generator=gen)
        xs = torch.randint(0, W - size + 1, (B,), generator=gen)
        crops = torch.stack([src[i, ys[i]:ys[i] + size, xs[i]:xs[i] + size] for i in range(B)])
        return _normalise(_flip_rot(crops, gen))
    if mode == "rrc":
        out = []
        for i in range(B):
            for _ in range(10):
                area = H * W * float(torch.empty(1).uniform_(0.2, 1.0, generator=gen))
                ar = math.exp(float(torch.empty(1).uniform_(math.log(3 / 4), math.log(4 / 3), generator=gen)))
                w, h = int(round(math.sqrt(area * ar))), int(round(math.sqrt(area / ar)))
                if 0 < w <= W and 0 < h <= H:
                    break
            else:
                h, w = min(H, W), min(H, W)
            y0 = int(torch.randint(0, H - h + 1, (1,), generator=gen)); x0 = int(torch.randint(0, W - w + 1, (1,), generator=gen))
            c = F.interpolate(src[i, y0:y0 + h, x0:x0 + w][None, None], size=(size, size), mode="bicubic", align_corners=False)[0, 0]
            if torch.randint(0, 2, (1,), generator=gen):
                c = c.flip(-1)
            out.append(c.clamp(0, 1))
        return _normalise(torch.stack(out))
    if mode == "full":
        side = max(H, W)
        pad = F.pad(src[:, None], (0, side - W, 0, side - H), mode="reflect")[:, 0]
        if side != size:
            pad = F.interpolate(pad[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0]
        return _normalise(_flip_rot(pad, gen))
    raise ValueError(f"mode {mode!r}")


def param_groups(model: torch.nn.Module, wd: float) -> list[dict]:
    decay, no = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no if p.ndim <= 1 or n.endswith(".bias") or "token" in n or "pos" in n else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no, "weight_decay": 0.0}]


def lr_at(epoch_f: float, base: float, warm: int, total: int) -> float:
    if epoch_f < warm:
        return base * epoch_f / warm
    return base * 0.5 * (1 + math.cos(math.pi * (epoch_f - warm) / max(total - warm, 1)))


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def plot_loss(csv_path: Path, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    ep = [int(r["epoch"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot(ep, loss, color="#2a78d6", lw=1.8)
    ax.set_xlabel("epoch", color="#3b3a36"); ax.set_ylabel("reconstruction loss (masked patches,\nnormalised pixels)", color="#3b3a36")
    gh = float(rows[-1]["gpu_hours"]) if rows else 0.0
    ax.set_title(f"MAE (Carinthia) pre-training ({len(ep)} epochs, {gh:.1f} GPU-h)", color="#3b3a36", fontsize=10)
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160); fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("native", "rrc", "full"), default="native")
    ap.add_argument("--size", type=int, default=None, help="input side (default 224; 480 for --mode full)")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--max-gpu-hours", type=float, default=48.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--blr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--mask-ratio", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=None,
                    help="pre-train only on the train images of A_seed{N}.json (one MAE per split seed); "
                         "out dir mae_carinthia_s{N}, export mae_vitb16_carinthia_s{N}.pth. Omit = all 4,590 images")
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--snapshot-every", type=int, default=200)
    ap.add_argument("--out", type=Path, default=None, help="default $RUNS/mae_carinthia[_s{split_seed}]")
    ap.add_argument("--smoke", action="store_true", help="3 epochs, 64 images, separate out dir, no export")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args(argv)
    tag = "" if a.split_seed is None else f"_s{a.split_seed}"
    a.out = a.out or OUT_DIR.parent / f"mae_carinthia{tag}"
    if a.plot_only:
        print("wrote", plot_loss(a.out / "loss.csv", REPO / "results" / "figures" / f"mae_loss{tag}.png"))
        return 0
    size = a.size or (480 if a.mode == "full" else 224)
    if a.smoke:
        a.out, a.epochs, a.warmup, a.ckpt_every, a.snapshot_every = a.out.parent / "mae_carinthia_smoke", 3, 1, 1, 0
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)

    t0 = time.perf_counter()
    items = benchmark_image_paths(a.split_seed)
    if a.smoke:
        items = items[:64]
    imgs = load_images_u8([p for _, p in items], dev)
    n = imgs.shape[0]
    print(f"images {n} {tuple(imgs.shape[1:])} on {dev} ({imgs.numel() / 2**30:.2f} GiB) in {time.perf_counter() - t0:.1f} s", flush=True)

    model = MAE(img_size=size, mask_ratio=a.mask_ratio).to(dev)
    bs = min(a.batch, n)
    lr = a.blr * bs / 256
    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=lr, betas=(0.9, 0.95))
    steps_per_epoch = n // bs
    start_epoch, gpu_s = 0, 0.0
    ck = a.out / "ckpt_last.pt"
    cfg = dict(mode=a.mode, size=size, epochs=a.epochs, batch=bs, lr=lr, blr=a.blr, wd=a.wd, warmup=a.warmup,
               mask_ratio=a.mask_ratio, seed=a.seed, split_seed=a.split_seed, n_images=n, max_gpu_hours=a.max_gpu_hours,
               steps_per_epoch=steps_per_epoch)
    if ck.is_file():
        st = torch.load(ck, map_location=dev, weights_only=False)
        if st["cfg"]["mode"] != a.mode or st["cfg"]["size"] != size:
            raise SystemExit(f"{ck} was trained with mode={st['cfg']['mode']} size={st['cfg']['size']}; use another --out")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        start_epoch, gpu_s = st["epoch"], st["gpu_s"]
        gen.set_state(st["gen"]); torch.set_rng_state(st["torch_rng"])
        if dev.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"])
        print(f"resumed from {ck} at epoch {start_epoch} ({gpu_s / 3600:.2f} GPU-h)", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MAE ViT-B/16 mode={a.mode} size={size} | params {n_params:,} | batch {bs} lr {lr:.2e} | "
          f"{steps_per_epoch} steps/epoch x {a.epochs} epochs", flush=True)
    log_path = a.out / "loss.csv"
    new_log = not log_path.is_file() or start_epoch == 0
    logf = open(log_path, "w" if new_log else "a", newline="", encoding="utf-8")
    logw = csv.writer(logf)
    if new_log:
        logw.writerow(["epoch", "loss", "lr", "epoch_s", "gpu_hours"])

    def checkpoint(epoch: int) -> None:
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "gpu_s": gpu_s, "cfg": cfg,
                     "gen": gen.get_state(), "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state() if dev.type == "cuda" else None}, ck)

    stop_reason = "epochs"
    amp = dev.type == "cuda"
    epoch = start_epoch
    for epoch in range(start_epoch, a.epochs):
        model.train()
        te = time.perf_counter()
        perm = torch.randperm(n, generator=gen)
        losses = []
        for s in range(steps_per_epoch):
            for g in opt.param_groups:
                g["lr"] = lr_at(epoch + s / steps_per_epoch, lr, a.warmup, a.epochs)
            x = make_batch(imgs, perm[s * bs:(s + 1) * bs].to(dev), a.mode, size, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss, _, _ = model(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - te
        gpu_s += dt
        logw.writerow([epoch + 1, f"{np.mean(losses):.5f}", f"{opt.param_groups[0]['lr']:.3e}", f"{dt:.1f}", f"{gpu_s / 3600:.4f}"])
        logf.flush()
        done = epoch + 1
        if done % 10 == 0 or done <= 3 or a.smoke:
            print(f"epoch {done}/{a.epochs} loss {np.mean(losses):.4f} lr {opt.param_groups[0]['lr']:.2e} ({dt:.1f} s) | {gpu_s / 3600:.2f} GPU-h", flush=True)
        if a.snapshot_every and done % a.snapshot_every == 0 and not a.smoke:
            torch.save(export_encoder(model, 480), a.out / f"enc_e{done}.pth")
        stop_file = RUNS / "STOP"
        if stop_file.is_file():
            stop_reason = "STOP file"
        elif gpu_s / 3600 >= a.max_gpu_hours:
            stop_reason = "GPU-hour cap"
        if done % a.ckpt_every == 0 or stop_reason != "epochs" or done == a.epochs:
            checkpoint(done)
        if stop_reason != "epochs":
            print(f"stopping at epoch {done}: {stop_reason} (checkpoint {ck}); rerun the same command to resume", flush=True)
            logf.close()
            return 0
    logf.close()
    done = a.epochs
    print(f"finished {done} epochs in {gpu_s / 3600:.2f} GPU-h", flush=True)
    if a.smoke:
        return 0
    WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    exp = export_path(a.split_seed)
    torch.save(export_encoder(model, 480), exp)
    final_loss = float(list(csv.DictReader(open(log_path, newline="", encoding="utf-8")))[-1]["loss"])
    images = ("Carinthia-S split A_seed{} TRAIN images only ({} imgs; val+test of that seed excluded)".format(a.split_seed, n)
              if a.split_seed is not None else "Carinthia v2 / Carinthia-S, 4,590 benchmark images (anomaly excluded)")
    meta = dict(cfg, epochs_done=done, gpu_hours=round(gpu_s / 3600, 3), final_loss=final_loss, sha256=sha256(exp),
                bytes=exp.stat().st_size, timm_arch="vit_base_patch16_224", export_img_size=480, git_commit=git_commit(),
                images=images + "; labels unused; right crop 4 px",
                license="weights trained by SEM-FM-Bench on CC BY 4.0 data (Carinthia); code MIT")
    exp.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    shutil.copy(log_path, REPO / "results" / "raw_csv" / f"mae_pretrain_loss{tag}.csv")
    plot_loss(log_path, REPO / "results" / "figures" / f"mae_loss{tag}.png")
    print(f"exported {exp} ({meta['bytes']:,} B, sha256 {meta['sha256'][:16]}...)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
