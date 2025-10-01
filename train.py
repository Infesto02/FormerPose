# train.py
import os
import math
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast

# Import your model (adjust if your file name differs)
# If this import fails, replace with: from models.former_pose_model import FormerPoseModel
from models import FormerPoseModel
from data.occlusion_linemod import OcclusionLineMODDataset

# -------------------------
# Helpers (loss + rot conversion)
# -------------------------
def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    B = rot6d.size(0)
    a1 = rot6d[:, 0:3]
    a2 = rot6d[:, 3:6]
    b1 = nn.functional.normalize(a1, dim=1)
    b2 = nn.functional.normalize(a2 - (b1 * a2).sum(dim=1, keepdim=True) * b1, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    return torch.stack([b1, b2, b3], dim=-1)  # [B,3,3]


def geodesic_loss(R_pred, R_gt):
    cos = (torch.einsum("bij,bij->b", R_pred, R_gt)) / 3.0
    cos = torch.clamp((cos - 1) / 2, -1 + 1e-7, 1 - 1e-7)
    theta = torch.acos(1 + cos)
    return theta.mean()


def add_loss(R_pred, t_pred, R_gt, t_gt, model_points, symmetric=False):
    B = R_pred.size(0)
    pts = model_points.unsqueeze(0).repeat(B, 1, 1)  # [B,M,3]
    pred_pts = torch.bmm(pts, R_pred.transpose(1, 2)) + t_pred.unsqueeze(1)
    gt_pts   = torch.bmm(pts, R_gt.transpose(1, 2)) + t_gt.unsqueeze(1)
    if symmetric:
        dists = torch.cdist(pred_pts, gt_pts)
        loss = dists.min(dim=2)[0].mean()
    else:
        loss = (pred_pts - gt_pts).norm(dim=2).mean()
    return loss


def combined_pose_loss(rot6, trans, R_gt, t_gt,
                       model_points=None,
                       w_rot=1.0, w_trans=1.0, w_add=1.0,
                       use_add=False, symmetric=False):
    R_pred = rot6d_to_matrix(rot6)
    R_loss = geodesic_loss(R_pred, R_gt)
    T_loss = nn.functional.mse_loss(trans, t_gt)
    if use_add and model_points is not None:
        A_loss = add_loss(R_pred, trans, R_gt, t_gt, model_points, symmetric=symmetric)
        return w_rot * R_loss + w_trans * T_loss + w_add * A_loss
    else:
        return w_rot * R_loss + w_trans * T_loss


# -------------------------
# In-memory wrapper (optional preload)
# -------------------------
class InMemoryDataset(Dataset):
    """
    Wrap a list of sample dicts (the same objects returned by original Dataset.__getitem__).
    """
    def __init__(self, samples_list):
        super().__init__()
        self.samples = samples_list

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# -------------------------
# Main training script
# -------------------------
def main():
    torch.cuda.empty_cache()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--ann-file", type=str, required=True,
                        help="path to ann txt/pkl or directory containing anns (or train_all.txt).")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--w-rot", type=float, default=1.0)
    parser.add_argument("--w-trans", type=float, default=1.0)
    parser.add_argument("--w-add", type=float, default=1.0)
    parser.add_argument("--use-add", action="store_true")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--preload", action="store_true", help="Preload dataset into RAM (higher memory use)")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    if device.type == "cuda":
        try:
            print("GPU:", torch.cuda.get_device_name(0))
            print("torch version:", torch.__version__, "cuda:", torch.version.cuda)
        except Exception:
            pass

    # speed hints
    torch.backends.cudnn.benchmark = True

    # instantiate dataset
    ds = OcclusionLineMODDataset(args.ann_file, args.data_root)
    print("Dataset size:", len(ds), "samples")

    # Optional preload into RAM
    if args.preload:
        print("Preloading dataset into RAM (this may take a while)...")
        mem_samples = []
        t0 = time.time()
        for i in range(len(ds)):
            mem_samples.append(ds[i])
            if (i + 1) % 200 == 0:
                print(f"  loaded {i+1}/{len(ds)}")
        ds = InMemoryDataset(mem_samples)
        print(f"Preload done in {time.time() - t0:.1f}s; memory dataset size {len(ds)}")

    # DataLoader with recommended flags
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2
    )

    # model
    model = FormerPoseModel(base_dim=32, out_dim=256).to(device)

    # model points placeholder (replace with CAD points for ADD)
    your_model_points_tensor = torch.zeros(1000, 3).to(device)

    # --- DIAGNOSTIC CHECK: ensure model and a sample batch are moved to the chosen device ---
    print("DIAG: torch.cuda.is_available():", torch.cuda.is_available())
    try:
        print("DIAG: model params device:", next(model.parameters()).device)
    except StopIteration:
        print("DIAG: model has no parameters?")

    try:
        sample_batch = next(iter(dl))
        print("DIAG: sample batch keys:", list(sample_batch.keys()))
        print("DIAG: sample rgb shape (before):", sample_batch["rgb"].shape)
        # move sample to device
        sample_rgb = sample_batch["rgb"].to(device, non_blocking=True)
        sample_pts = sample_batch["points"].to(device, non_blocking=True)
        print("DIAG: after .to(device): rgb device:", sample_rgb.device, "pts device:", sample_pts.device)
    except Exception as e:
        print("DIAG: single-batch check failed:", e)
    # --- end diagnostic ---

    # optimizer, scaler, scheduler
    base_lr = args.lr
    weight_decay = 0.05
    total_iters = len(dl) * args.epochs
    warmup_iters = min(1000, max(100, len(dl)))
    scaler = GradScaler()

    optimizer = AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    def lr_lambda(current_iter):
        if current_iter < warmup_iters:
            return float(current_iter) / float(max(1, warmup_iters))
        progress = float(current_iter - warmup_iters) / float(max(1, total_iters - warmup_iters))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Training loop
    global_iter = 0
    start_epoch = 1

    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0.0
        num_samples = 0
        batch_timer_sum = 0.0

        epoch_start = time.time()
        for i, batch in enumerate(dl):
            batch_start = time.time()

            # move to device (non_blocking for pinned mem)
            rgb = batch["rgb"].to(device, non_blocking=True)
            pts = batch["points"].to(device, non_blocking=True)
            R = batch["R"].to(device, non_blocking=True)
            t = batch["t"].to(device, non_blocking=True)

            bs = rgb.size(0)
            num_samples += bs

            optimizer.zero_grad()
            with autocast():
                rot6, trans = model(rgb, pts)
                loss = combined_pose_loss(
                    rot6, trans, R, t,
                    model_points=your_model_points_tensor if args.use_add else None,
                    w_rot=args.w_rot, w_trans=args.w_trans, w_add=args.w_add,
                    use_add=args.use_add, symmetric=False
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += float(loss.item())
            global_iter += 1

            batch_time = time.time() - batch_start
            batch_timer_sum += batch_time

            # print progress every 50 processed images
            if num_samples % 50 == 0 or num_samples >= len(ds):
                avg_batch_time = batch_timer_sum / (i + 1)
                samples_per_sec = num_samples / (time.time() - epoch_start + 1e-9)
                print(f"[Epoch {ep}] Processed {num_samples}/{len(ds)} images "
                      f"(avg batch {avg_batch_time:.3f}s, {samples_per_sec:.2f} samples/s)")

        epoch_time = time.time() - epoch_start
        avg_loss = total_loss / max(1, len(dl))
        print(f"Epoch {ep}: avg loss {avg_loss:.6f}, processed {num_samples} images out of {len(ds)} in {epoch_time:.1f}s")

        # save checkpoint
        ckpt = {
            "epoch": ep,
            "model_state_dict": model.state_dict(),
            "optim_state_dict": optimizer.state_dict(),
        }
        torch.save(ckpt, os.path.join(args.checkpoint_dir, f"model_epoch_{ep}.pth"))

    print("Training finished.")


if __name__ == "__main__":
    main()
