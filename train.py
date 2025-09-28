# train.py
import argparse
import os
import torch
from torch.utils.data import DataLoader

from models.formerpose_model import FormerPoseModel
from data.occlusion_linemod import OcclusionLineMODDataset
from utils.pose_utils import pose_loss


def save_checkpoint(path, model, optimizer, epoch):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optim_state_dict": optimizer.state_dict(),
    }
    torch.save(ckpt, path)


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    start_epoch = ckpt.get("epoch", 0) + 1
    if optimizer is not None and "optim_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optim_state_dict"])
    return start_epoch


def train(args):
    # dataset + dataloader
    ds = OcclusionLineMODDataset(ann_txt=args.ann_file, root_dir=args.data_root)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)

    print(f"Dataset size: {len(ds)} samples")
    # peek one sample
    sample = ds[0]
    print("rgb shape:", sample["rgb"].shape)
    print("points shape:", sample["points"].shape)
    print("R:", sample["R"])
    print("t:", sample["t"])
    print("-----------------------------")

    # device, model, optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FormerPoseModel(base_dim=args.base_dim, out_dim=args.out_dim).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 1
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        start_epoch = load_checkpoint(args.resume, model, optim, device)

    print(f"Training on device: {device}")
    print(f"Dataset size: {len(ds)} samples, batch size: {args.batch_size}")

    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for i, batch in enumerate(dl):
            # move to device
            rgb = batch["rgb"].to(device)          # [B,3,H,W]
            pts = batch["points"].to(device)       # [B,N,3]
            R = batch["R"].to(device)              # [B,3,3]
            t = batch["t"].to(device)              # [B,3] or [B,1,3]

            # forward
            rot6, trans = model(rgb, pts)

            # loss
            loss = pose_loss(rot6, trans, R, t)

            # backward
            optim.zero_grad()
            loss.backward()
            optim.step()

            total_loss += loss.item()

            if (i + 1) % args.log_every == 0:
                print(f"[Epoch {ep}/{args.epochs}] Step {i+1}/{len(dl)}  Loss: {loss.item():.6f}")

        avg_loss = total_loss / max(1, len(dl))
        print(f"Epoch {ep}/{args.epochs} finished. Avg Loss: {avg_loss:.6f}")

        # save checkpoint
        ckpt_path = os.path.join(args.checkpoint_dir, f"model_epoch_{ep}.pth")
        save_checkpoint(ckpt_path, model, optim, ep)
        print(f"Saved checkpoint: {ckpt_path}")

    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True,
                        help="Path to OCCLUSION_LINEMOD dataset root")
    parser.add_argument("--ann-file", type=str, required=True,
                        help="Annotation text file (e.g. anns/cat/train.txt or train.pkl handled by loader)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint-dir", dest="checkpoint_dir", type=str, default="checkpoints",
                        help="Directory where checkpoints are saved")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--log-every", type=int, default=10, help="Print step loss every N batches")
    parser.add_argument("--base-dim", type=int, default=32, help="Base dimension (CFormer/PFormer)")
    parser.add_argument("--out-dim", type=int, default=256, help="MSTF output dimension")
    args = parser.parse_args()

    train(args)
