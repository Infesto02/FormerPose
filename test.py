import argparse
import torch
from torch.utils.data import DataLoader

from models.formerpose_model import FormerPoseModel
from data.occlusion_linemod import OcclusionLineMODDataset
from utils.pose_utils import pose_loss


def test(args):
    # dataset + dataloader
    ds = OcclusionLineMODDataset(ann_txt=args.ann_file, root_dir=args.data_root)
    dl = DataLoader(ds, batch_size=1, shuffle=False)

    # model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FormerPoseModel(base_dim=32, out_dim=256).to(device)
    model.eval()

    # --- load checkpoint safely ---
    if args.checkpoint is not None:
        print(f"Loading checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt

        load_res = model.load_state_dict(state_dict, strict=False)

        # Print mismatches (if any)
        missing = getattr(load_res, "missing_keys", [])
        unexpected = getattr(load_res, "unexpected_keys", [])
        if missing:
            print("⚠️ Missing keys:", missing)
        if unexpected:
            print("⚠️ Unexpected keys:", unexpected)
        if not missing and not unexpected:
            print("✅ Checkpoint loaded cleanly")
    else:
        print("⚠️ No checkpoint provided, using randomly initialized model")

    total_loss = 0.0

    with torch.no_grad():
        for i, batch in enumerate(dl):
            rgb = batch["rgb"].to(device)
            pts = batch["points"].to(device)
            R = batch["R"].to(device)
            t = batch["t"].to(device)

            rot6, trans = model(rgb, pts)
            loss = pose_loss(rot6, trans, R, t)

            total_loss += loss.item()
            print(f"Sample {i+1}: Loss={loss.item():.6f}")
            print(" Pred rot6:", rot6.cpu().numpy())
            print(" Pred trans:", trans.cpu().numpy())
            print(" GT trans:", t.cpu().numpy())
            print("------")

            if args.max_samples > 0 and (i + 1) >= args.max_samples:
                break

    avg_loss = total_loss / (i + 1)
    print(f"\nAverage test loss: {avg_loss:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True,
                        help="Path to OCCLUSION_LINEMOD dataset root")
    parser.add_argument("--ann-file", type=str, required=True,
                        help="Annotation text file (e.g. anns/cat/test.txt)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to saved model checkpoint (.pth)")
    parser.add_argument("--max-samples", type=int, default=10,
                        help="Number of samples to run (0 = all)")
    args = parser.parse_args()

    test(args)
