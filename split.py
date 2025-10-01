# convert_all_pkl_to_txt.py
import pickle
from pathlib import Path

# Point this to your dataset root (the folder containing "anns/")
ROOT = Path(r"C:\Users\kshit\projects\datasets\OCCLUSION_LINEMOD\anns")

for pkl_path in ROOT.rglob("*.pkl"):
    out_path = pkl_path.with_suffix(".txt")

    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        print(f"[WARN] Skipping {pkl_path}: {e}")
        continue

    lines = []
    for entry in data:
        # make everything str and clean
        clean = [str(x).strip() for x in entry if str(x).strip()]
        if not clean:
            continue
        lines.append(" ".join(clean))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for L in lines:
            f.write(L + "\n")

    print(f"[OK] Converted {pkl_path} -> {out_path} ({len(lines)} entries)")
