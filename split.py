# convert_pkl_to_txt.py
import pickle
from pathlib import Path

# EDIT THESE two to match your location
IN_PATH  = Path(r"C:\Users\kshit\projects\datasets\OCCLUSION_LINEMOD\anns\cat\test.pkl")
OUT_PATH = Path(r"C:\Users\kshit\projects\datasets\OCCLUSION_LINEMOD\anns\cat\test.txt")

assert IN_PATH.exists(), f"Can't find {IN_PATH}"

with open(IN_PATH, "rb") as f:
    data = pickle.load(f)

# data expected to be a list of lists (we saw this)
lines = []
for entry in data:
    # make everything a str and join by space
    # also strip surrounding whitespace just in case
    clean = [str(x).strip() for x in entry if str(x).strip()]
    if not clean:
        continue
    lines.append(" ".join(clean))

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_PATH, "w", encoding="utf-8") as f:
    for L in lines:
        f.write(L + "\n")

print(f"Converted {len(lines)} entries to {OUT_PATH}")
