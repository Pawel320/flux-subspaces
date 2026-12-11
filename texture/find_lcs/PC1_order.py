from pathlib import Path
import torch

PARAMS_DIR = Path(__file__).resolve().parent / "lcs_params_textures"

TEXTURES = [
    "mirror",
    "smooth_glass",
    "polished_metal",
    "shiny_plastic",
    "matte_paper",
    "rough_wood",
    "porous_stone",
    "bumpy_concrete",
]

anchors = torch.load(PARAMS_DIR / "texture_anchors.pt", map_location="cpu")  # (8, 3)

rows = []
for idx, tex in enumerate(TEXTURES):
    pc1 = float(anchors[idx, 0].item())
    pc2 = float(anchors[idx, 1].item())
    pc3 = float(anchors[idx, 2].item())
    rows.append((pc1, pc2, pc3, tex))

print("Kolejność według PC1 (od najmniejszego do największego):")
for rank, (pc1, pc2, pc3, tex) in enumerate(sorted(rows, key=lambda r: r[0]), start=1):
    print(f"{rank}. {tex:16s} | PC1={pc1:+.4f} | PC2={pc2:+.4f} | PC3={pc3:+.4f}")