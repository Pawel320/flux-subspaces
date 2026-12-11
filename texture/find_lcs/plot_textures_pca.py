from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

sns.set_style("white")
sns.set_context("talk")

BASE_DIR = Path(__file__).resolve().parent
PARAMS_DIR = BASE_DIR / "lcs_params_textures"
PLOT_DIR = BASE_DIR / "plot_lcs_textures"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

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

TEXTURE_PALETTE = {
    "mirror": "#1f77b4",
    "smooth_glass": "#17becf",
    "polished_metal": "#ff7f0e",
    "shiny_plastic": "#d62728",
    "matte_paper": "#bcbd22",
    "rough_wood": "#8c564b",
    "porous_stone": "#9467bd",
    "bumpy_concrete": "#7f7f7f",
}

sample_vectors = torch.load(PARAMS_DIR / "sample_vectors.pt", map_location="cpu").numpy()
texture_anchors = torch.load(PARAMS_DIR / "texture_anchors.pt", map_location="cpu").numpy()

labels_path = PARAMS_DIR / "labels.txt"
sample_labels = []
if labels_path.exists():
    with open(labels_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sample_labels.append(line.split("\t")[0].strip())

if len(sample_labels) != sample_vectors.shape[0]:
    per_tex = sample_vectors.shape[0] // len(TEXTURES)
    sample_labels = [
        TEXTURES[min(i // max(per_tex, 1), len(TEXTURES) - 1)]
        for i in range(sample_vectors.shape[0])
    ]

sample_colors = np.array([TEXTURE_PALETTE.get(lbl, "#333333") for lbl in sample_labels])
anchor_colors = [TEXTURE_PALETTE[tex] for tex in TEXTURES]
n_dims = sample_vectors.shape[1]

# -------------------- 3D Scatter Plot (jasne tło) --------------------
if n_dims >= 3:
    fig = plt.figure(figsize=(4.5, 4.2))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        sample_vectors[:, 0],
        sample_vectors[:, 1],
        sample_vectors[:, 2],
        c=sample_colors,
        s=36,
        alpha=0.75,
        depthshade=False,
    )
    ax.scatter(
        texture_anchors[:, 0],
        texture_anchors[:, 1],
        texture_anchors[:, 2],
        c=anchor_colors,
        s=110,
        edgecolors="black",
        linewidths=1.0,
        marker="^",
        depthshade=False,
    )

    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor((1, 1, 1, 0))

    ax.xaxis.line.set_lw(0.0)
    ax.yaxis.line.set_lw(0.0)
    ax.zaxis.line.set_lw(0.0)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("PC1", fontsize=14)
    ax.set_ylabel("PC2", fontsize=14)
    ax.set_zlabel("PC3", fontsize=14)
    ax.set_box_aspect([1, 1, 1])

    plt.grid(False)
    fig.subplots_adjust(left=0.0, right=0.88, bottom=0.05, top=0.95)
    plt.savefig(PLOT_DIR / "pca_3d_scatter.png", dpi=300)
    plt.close(fig)

    # -------------------- 3D Scatter Plot (ciemne tło) --------------------
    fig = plt.figure(figsize=(4.5, 4.2), facecolor="black")
    ax = fig.add_subplot(111, projection="3d", facecolor="black")

    ax.scatter(
        sample_vectors[:, 0],
        sample_vectors[:, 1],
        sample_vectors[:, 2],
        c=sample_colors,
        s=36,
        alpha=0.85,
        depthshade=False,
    )
    ax.scatter(
        texture_anchors[:, 0],
        texture_anchors[:, 1],
        texture_anchors[:, 2],
        c=anchor_colors,
        s=110,
        edgecolors="white",
        linewidths=1.0,
        marker="^",
        depthshade=False,
    )

    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.set_facecolor((0, 0, 0, 0))
        axis.pane.set_edgecolor("white")

    ax.xaxis.line.set_color("white")
    ax.yaxis.line.set_color("white")
    ax.zaxis.line.set_color("white")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("PC1", color="white", fontsize=13)
    ax.set_ylabel("PC2", color="white", fontsize=13)
    ax.set_zlabel("PC3", color="white", fontsize=13)
    ax.set_box_aspect([1, 1, 1])

    plt.grid(False)
    fig.subplots_adjust(left=0.0, right=0.88, bottom=0.05, top=0.95)
    plt.savefig(PLOT_DIR / "black_pca_3d_scatter.png", dpi=300)
    plt.close(fig)

# -------------------- 2D Scatter Plots --------------------
pairs = [(i, j) for i in range(n_dims) for j in range(i + 1, n_dims)]
labels = [f"PC{k + 1}" for k in range(n_dims)]

for i, j in pairs:
    plt.figure(figsize=(4.2, 4.2))
    plt.scatter(
        sample_vectors[:, i],
        sample_vectors[:, j],
        c=sample_colors,
        s=36,
        alpha=0.75,
    )
    plt.scatter(
        texture_anchors[:, i],
        texture_anchors[:, j],
        c=anchor_colors,
        s=110,
        edgecolors="black",
        linewidths=1.0,
        marker="^",
    )
    plt.xlabel(labels[i])
    plt.ylabel(labels[j])
    plt.xticks([])
    plt.yticks([])

    sns.despine(trim=False, offset=10)
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / f"{labels[i]}_vs_{labels[j]}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
    )
    plt.close()
    print(f"Zapisano wykres 2D: {labels[i]} vs {labels[j]}")

# -------------------- Osobna legenda tekstur --------------------
fig_leg, ax_leg = plt.subplots(figsize=(5.5, 2.2))
ax_leg.axis("off")
handles = [
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label=tex.replace("_", " "),
        markerfacecolor=TEXTURE_PALETTE[tex],
        markersize=9,
    )
    for tex in TEXTURES
]
ax_leg.legend(
    handles=handles,
    loc="center",
    ncol=2,
    frameon=False,
    fontsize=11,
)
plt.savefig(PLOT_DIR / "textures_legend.png", dpi=300, bbox_inches="tight", pad_inches=0.1)
plt.close(fig_leg)

print("Wszystkie wykresy zapisano w:", PLOT_DIR)