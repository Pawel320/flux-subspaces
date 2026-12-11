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


def main() -> None:
    sample_vectors = torch.load(PARAMS_DIR / "sample_vectors.pt", map_location="cpu").numpy()
    texture_anchors = torch.load(PARAMS_DIR / "texture_anchors.pt", map_location="cpu").numpy()

    sample_labels = []
    with open(PARAMS_DIR / "labels.txt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sample_labels.append(line.split("\t")[0].strip())

    # Sortowanie 8 tekstur rosnąco według pozycji kotwicy na osi PC1
    anchor_pc1 = texture_anchors[:, 0]
    sorted_indices = np.argsort(anchor_pc1)
    ordered_textures = [TEXTURES[i] for i in sorted_indices]
    ordered_anchors_pc1 = anchor_pc1[sorted_indices]

    rng = np.random.default_rng(42)

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(12, 7.2),
        gridspec_kw={"height_ratios": [1.15, 2.2]},
        sharex=True,
    )

    # -------------------- Panel 1: Wspólna oś 1D PC1 --------------------
    ax_top.axhline(0.0, color="#333333", linewidth=1.4, zorder=1)

    for idx, tex in enumerate(ordered_textures):
        color = TEXTURE_PALETTE[tex]
        pts = np.array(
            [sample_vectors[i, 0] for i, lbl in enumerate(sample_labels) if lbl == tex]
        )
        jitter = rng.uniform(-0.14, 0.14, size=len(pts))
        ax_top.scatter(
            pts,
            jitter,
            color=color,
            s=42,
            alpha=0.45,
            edgecolors="none",
            zorder=2,
        )

    # Kotwice na osi 0.0 z naprzemiennymi etykietami nad/pod osią
    label_offsets = [0.46, -0.52, 0.72, -0.78, 0.48, 0.48, -0.52, 0.74]
    for rank, (tex, x_val) in enumerate(zip(ordered_textures, ordered_anchors_pc1)):
        color = TEXTURE_PALETTE[tex]
        y_text = label_offsets[rank % len(label_offsets)]

        ax_top.scatter(
            [x_val],
            [0.0],
            color=color,
            s=170,
            marker="^",
            edgecolors="black",
            linewidths=1.2,
            zorder=5,
        )
        ax_top.plot(
            [x_val, x_val],
            [0.0, y_text * 0.82],
            color=color,
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            zorder=3,
        )
        ax_top.text(
            x_val,
            y_text,
            f"{rank + 1}. {tex.replace('_', ' ')}\n({x_val:+.2f})",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#111111",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="white",
                edgecolor=color,
                linewidth=1.1,
                alpha=0.95,
            ),
            zorder=6,
        )

    ax_top.set_ylim(-1.05, 1.05)
    ax_top.set_yticks([])
    ax_top.set_title(
        "Porządek liniowy 8 tekstur wzdłuż PC1 (85.46% wyjaśnionej wariancji)",
        fontsize=13,
        pad=12,
    )
    sns.despine(ax=ax_top, left=True, bottom=True)

    # -------------------- Panel 2: Rozkład próbek w podziale na klasy --------------------
    y_positions = np.arange(len(ordered_textures))[::-1]

    for y_pos, (rank, (tex, x_anchor)) in zip(
        y_positions, enumerate(zip(ordered_textures, ordered_anchors_pc1))
    ):
        color = TEXTURE_PALETTE[tex]
        pts = np.array(
            [sample_vectors[i, 0] for i, lbl in enumerate(sample_labels) if lbl == tex]
        )

        # Zakres min-max klasy
        ax_bottom.plot(
            [pts.min(), pts.max()],
            [y_pos, y_pos],
            color=color,
            linewidth=2.2,
            alpha=0.45,
            zorder=2,
        )

        # Pojedyncze próbki
        jitter_y = y_pos + rng.uniform(-0.12, 0.12, size=len(pts))
        ax_bottom.scatter(
            pts,
            jitter_y,
            color=color,
            s=55,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )

        # Kotwica klasy
        ax_bottom.scatter(
            [x_anchor],
            [y_pos],
            color=color,
            s=165,
            marker="^",
            edgecolors="black",
            linewidths=1.2,
            zorder=5,
        )

    ax_bottom.axvline(0.0, color="#888888", linestyle=":", linewidth=1.1, zorder=1)
    ax_bottom.set_yticks(y_positions)
    ax_bottom.set_yticklabels(
        [f"{i + 1}. {t.replace('_', ' ')}" for i, t in enumerate(ordered_textures)],
        fontsize=11,
    )
    ax_bottom.set_xlabel("Współrzędna na głównej składowej PC1", fontsize=12)
    ax_bottom.grid(axis="x", linestyle="--", alpha=0.3)
    sns.despine(ax=ax_bottom, top=True, right=True)

    plt.tight_layout()
    out_path = PLOT_DIR / "PC1_linear_order.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Zapisano wykres osi PC1:", out_path)


if __name__ == "__main__":
    main()