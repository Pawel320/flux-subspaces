import re
from pathlib import Path
import numpy as np
import torch
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR / "texture_latents"
SAVE_DIR = BASE_DIR / "lcs_params_textures"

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


def match_texture_name(stem: str) -> str | None:
    """Dopasowuje nazwę pliku np. 'rough_wood_2' do jednej z 8 klas tekstur."""
    for tex in TEXTURES:
        if re.fullmatch(rf"{re.escape(tex)}_\d+", stem):
            return tex
    for tex in TEXTURES:
        if stem.startswith(tex + "_"):
            return tex
    return None


def main() -> None:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    pt_files = sorted(ROOT_DIR.glob("*.pt"), key=lambda p: p.name.lower())
    if not pt_files:
        raise FileNotFoundError(f"Brak plików .pt w folderze: {ROOT_DIR}")

    embeddings = []
    sample_labels = []
    file_names = []

    for pt_path in pt_files:
        tex_name = match_texture_name(pt_path.stem)
        if tex_name is None:
            print(f"[POMINIĘTO] Nie rozpoznano tekstury dla pliku: {pt_path.name}")
            continue

        tensor = torch.load(pt_path, map_location="cpu").float()
        if tensor.ndim == 3:
            # np. (1, 4096, 64) -> (4096, 64) -> średnia po tokenach daje (64,)
            tensor = tensor.squeeze(0)
        if tensor.ndim == 2:
            vec = tensor.mean(dim=0)
        elif tensor.ndim == 1:
            vec = tensor
        else:
            vec = tensor.reshape(-1, tensor.shape[-1]).mean(dim=0)

        embeddings.append(vec.numpy())
        sample_labels.append(tex_name)
        file_names.append(pt_path.name)

    if len(embeddings) < 2:
        raise ValueError("Za mało próbek .pt do policzenia PCA (wymagane co najmniej 2).")

    emb_np = np.stack(embeddings, axis=0)  # (N_samples, D)
    emb_tensor = torch.from_numpy(emb_np).float()

    # Krok 1: Średnia i centrowanie próbek
    mu = emb_tensor.mean(dim=0)  # (D,)
    emb_centered = emb_tensor - mu

    # Krok 2: Dopasowanie PCA (maksymalnie 3 składowe lub ile pozwala liczba próbek/cech)
    n_components = min(3, emb_centered.shape[0], emb_centered.shape[1])
    pca = PCA(n_components=n_components)
    pca.fit(emb_centered.numpy())

    B = torch.from_numpy(pca.components_).float()  # (n_components, D)
    explained = pca.explained_variance_ratio_
    print("Wyjaśniona wariancja poszczególnych PC:", np.round(explained, 4))
    print("Suma wyjaśnionej wariancji:", round(float(explained.sum()), 4))

    # Krok 3: Współrzędne każdej próbki w przestrzeni PCA
    sample_vectors = emb_centered @ B.T  # (N_samples, n_components)

    # Krok 4: Kotwice tekstur = centroidy (średnie) poszczególnych klas w przestrzeni PCA
    anchors_list = []
    for tex in TEXTURES:
        idxs = [i for i, lbl in enumerate(sample_labels) if lbl == tex]
        if idxs:
            class_mean = emb_tensor[idxs].mean(dim=0)
            anchor_proj = (class_mean - mu) @ B.T
        else:
            anchor_proj = torch.zeros(n_components, dtype=torch.float32)
        anchors_list.append(anchor_proj)

    texture_anchors = torch.stack(anchors_list, dim=0)  # (8, n_components)

    # Krok 5: Zapis wyników
    torch.save(B, SAVE_DIR / "B.pt")
    torch.save(mu, SAVE_DIR / "mu.pt")
    torch.save(sample_vectors, SAVE_DIR / "sample_vectors.pt")
    torch.save(texture_anchors, SAVE_DIR / "texture_anchors.pt")

    with open(SAVE_DIR / "labels.txt", "w", encoding="utf-8") as f:
        for lbl, fname in zip(sample_labels, file_names):
            f.write(f"{lbl}\t{fname}\n")

    with open(SAVE_DIR / "textures_order.txt", "w", encoding="utf-8") as f:
        for tex in TEXTURES:
            f.write(tex + "\n")

    print("Zapisano parametry PCA do:", SAVE_DIR)
    print(" - B:", tuple(B.shape))
    print(" - mu:", tuple(mu.shape))
    print(" - sample_vectors:", tuple(sample_vectors.shape))
    print(" - texture_anchors:", tuple(texture_anchors.shape))


if __name__ == "__main__":
    main()