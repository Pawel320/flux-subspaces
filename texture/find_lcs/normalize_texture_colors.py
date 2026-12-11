from pathlib import Path
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
LATENTS_DIR = BASE_DIR / "texture_latents"

# 0.0 = bez zmian, 1.0 = pełne sprowadzenie średniej i odchyleń barwnych do neutralnej szarości
COLOR_NORMALIZATION_STRENGTH = 0.85
TARGET_MEAN_GRAY = 128.0


def normalize_image_color(img: Image.Image, strength: float = 0.85) -> Image.Image:
    """Sprowadza rozkład kolorów obrazu w stronę wspólnej, neutralnej bazy z zachowaniem faktury."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)  # (H, W, 3)

    # Luminancja (jasność) i składowa chromatyczna (odchyłka od szarości)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    chroma = arr - luma[:, :, None]

    # Wyrównanie średniej jasności w stronę TARGET_MEAN_GRAY (z zachowaniem lokalnego kontrastu)
    current_mean_luma = float(luma.mean())
    shifted_luma = luma + strength * (TARGET_MEAN_GRAY - current_mean_luma)

    # Tłumienie rozrzutu chromatycznego, aby wszystkie obrazy leżały bliżej siebie w barwie
    normalized_chroma = chroma * (1.0 - strength)

    out = normalized_chroma + shifted_luma[:, :, None]
    out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def main() -> None:
    png_files = sorted(LATENTS_DIR.glob("*.png"), key=lambda p: p.name.lower())
    if not png_files:
        print(f"Brak plików .png w: {LATENTS_DIR}")
        return

    for png_path in png_files:
        with Image.open(png_path) as raw_img:
            norm_img = normalize_image_color(raw_img, strength=COLOR_NORMALIZATION_STRENGTH)
            norm_img.save(png_path, format="PNG")

    print(f"Znormalizowano {len(png_files)} plików .png w folderze: {LATENTS_DIR}")
    print("Pamiętaj, aby usunąć stare pliki .pt i ponownie uruchomić save_texture_latents.py!")


if __name__ == "__main__":
    main()