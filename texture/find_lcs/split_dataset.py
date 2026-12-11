import re
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
GRIDS_DIR = BASE_DIR / "merged_grids"
OUT_DIR = BASE_DIR / "texture_latents"

TARGET_SIZE = 512
COLS = 4
ROWS = 2

# Kolejność kafelków w siatce 4x2:
# Górny rząd (0..3): mirror, smooth glass, polished metal, shiny plastic
# Dolny rząd (4..7): matte paper, rough wood, porous stone, bumpy concrete
GRID_TEXTURES = [
    "mirror",
    "smooth_glass",
    "polished_metal",
    "shiny_plastic",
    "matte_paper",
    "rough_wood",
    "porous_stone",
    "bumpy_concrete",
]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def get_next_indices(out_dir: Path, textures: list[str]) -> dict[str, int]:
    """Znajduje najwyższy istniejący indeks dla każdej tekstury, aby nie nadpisywać plików."""
    next_idx = {tex: 0 for tex in textures}
    pattern = re.compile(r"^(.+)_(\d+)\.png$")

    for file_path in out_dir.glob("*.png"):
        match = pattern.match(file_path.name)
        if not match:
            continue
        tex_name, idx_str = match.group(1), match.group(2)
        if tex_name in next_idx:
            next_idx[tex_name] = max(next_idx[tex_name], int(idx_str) + 1)

    return next_idx


def split_grid_image(grid_path: Path, out_dir: Path, next_idx: dict[str, int]) -> int:
    """Tnie pojedynczy arkusz 4x2 na 8 plików PNG o wymiarach TARGET_SIZE x TARGET_SIZE."""
    saved_count = 0
    with Image.open(grid_path) as raw_img:
        img = raw_img.convert("RGB")
        width, height = img.size

        if width < COLS or height < ROWS:
            print(f"[POMINIĘTO] Za mały obraz {grid_path.name}: {width}x{height}")
            return 0

        tile_w = width // COLS
        tile_h = height // ROWS

        for idx, tex_slug in enumerate(GRID_TEXTURES):
            row = idx // COLS
            col = idx % COLS

            left = col * tile_w
            upper = row * tile_h
            right = width if col == COLS - 1 else (col + 1) * tile_w
            lower = height if row == ROWS - 1 else (row + 1) * tile_h

            crop = img.crop((left, upper, right, lower)).resize(
                (TARGET_SIZE, TARGET_SIZE), Image.Resampling.LANCZOS
            )

            sample_idx = next_idx[tex_slug]
            out_path = out_dir / f"{tex_slug}_{sample_idx}.png"
            crop.save(out_path, format="PNG")

            next_idx[tex_slug] += 1
            saved_count += 1

    return saved_count


def main() -> None:
    GRIDS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    grid_files = sorted(
        [
            p
            for p in GRIDS_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda p: p.name.lower(),
    )

    if not grid_files:
        print(f"Brak plików graficznych w: {GRIDS_DIR}")
        print("Wrzuć arkusze siatek do folderu 'merged_grids' i uruchom ponownie.")
        return

    next_idx = get_next_indices(OUT_DIR, GRID_TEXTURES)
    total_saved = 0

    print(f"Znaleziono {len(grid_files)} plików w '{GRIDS_DIR}'.")
    for grid_path in grid_files:
        count = split_grid_image(grid_path, OUT_DIR, next_idx)
        total_saved += count
        print(f"[OK] {grid_path.name} -> zapisano {count} wycinków.")

    print("\nPodsumowanie:")
    print(f"Łącznie zapisano nowych plików PNG: {total_saved}")
    print(f"Folder wyjściowy: {OUT_DIR}")
    print("Aktualna liczba próbek na teksturę:", next_idx)


if __name__ == "__main__":
    main()