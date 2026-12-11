import os
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from diffusers.image_processor import VaeImageProcessor
from huggingface_hub import login
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
LATENTS_DIR = BASE_DIR / "texture_latents"
MODEL_ID = "black-forest-labs/FLUX.1-dev"
IMAGE_SIZE = 512


def pack_latents(
    latents: torch.Tensor,
    batch_size: int,
    num_channels_latents: int,
    height: int,
    width: int,
) -> torch.Tensor:
    latents = latents.view(
        batch_size, num_channels_latents, height // 2, 2, width // 2, 2
    )
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(
        batch_size, (height // 2) * (width // 2), num_channels_latents * 4
    )
    return latents


def main() -> None:
    LATENTS_DIR.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        login(token=hf_token, add_to_git_credential=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Ładuję VAE z {MODEL_ID} na urządzenie: {device} ({dtype})...")
    vae = AutoencoderKL.from_pretrained(
        MODEL_ID,
        subfolder="vae",
        torch_dtype=dtype,
    ).to(device)
    vae.eval()

    vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    image_processor = VaeImageProcessor(vae_scale_factor=vae_scale_factor)

    png_files = sorted(LATENTS_DIR.glob("*.png"), key=lambda p: p.name.lower())
    if not png_files:
        print(f"Brak plików .png w: {LATENTS_DIR}")
        return

    print(f"Znaleziono {len(png_files)} plików .png. Rozpoczynam kodowanie VAE...")

    with torch.inference_mode():
        for png_path in png_files:
            pt_path = png_path.with_suffix(".pt")
            
            with Image.open(png_path) as raw_img:
                img = raw_img.convert("RGB").resize(
                    (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS
                )

            image_tensor = image_processor.preprocess(img).to(
                device=device, dtype=dtype
            )

            posterior = vae.encode(image_tensor).latent_dist
            latents = posterior.mode()
            latents = (latents - vae.config.shift_factor) * vae.config.scaling_factor

            h_tokens = 2 * (IMAGE_SIZE // (vae_scale_factor * 2))
            w_tokens = 2 * (IMAGE_SIZE // (vae_scale_factor * 2))
            packed = pack_latents(
                latents,
                batch_size=1,
                num_channels_latents=vae.config.latent_channels,
                height=h_tokens,
                width=w_tokens,
            )

            torch.save(packed.cpu(), pt_path)
            print(f"[OK] {png_path.name} -> {pt_path.name} | kształt: {tuple(packed.shape)}")

    print("Gotowe. Tensory .pt zapisano w:", LATENTS_DIR)


if __name__ == "__main__":
    main()