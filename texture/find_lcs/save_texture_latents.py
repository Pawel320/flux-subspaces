import os
import torch
from diffusers import FluxPipeline

FLUX_PATH = "black-forest-labs/FLUX.1-dev"
OUT_DIR = "/scratch/tmp/dorosz/texture_latents"
IMAGE_SIZE = 512
NUM_SAMPLES_PER_TEXTURE = 5

os.makedirs(OUT_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

pipeline = FluxPipeline.from_pretrained(
    FLUX_PATH, torch_dtype=torch.bfloat16
).to(device)

vae = pipeline.vae

textures = [
    "mirror",
    "smooth glass",
    "polished metal",
    "shiny plastic",
    "matte paper",
    "rough wood",
    "porous stone",
    "bumpy concrete",
]

print(f"Rozpoczynam ekstrakcję dla {len(textures)} tekstur do {OUT_DIR}...")

for tex in textures:
    prompt = f"a flat {tex} wall surface, highly detailed macro photography, full frame"
    tex_slug = tex.replace(" ", "_")

    for i in range(NUM_SAMPLES_PER_TEXTURE):
        print(f"Generowanie i kodowanie: {tex} (Próbka {i+1}/{NUM_SAMPLES_PER_TEXTURE})")

        image = pipeline(
            prompt,
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            num_inference_steps=20,
            guidance_scale=3.5,
        ).images[0]

        image.save(os.path.join(OUT_DIR, f"{tex_slug}_{i}.png"))

        image_tensor = pipeline.image_processor.preprocess(image).to(
            device=device, dtype=torch.bfloat16
        )

        with torch.no_grad():
            dist = vae.encode(image_tensor)
            latents = dist.latent_dist.sample()
            latents = (latents - vae.config.shift_factor) * vae.config.scaling_factor

            h_tokens = 2 * (IMAGE_SIZE // (pipeline.vae_scale_factor * 2))
            w_tokens = 2 * (IMAGE_SIZE // (pipeline.vae_scale_factor * 2))
            latents = pipeline._pack_latents(
                latents,
                1,
                pipeline.transformer.config.in_channels // 4,
                h_tokens,
                w_tokens,
            )

        out_path = os.path.join(OUT_DIR, f"{tex_slug}_{i}.pt")
        torch.save(latents.cpu(), out_path)

print("Gotowe. Tensory oraz podglądy zapisano w:", OUT_DIR)