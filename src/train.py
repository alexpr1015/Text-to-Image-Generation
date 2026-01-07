# Text-to-Image Generation using Stable Diffusion (Generative AI)

import os
import torch
import matplotlib.pyplot as plt
from diffusers import StableDiffusionPipeline

# Setup
os.makedirs("outputs", exist_ok=True)

# Load model (CPU-safe)
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32,
    safety_checker=None  # Prevents black images
)

pipe.to("cpu")
pipe.enable_attention_slicing()

# Generate Image
prompt = "A beautiful sunset over a lake, digital art"

generator = torch.manual_seed(42)

image = pipe(
    prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    height=256,
    width=256,
    generator=generator
).images[0]

# Save & Display
output_path = os.path.join("outputs", "generated_image.png")
image.save(output_path)

plt.imshow(image)
plt.axis("off")
plt.show()

print(f"✅ Image saved at {output_path}")
