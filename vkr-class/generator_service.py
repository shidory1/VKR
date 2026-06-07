from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch
from PIL import Image

from app.config import (
    CATEGORY_TO_LABEL,
    GENERATED_DIR,
    IMAGE_SIZE,
    LATENT_DIM,
    NUM_CLASSES,
)
from app.models.wgan_gp import ConditionalGenerator
from app.services.image_postprocess import apply_saturation
from training.utils import tensor_to_pil_image

BASE_OUTPUT_DIR = GENERATED_DIR
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class GeneratorService:
    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        num_classes: int = NUM_CLASSES,
        image_size: int = IMAGE_SIZE,
        device: str | None = None,
    ) -> None:
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.image_size = image_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._loaded_checkpoint_path: str | None = None
        self._generator: ConditionalGenerator | None = None

    def _load_generator(self, checkpoint_path: str | None) -> ConditionalGenerator | None:
        if not checkpoint_path:
            return None

        resolved = Path(checkpoint_path)
        if not resolved.exists():
            return None

        checkpoint_key = str(resolved.resolve())
        if self._generator is not None and self._loaded_checkpoint_path == checkpoint_key:
            return self._generator

        generator = ConditionalGenerator(
            latent_dim=self.latent_dim,
            num_classes=self.num_classes,
            image_size=self.image_size,
        ).to(self.device)

        try:
            state_dict = torch.load(resolved, map_location=self.device)
            generator.load_state_dict(state_dict)
        except Exception:
            return None

        generator.eval()
        self._generator = generator
        self._loaded_checkpoint_path = checkpoint_key
        return generator

    def _prepare_latent(self, seed: int, truncation_psi: float) -> torch.Tensor:
        rng = torch.Generator(device=self.device)
        rng.manual_seed(int(seed))

        z = torch.randn(
            (1, self.latent_dim, 1, 1),
            generator=rng,
            device=self.device,
        )

        return z * truncation_psi

    def _generate_with_model(
        self,
        generator: ConditionalGenerator,
        category: str,
        seed: int,
        condition_strength: float,
        truncation_psi: float,
    ) -> Image.Image:
        label_idx = CATEGORY_TO_LABEL.get(category, 0)
        labels = torch.tensor([label_idx], device=self.device)
        z = self._prepare_latent(seed=seed, truncation_psi=truncation_psi)

        with torch.no_grad():
            tensor = generator(
                z,
                labels,
                condition_strength=condition_strength,
            ).squeeze(0).cpu()

        tensor = ((tensor + 1.0) / 2.0).clamp(0, 1)
        return tensor_to_pil_image(tensor)

    def _generate_fallback(
        self,
        category: str,
        seed: int,
        condition_strength: float,
        truncation_psi: float,
    ) -> Image.Image:
        label_idx = CATEGORY_TO_LABEL.get(category, 0)
        z = self._prepare_latent(seed=seed + label_idx, truncation_psi=truncation_psi)

        tensor = torch.zeros((3, self.image_size, self.image_size), device=self.device)
        tensor[0] = z[0, 0, 0, 0].item() * 0.15 + 0.5
        tensor[1] = z[0, 1, 0, 0].item() * 0.15 + 0.5
        tensor[2] = z[0, 2, 0, 0].item() * 0.15 + 0.5

        tensor = tensor.clamp(0, 1)
        tensor = tensor * max(0.2, min(condition_strength, 2.0))
        tensor = tensor.clamp(0, 1)

        return tensor_to_pil_image(tensor.cpu())

    def generate_image(
        self,
        category: str,
        seed: int,
        condition_strength: float,
        truncation_psi: float,
        saturation: float,
        checkpoint_path: str | None = None,
    ) -> tuple[str, str, int, int]:
        generator = self._load_generator(checkpoint_path)

        if generator is not None:
            image = self._generate_with_model(
                generator=generator,
                category=category,
                seed=seed,
                condition_strength=condition_strength,
                truncation_psi=truncation_psi,
            )
            generator_mode = "checkpoint"
        else:
            image = self._generate_fallback(
                category=category,
                seed=seed,
                condition_strength=condition_strength,
                truncation_psi=truncation_psi,
            )
            generator_mode = "fallback"

        image = apply_saturation(image, saturation)
        output_width, output_height = image.size

        stamp = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
        filename = f"{category}_{seed}_{stamp}.png"
        filepath = BASE_OUTPUT_DIR / filename

        image.save(filepath)

        return (
            f"/static/generated/{filename}",
            generator_mode,
            output_width,
            output_height,
        )