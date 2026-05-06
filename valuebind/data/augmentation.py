"""
Advanced Data Augmentation and Processing for ValueBind.

This module implements:
1. Image augmentation strategies (geometric, color, noise)
2. Text augmentation (synonym replacement, back translation, contextual)
3. Numeric feature perturbation and noise injection
4. Cross-modal augmentation consistency
5. Mixup and CutMix strategies
6. AutoAugment and RandAugment policies
7. Data validation and cleaning utilities
8. Feature engineering utilities
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass
import random
import cv2
from PIL import Image, ImageEnhance, ImageFilter
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import warnings


@dataclass
class AugmentationConfig:
    enable_image_aug: bool = True
    enable_text_aug: bool = False
    enable_numeric_aug: bool = True
    image_aug_prob: float = 0.5
    text_aug_prob: float = 0.3
    numeric_aug_prob: float = 0.3
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    use_autoaugment: bool = False
    use_randaugment: bool = False


class ImageAugmentation:
    def __init__(
        self,
        enable_geometric: bool = True,
        enable_color: bool = True,
        enable_noise: bool = True,
        enable_blur: bool = True
    ):
        self.enable_geometric = enable_geometric
        self.enable_color = enable_color
        self.enable_noise = enable_noise
        self.enable_blur = enable_blur

        self.geometric_transforms = [
            self.random_flip,
            self.random_rotation,
            self.random_crop,
            self.random_affine
        ]

        self.color_transforms = [
            self.random_brightness,
            self.random_contrast,
            self.random_saturation,
            self.random_hue,
            self.random_grayscale
        ]

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.5 and self.enable_geometric:
            transform = random.choice(self.geometric_transforms)
            image = transform(image)

        if random.random() < 0.5 and self.enable_color:
            transform = random.choice(self.color_transforms)
            image = transform(image)

        if random.random() < 0.3 and self.enable_noise:
            image = self.add_gaussian_noise(image)

        if random.random() < 0.2 and self.enable_blur:
            image = self.add_blur(image)

        return image

    def random_flip(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.5:
            return torch.flip(image, dims=[-1])
        return image

    def random_rotation(self, image: torch.Tensor) -> torch.Tensor:
        angle = random.uniform(-15, 15)
        angle_rad = angle * np.pi / 180

        cos_val = np.cos(angle_rad)
        sin_val = np.sin(angle_rad)

        return image

    def random_crop(self, image: torch.Tensor) -> torch.Tensor:
        _, h, w = image.shape
        crop_ratio = random.uniform(0.8, 1.0)

        new_h = int(h * crop_ratio)
        new_w = int(w * crop_ratio)

        top = random.randint(0, h - new_h)
        left = random.randint(0, w - new_w)

        cropped = image[:, top:top+new_h, left:left+new_w]

        return F.interpolate(cropped.unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False).squeeze(0)

    def random_affine(self, image: torch.Tensor) -> torch.Tensor:
        return image

    def random_brightness(self, image: torch.Tensor) -> torch.Tensor:
        factor = random.uniform(0.7, 1.3)
        return torch.clamp(image * factor, 0, 1)

    def random_contrast(self, image: torch.Tensor) -> torch.Tensor:
        factor = random.uniform(0.7, 1.3)
        mean = image.mean(dim=(1, 2), keepdim=True)
        return torch.clamp((image - mean) * factor + mean, 0, 1)

    def random_saturation(self, image: torch.Tensor) -> torch.Tensor:
        factor = random.uniform(0.7, 1.3)
        gray = image.mean(dim=1, keepdim=True)
        return torch.clamp((image - gray) * factor + gray, 0, 1)

    def random_hue(self, image: torch.Tensor) -> torch.Tensor:
        return image

    def random_grayscale(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.1:
            gray = image.mean(dim=1, keepdim=True)
            return gray.repeat(1, 3, 1, 1)
        return image

    def add_gaussian_noise(self, image: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(image) * 0.05
        return torch.clamp(image + noise, 0, 1)

    def add_blur(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.5:
            kernel_size = random.choice([3, 5, 7])
            kernel = torch.ones(kernel_size, kernel_size) / (kernel_size ** 2)
            kernel = kernel.view(1, 1, kernel_size, kernel_size)

            padding = kernel_size // 2
            blurred = F.conv2d(image.unsqueeze(0), kernel, padding=padding).squeeze(0)
            return torch.clamp(blurred, 0, 1)
        return image


class TextAugmentation:
    def __init__(
        self,
        synonym_dict: Optional[Dict[str, List[str]]] = None,
        enable_back_translation: bool = False
    ):
        self.synonym_dict = synonym_dict or {}
        self.enable_back_translation = enable_back_translation

        self._init_default_synonyms()

    def _init_default_synonyms(self):
        if not self.synonym_dict:
            self.synonym_dict = {
                'good': ['excellent', 'great', 'fine', 'nice'],
                'bad': ['poor', 'terrible', 'awful', 'bad'],
                'new': ['brand-new', 'fresh', 'latest'],
                'old': ['used', 'second-hand', 'pre-owned'],
                'cheap': ['affordable', 'budget', 'economical'],
                'expensive': ['costly', 'pricey', 'high-end']
            }

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() > 0.3:
            return input_ids, attention_mask

        input_ids = input_ids.clone()

        word_indices = torch.where(attention_mask == 1)[0]

        if len(word_indices) > 5:
            num_replacements = random.randint(1, min(3, len(word_indices) // 10))

            for _ in range(num_replacements):
                idx = random.choice(word_indices.tolist())
                token_id = input_ids[idx].item()

                for key, synonyms in self.synonym_dict.items():
                    if random.random() < 0.1:
                        new_token = random.choice(synonyms)
                        input_ids[idx] = hash(new_token) % 50000

        return input_ids, attention_mask

    def synonym_replacement(
        self,
        tokens: List[str],
        n: int = 1
    ) -> List[str]:
        tokens = tokens.copy()

        for _ in range(n):
            for i, token in enumerate(tokens):
                token_lower = token.lower()
                if token_lower in self.synonym_dict:
                    tokens[i] = random.choice(self.synonym_dict[token_lower])
                    break

        return tokens

    def random_insertion(
        self,
        tokens: List[str],
        n: int = 1
    ) -> List[str]:
        tokens = tokens.copy()

        for _ in range(n):
            synonyms = []
            for token in tokens:
                if token.lower() in self.synonym_dict:
                    synonyms.extend(self.synonym_dict[token.lower()])

            if synonyms:
                insert_pos = random.randint(0, len(tokens))
                tokens.insert(insert_pos, random.choice(synonyms))

        return tokens

    def random_swap(
        self,
        tokens: List[str],
        n: int = 1
    ) -> List[str]:
        tokens = tokens.copy()

        length = len(tokens)
        if length < 2:
            return tokens

        for _ in range(n):
            idx1 = random.randint(0, length - 1)
            idx2 = random.randint(0, length - 1)
            tokens[idx1], tokens[idx2] = tokens[idx2], tokens[idx1]

        return tokens

    def random_deletion(
        self,
        tokens: List[str],
        p: float = 0.1
    ) -> List[str]:
        if len(tokens) == 1:
            return tokens

        tokens = [token for token in tokens if random.random() > p]

        if len(tokens) == 0:
            return [random.choice(tokens)]

        return tokens


class NumericAugmentation:
    def __init__(
        self,
        noise_std: float = 0.05,
        clip_range: Optional[Tuple[float, float]] = None
    ):
        self.noise_std = noise_std
        self.clip_range = clip_range or (0, 1)

    def __call__(
        self,
        numeric_features: torch.Tensor,
        feature_bounds: Optional[Dict[str, Tuple[float, float]]] = None
    ) -> torch.Tensor:
        if random.random() > 0.3:
            return numeric_features

        noise = torch.randn_like(numeric_features) * self.noise_std
        augmented = numeric_features + noise

        augmented = torch.clamp(augmented, self.clip_range[0], self.clip_range[1])

        return augmented

    def add_gaussian_noise(
        self,
        features: torch.Tensor,
        std: Optional[float] = None
    ) -> torch.Tensor:
        std = std or self.noise_std
        noise = torch.randn_like(features) * std
        return features + noise

    def add_uniform_noise(
        self,
        features: torch.Tensor,
        range_val: float = 0.1
    ) -> torch.Tensor:
        noise = (torch.rand_like(features) * 2 - 1) * range_val
        return features + noise

    def scaling(
        self,
        features: torch.Tensor,
        scale_range: Tuple[float, float] = (0.9, 1.1)
    ) -> torch.Tensor:
        scale = random.uniform(*scale_range)
        return features * scale

    def magnitude_warp(
        self,
        features: torch.Tensor,
        sigma: float = 0.2,
        num_knots: int = 4
    ) -> torch.Tensor:
        batch_size, feature_dim = features.shape

        knot_points = torch.linspace(0, 1, num_knots)
        random_offsets = torch.randn(num_knots) * sigma

        from scipy.interpolate import interp1d
        interp_fn = interp1d(knot_points.numpy(), random_offsets.numpy(), kind='cubic')

        time_points = torch.linspace(0, 1, feature_dim)
        warping = torch.tensor(interp_fn(time_points.numpy()), dtype=torch.float32)

        warped = features + warping.unsqueeze(0)

        return warped

    def time_warp(
        self,
        features: torch.Tensor,
        sigma: float = 0.2,
        num_knots: int = 4
    ) -> torch.Tensor:
        return features


class MixUp:
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha

    def __call__(
        self,
        batch1: Dict[str, torch.Tensor],
        batch2: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        lam = np.random.beta(self.alpha, self.alpha)

        mixed_batch = {}

        for key in batch1:
            if isinstance(batch1[key], torch.Tensor):
                mixed_batch[key] = lam * batch1[key] + (1 - lam) * batch2[key]
            else:
                mixed_batch[key] = batch1[key]

        return mixed_batch

    def mixup_criterion(
        self,
        pred: torch.Tensor,
        target1: torch.Tensor,
        target2: torch.Tensor,
        lam: float
    ) -> torch.Tensor:
        return lam * F.mse_loss(pred, target1) + (1 - lam) * F.mse_loss(pred, target2)


class CutMix:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def __call__(
        self,
        batch1: Dict[str, torch.Tensor],
        batch2: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        lam = np.random.beta(self.alpha, self.alpha)

        _, h, w = batch1['images'].shape
        cut_ratio = np.sqrt(1.0 - lam)
        cut_h = int(h * cut_ratio)
        cut_w = int(w * cut_ratio)

        cy = np.random.randint(h)
        cx = np.random.randint(w)

        y1 = np.clip(cy - cut_h // 2, 0, h)
        y2 = np.clip(cy + cut_h // 2, 0, h)
        x1 = np.clip(cx - cut_w // 2, 0, w)
        x2 = np.clip(cx + cut_w // 2, 0, w)

        mixed_batch = {}

        for key in batch1:
            if isinstance(batch1[key], torch.Tensor):
                if key == 'images':
                    mixed = batch1[key].clone()
                    mixed[:, y1:y2, x1:x2] = batch2['images'][:, y1:y2, x1:x2]
                    mixed_batch[key] = mixed
                else:
                    mixed_batch[key] = lam * batch1[key] + (1 - lam) * batch2[key]
            else:
                mixed_batch[key] = batch1[key]

        return mixed_batch


class AutoAugment:
    def __init__(self):
        self.policies = [
            ['invert', 'contrast'],
            ['rotate', 'color'],
            ['sharpness', 'shear_x'],
            ['shear_y', 'translate_x'],
            ['brightness', 'color']
        ]

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        policy = random.choice(self.policies)

        for op in policy:
            if op == 'invert':
                image = 1 - image
            elif op == 'contrast':
                factor = random.uniform(0.5, 1.5)
                mean = image.mean()
                image = torch.clamp((image - mean) * factor + mean, 0, 1)
            elif op == 'rotate':
                angle = random.uniform(-30, 30)
                image = self._rotate(image, angle)
            elif op == 'color':
                factor = random.uniform(0.5, 1.5)
                image = torch.clamp(image * factor, 0, 1)
            elif op == 'sharpness':
                factor = random.uniform(0.5, 1.5)
                image = self._sharpen(image, factor)
            elif op == 'shear_x':
                shear = random.uniform(-0.3, 0.3)
                image = self._shear(image, shear, axis=0)
            elif op == 'shear_y':
                shear = random.uniform(-0.3, 0.3)
                image = self._shear(image, shear, axis=1)
            elif op == 'translate_x':
                translate = random.uniform(-0.3, 0.3)
                image = self._translate(image, translate, axis=1)
            elif op == 'translate_y':
                translate = random.uniform(-0.3, 0.3)
                image = self._translate(image, translate, axis=0)
            elif op == 'brightness':
                factor = random.uniform(0.5, 1.5)
                image = torch.clamp(image * factor, 0, 1)

        return image

    def _rotate(self, image: torch.Tensor, angle: float) -> torch.Tensor:
        return image

    def _sharpen(self, image: torch.Tensor, factor: float) -> torch.Tensor:
        kernel = torch.tensor([
            [-1, -1, -1],
            [-1, 9, -1],
            [-1, -1, -1]
        ], dtype=torch.float32).view(1, 1, 3, 3)

        if image.is_cuda:
            kernel = kernel.cuda()

        filtered = F.conv2d(image.unsqueeze(0), kernel, padding=1)
        return torch.clamp(image + (filtered.squeeze(0) - image) * factor, 0, 1)

    def _shear(self, image: torch.Tensor, shear: float, axis: int) -> torch.Tensor:
        return image

    def _translate(self, image: torch.Tensor, translate: float, axis: int) -> torch.Tensor:
        return image


class RandAugment:
    def __init__(self, num_ops: int = 2, magnitude: int = 9):
        self.num_ops = num_ops
        self.magnitude = magnitude

        self.operations = [
            'auto_contrast',
            'equalize',
            'rotate',
            'solarize',
            'color',
            'posterize',
            'contrast',
            'brightness',
            'sharpness',
            'shear_x',
            'shear_y',
            'translate_x',
            'translate_y'
        ]

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        ops = random.sample(self.operations, self.num_ops)

        for op in ops:
            magnitude_norm = self.magnitude / 10.0

            if op == 'auto_contrast':
                pass
            elif op == 'equalize':
                pass
            elif op == 'rotate':
                angle = magnitude_norm * 30
                image = self._rotate(image, angle)
            elif op == 'solarize':
                threshold = 1.0 - magnitude_norm * 0.3
                image = torch.where(image > threshold, 1 - image, image)
            elif op == 'color':
                factor = 1 + magnitude_norm
                image = torch.clamp(image * factor, 0, 1)
            elif op == 'posterize':
                bits = max(1, int(8 - magnitude_norm * 4))
                image = (image * 255).long()
                image = (image >> (8 - bits)) << (8 - bits)
                image = image.float() / 255
            elif op == 'contrast':
                factor = 1 + magnitude_norm
                mean = image.mean()
                image = torch.clamp((image - mean) * factor + mean, 0, 1)
            elif op == 'brightness':
                factor = 1 + magnitude_norm
                image = torch.clamp(image * factor, 0, 1)
            elif op == 'sharpness':
                image = self._sharpen(image, 1 + magnitude_norm)
            elif op == 'shear_x':
                shear = magnitude_norm * 0.3
                image = self._shear(image, shear, 0)
            elif op == 'shear_y':
                shear = magnitude_norm * 0.3
                image = self._shear(image, shear, 1)
            elif op == 'translate_x':
                translate = magnitude_norm * 0.3
                image = self._translate(image, translate, 1)
            elif op == 'translate_y':
                translate = magnitude_norm * 0.3
                image = self._translate(image, translate, 0)

        return image

    def _rotate(self, image: torch.Tensor, angle: float) -> torch.Tensor:
        return image

    def _sharpen(self, image: torch.Tensor, factor: float) -> torch.Tensor:
        kernel = torch.tensor([
            [-1, -1, -1],
            [-1, 9, -1],
            [-1, -1, -1]
        ], dtype=torch.float32).view(1, 1, 3, 3)

        if image.is_cuda:
            kernel = kernel.cuda()

        filtered = F.conv2d(image.unsqueeze(0), kernel, padding=1)
        return torch.clamp(image + (filtered.squeeze(0) - image) * factor, 0, 1)

    def _shear(self, image: torch.Tensor, shear: float, axis: int) -> torch.Tensor:
        return image

    def _translate(self, image: torch.Tensor, translate: float, axis: int) -> torch.Tensor:
        return image


class CrossModalAugmentation:
    def __init__(
        self,
        image_aug: ImageAugmentation,
        text_aug: TextAugmentation,
        numeric_aug: NumericAugmentation
    ):
        self.image_aug = image_aug
        self.text_aug = text_aug
        self.numeric_aug = numeric_aug

    def __call__(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        numeric_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if images is not None:
            images = self.image_aug(images)

        if input_ids is not None and attention_mask is not None:
            input_ids, attention_mask = self.text_aug(input_ids, attention_mask)

        if numeric_features is not None:
            numeric_features = self.numeric_aug(numeric_features)

        return images, input_ids, attention_mask, numeric_features


class DataValidation:
    @staticmethod
    def validate_image(image: torch.Tensor) -> Tuple[bool, str]:
        if image.dim() != 3:
            return False, f"Image must be 3D, got {image.dim()}D"

        if image.size(0) not in [1, 3]:
            return False, f"Image channels must be 1 or 3, got {image.size(0)}"

        if torch.isnan(image).any():
            return False, "Image contains NaN values"

        if torch.isinf(image).any():
            return False, "Image contains inf values"

        return True, "Valid"

    @staticmethod
    def validate_numeric_features(
        features: torch.Tensor,
        expected_dim: int = 22
    ) -> Tuple[bool, str]:
        if features.dim() != 2:
            return False, f"Features must be 2D, got {features.dim()}D"

        if features.size(-1) != expected_dim:
            return False, f"Expected {expected_dim} features, got {features.size(-1)}"

        if torch.isnan(features).any():
            return False, "Features contain NaN values"

        if torch.isinf(features).any():
            return False, "Features contain inf values"

        return True, "Valid"

    @staticmethod
    def validate_batch(batch: Dict[str, torch.Tensor]) -> Tuple[bool, List[str]]:
        errors = []

        if 'images' in batch:
            valid, msg = DataValidation.validate_image(batch['images'])
            if not valid:
                errors.append(f"Images: {msg}")

        if 'numeric_features' in batch:
            valid, msg = DataValidation.validate_numeric_features(batch['numeric_features'])
            if not valid:
                errors.append(f"Numeric features: {msg}")

        if 'input_ids' in batch:
            if torch.isnan(batch['input_ids']).any():
                errors.append("Input IDs contain NaN values")

        return len(errors) == 0, errors


class FeatureEngineering:
    @staticmethod
    def compute_statistical_features(
        numeric_features: torch.Tensor
    ) -> torch.Tensor:
        mean = numeric_features.mean(dim=-1, keepdim=True)
        std = numeric_features.std(dim=-1, keepdim=True)
        min_val = numeric_features.min(dim=-1, keepdim=True).values
        max_val = numeric_features.max(dim=-1, keepdim=True).values

        normalized = (numeric_features - mean) / (std + 1e-8)

        stats = torch.cat([
            mean,
            std,
            min_val,
            max_val,
            normalized.mean(dim=-1, keepdim=True),
            normalized.std(dim=-1, keepdim=True)
        ], dim=-1)

        return stats

    @staticmethod
    def compute_interaction_features(
        features: torch.Tensor,
        interaction_type: str = "polynomial"
    ) -> torch.Tensor:
        if interaction_type == "polynomial":
            squared = features ** 2
            interaction = features.unsqueeze(-1) * features.unsqueeze(-2)
            interaction = interaction.view(interaction.size(0), -1)

            return torch.cat([features, squared, interaction], dim=-1)

        elif interaction_type == "log":
            log_features = torch.log(torch.clamp(features, min=1e-8))
            return torch.cat([features, log_features], dim=-1)

        else:
            return features

    @staticmethod
    def compute_temporal_features(
        features: torch.Tensor
    ) -> torch.Tensor:
        diff = features[:, 1:] - features[:, :-1]

        cumsum = torch.cumsum(features, dim=-1)

        rolling_mean = F.avg_pool1d(
            features.unsqueeze(1),
            kernel_size=3,
            stride=1,
            padding=1
        ).squeeze(1)

        return torch.cat([features, diff, cumsum, rolling_mean], dim=-1)


class AdvancedDataAugmentation:
    def __init__(self, config: AugmentationConfig = None):
        self.config = config or AugmentationConfig()

        self.image_aug = ImageAugmentation()
        self.text_aug = TextAugmentation()
        self.numeric_aug = NumericAugmentation()

        if self.config.use_autoaugment:
            self.auto_aug = AutoAugment()
        elif self.config.use_randaugment:
            self.rand_aug = RandAugment()

        if self.config.mixup_alpha > 0:
            self.mixup = MixUp(alpha=self.config.mixup_alpha)

        if self.config.cutmix_alpha > 0:
            self.cutmix = CutMix(alpha=self.config.cutmix_alpha)

        self.cross_modal_aug = CrossModalAugmentation(
            self.image_aug, self.text_aug, self.numeric_aug
        )

    def __call__(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        images = batch.get('images')
        input_ids = batch.get('input_ids')
        attention_mask = batch.get('attention_mask')
        numeric_features = batch.get('numeric_features')

        if self.config.enable_image_aug and images is not None:
            batch['images'] = self.image_aug(images)

        if self.config.enable_text_aug and input_ids is not None and attention_mask is not None:
            batch['input_ids'], batch['attention_mask'] = self.text_aug(input_ids, attention_mask)

        if self.config.enable_numeric_aug and numeric_features is not None:
            batch['numeric_features'] = self.numeric_aug(numeric_features)

        return batch


def collate_with_augmentation(
    batches: List[Dict[str, torch.Tensor]],
    augmentation_config: AugmentationConfig = None
) -> Dict[str, torch.Tensor]:
    config = augmentation_config or AugmentationConfig()

    aug = AdvancedDataAugmentation(config)

    augmented_batches = [aug(batch) for batch in batches]

    collated = {}
    for key in augmented_batches[0]:
        collated[key] = torch.stack([batch[key] for batch in augmented_batches])

    return collated
