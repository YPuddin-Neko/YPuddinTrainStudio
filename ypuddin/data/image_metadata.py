"""Pillow transparency shared by inspection, training and mask editing."""

from PIL import Image


def transparency_source(image: Image.Image) -> str | None:
    """Identify stored alpha separately from transparency declared in metadata."""
    if any(band.upper() == "A" for band in image.getbands()):
        return "alpha"
    if "transparency" not in image.info:
        return None
    if image.mode == "P":
        return "palette"
    if has_color_key(image):
        return "color_key"
    return "metadata"


def has_alpha(image: Image.Image) -> bool:
    # PNG color keys also apply to RGB and grayscale images, not only palettes.
    return any(band.upper() == "A" for band in image.getbands()) or "transparency" in image.info


def has_color_key(image: Image.Image) -> bool:
    return "transparency" in image.info and (
        image.mode in ("RGB", "L", "I") or image.mode.startswith("I;16")
    )


def has_mask_pixels(image: Image.Image) -> bool:
    """Only a weight below full white changes the training area."""
    gray = image if image.mode == "L" else image.convert("L")
    return gray.getextrema()[0] < 255


def has_transparent_pixels(image: Image.Image) -> bool:
    """Whether any pixel is transparent or semi-transparent; a fully opaque alpha channel is not."""
    alpha = alpha_channel(image)
    return alpha is not None and alpha.getextrema()[0] < 255


def alpha_channel(image: Image.Image) -> Image.Image | None:
    if has_color_key(image) and (image.mode == "I" or image.mode.startswith("I;16")):
        import numpy as np

        key = image.info["transparency"]
        if not isinstance(key, int) or not 0 <= key <= 65535:
            raise ValueError("invalid 16-bit PNG transparency color key")
        # RGBA conversion clamps grayscale samples to 8 bits and loses tRNS.
        # Compare the original samples before creating the 8-bit binary alpha.
        return Image.fromarray((np.asarray(image) != key).astype(np.uint8) * 255)
    return image.convert("RGBA").getchannel("A") if has_alpha(image) else None
