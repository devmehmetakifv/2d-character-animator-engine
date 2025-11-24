"""
Image utility functions for loading, saving, and manipulating images.
Uses Pillow for pixel-art aware image processing.
"""

import base64
import io
from pathlib import Path
from typing import Optional, Tuple, Union

from PIL import Image
import numpy as np


def load_image(path: Union[str, Path]) -> Image.Image:
    """
    Load an image from disk.
    
    Args:
        path: Path to the image file
        
    Returns:
        PIL Image in RGBA mode
    """
    img = Image.open(path)
    return img.convert("RGBA")


def save_image(image: Image.Image, path: Union[str, Path], optimize: bool = True) -> None:
    """
    Save an image to disk.
    
    Args:
        image: PIL Image to save
        path: Output path
        optimize: Whether to optimize the PNG
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "PNG", optimize=optimize)


def image_to_base64(image: Image.Image) -> str:
    """
    Convert a PIL Image to base64 string for API calls.
    
    Args:
        image: PIL Image
        
    Returns:
        Base64 encoded string
    """
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def base64_to_image(b64_string: str) -> Image.Image:
    """
    Convert a base64 string to PIL Image.
    
    Args:
        b64_string: Base64 encoded image data
        
    Returns:
        PIL Image
    """
    image_data = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(image_data)).convert("RGBA")


def load_image_as_base64(path: Union[str, Path]) -> str:
    """
    Load an image file and return as base64 string.
    
    Args:
        path: Path to image file
        
    Returns:
        Base64 encoded string
    """
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_image_dimensions(image: Image.Image) -> Tuple[int, int]:
    """
    Get image dimensions.
    
    Args:
        image: PIL Image
        
    Returns:
        Tuple of (width, height)
    """
    return image.size


def resize_pixel_art(
    image: Image.Image,
    target_size: Tuple[int, int],
    maintain_aspect: bool = True
) -> Image.Image:
    """
    Resize pixel art using nearest-neighbor interpolation to preserve hard edges.
    
    Args:
        image: Source PIL Image
        target_size: Target (width, height)
        maintain_aspect: Whether to maintain aspect ratio
        
    Returns:
        Resized PIL Image
    """
    if maintain_aspect:
        # Calculate aspect-ratio preserving size
        orig_width, orig_height = image.size
        target_width, target_height = target_size
        
        width_ratio = target_width / orig_width
        height_ratio = target_height / orig_height
        ratio = min(width_ratio, height_ratio)
        
        new_width = int(orig_width * ratio)
        new_height = int(orig_height * ratio)
        target_size = (new_width, new_height)
    
    return image.resize(target_size, resample=Image.Resampling.NEAREST)


def scale_pixel_art(image: Image.Image, scale_factor: int) -> Image.Image:
    """
    Scale pixel art by an integer factor using nearest-neighbor.
    
    Args:
        image: Source PIL Image
        scale_factor: Integer scale multiplier (2, 3, 4, etc.)
        
    Returns:
        Scaled PIL Image
    """
    width, height = image.size
    new_size = (width * scale_factor, height * scale_factor)
    return image.resize(new_size, resample=Image.Resampling.NEAREST)


def crop_to_content(image: Image.Image, padding: int = 0) -> Image.Image:
    """
    Crop image to its non-transparent content.
    
    Args:
        image: PIL Image with alpha channel
        padding: Extra padding pixels around content
        
    Returns:
        Cropped PIL Image
    """
    # Get bounding box of non-transparent pixels
    bbox = image.getbbox()
    
    if bbox is None:
        return image
    
    # Add padding
    left, upper, right, lower = bbox
    left = max(0, left - padding)
    upper = max(0, upper - padding)
    right = min(image.width, right + padding)
    lower = min(image.height, lower + padding)
    
    return image.crop((left, upper, right, lower))


def add_padding(
    image: Image.Image,
    target_size: Tuple[int, int],
    anchor: str = "center"
) -> Image.Image:
    """
    Add transparent padding to image to reach target size.
    
    Args:
        image: Source PIL Image
        target_size: Target (width, height)
        anchor: Position anchor - "center", "bottom-center", "top-center"
        
    Returns:
        Padded PIL Image
    """
    target_width, target_height = target_size
    
    # Create transparent canvas
    result = Image.new("RGBA", (target_width, target_height), (0, 0, 0, 0))
    
    # Calculate position based on anchor
    img_width, img_height = image.size
    
    if anchor == "center":
        x = (target_width - img_width) // 2
        y = (target_height - img_height) // 2
    elif anchor == "bottom-center":
        x = (target_width - img_width) // 2
        y = target_height - img_height
    elif anchor == "top-center":
        x = (target_width - img_width) // 2
        y = 0
    else:
        x = (target_width - img_width) // 2
        y = (target_height - img_height) // 2
    
    result.paste(image, (x, y), image)
    return result


def ensure_square(image: Image.Image) -> Image.Image:
    """
    Ensure image is square by adding transparent padding.
    
    Args:
        image: Source PIL Image
        
    Returns:
        Square PIL Image
    """
    width, height = image.size
    size = max(width, height)
    return add_padding(image, (size, size), anchor="center")


def create_transparency_mask(image: Image.Image) -> Image.Image:
    """
    Create a mask image from the alpha channel.
    White = opaque, Black = transparent.
    
    Args:
        image: Source RGBA image
        
    Returns:
        Grayscale mask image
    """
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    
    # Extract alpha channel
    alpha = image.split()[3]
    
    return alpha


def apply_alpha_from_reference(
    image: Image.Image,
    reference: Image.Image
) -> Image.Image:
    """
    Apply the alpha channel from a reference image.
    
    Args:
        image: Image to modify
        reference: Image with desired alpha channel
        
    Returns:
        Image with new alpha channel
    """
    if reference.mode != "RGBA":
        reference = reference.convert("RGBA")
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    
    # Get alpha from reference
    ref_alpha = reference.split()[3]
    
    # Apply to image
    r, g, b, _ = image.split()
    return Image.merge("RGBA", (r, g, b, ref_alpha))
