"""
Color utility functions for palette extraction and color matching.
Essential for maintaining pixel art style consistency across generated frames.
"""

from collections import Counter
from typing import List, Tuple, Optional
import colorsys

from PIL import Image
import numpy as np


# Type aliases
RGB = Tuple[int, int, int]
RGBA = Tuple[int, int, int, int]
ColorPalette = List[RGBA]


def extract_palette(
    image: Image.Image,
    max_colors: int = 16,
    ignore_transparent: bool = True
) -> ColorPalette:
    """
    Extract the color palette from a pixel art image.
    
    Args:
        image: Source PIL Image
        max_colors: Maximum number of colors to extract
        ignore_transparent: Whether to ignore fully transparent pixels
        
    Returns:
        List of RGBA color tuples sorted by frequency
    """
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    
    # Get all pixels
    pixels = list(image.getdata())
    
    # Filter out transparent pixels if requested
    if ignore_transparent:
        pixels = [p for p in pixels if p[3] > 0]
    
    # Count color frequencies
    color_counts = Counter(pixels)
    
    # Get most common colors
    most_common = color_counts.most_common(max_colors)
    
    return [color for color, count in most_common]


def palette_to_hex(palette: ColorPalette) -> List[str]:
    """
    Convert a color palette to hex strings.
    
    Args:
        palette: List of RGBA tuples
        
    Returns:
        List of hex color strings (e.g., "#FF5733")
    """
    hex_colors = []
    for r, g, b, a in palette:
        hex_colors.append(f"#{r:02X}{g:02X}{b:02X}")
    return hex_colors


def hex_to_rgb(hex_color: str) -> RGB:
    """
    Convert hex color string to RGB tuple.
    
    Args:
        hex_color: Hex color string (e.g., "#FF5733" or "FF5733")
        
    Returns:
        RGB tuple
    """
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def find_closest_color(color: RGBA, palette: ColorPalette) -> RGBA:
    """
    Find the closest color in the palette using Euclidean distance.
    
    Args:
        color: Target RGBA color
        palette: List of palette colors
        
    Returns:
        Closest matching color from palette
    """
    if not palette:
        return color
    
    min_distance = float('inf')
    closest = palette[0]
    
    r, g, b, a = color
    
    for p_color in palette:
        pr, pg, pb, pa = p_color
        # Weighted distance (human eye is more sensitive to green)
        distance = (
            ((r - pr) * 0.30) ** 2 +
            ((g - pg) * 0.59) ** 2 +
            ((b - pb) * 0.11) ** 2
        )
        
        if distance < min_distance:
            min_distance = distance
            closest = p_color
    
    return closest


def quantize_to_palette(
    image: Image.Image,
    palette: ColorPalette,
    dither: bool = False
) -> Image.Image:
    """
    Quantize an image to use only colors from the given palette.
    
    Args:
        image: Source PIL Image
        palette: Target color palette
        dither: Whether to apply dithering (usually False for pixel art)
        
    Returns:
        Quantized PIL Image
    """
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    
    # Create a mapping for all unique colors
    pixels = np.array(image)
    result = pixels.copy()
    
    # Get unique colors in image
    reshaped = pixels.reshape(-1, 4)
    unique_colors = np.unique(reshaped, axis=0)
    
    # Create color mapping
    color_map = {}
    for color in unique_colors:
        color_tuple = tuple(color)
        if color_tuple[3] == 0:  # Keep transparent pixels
            color_map[color_tuple] = color_tuple
        else:
            color_map[color_tuple] = find_closest_color(color_tuple, palette)
    
    # Apply mapping
    for y in range(pixels.shape[0]):
        for x in range(pixels.shape[1]):
            original = tuple(pixels[y, x])
            result[y, x] = color_map[original]
    
    return Image.fromarray(result.astype(np.uint8), "RGBA")


def get_dominant_colors(
    image: Image.Image,
    n_colors: int = 5
) -> List[Tuple[RGBA, float]]:
    """
    Get dominant colors with their percentage coverage.
    
    Args:
        image: Source PIL Image
        n_colors: Number of dominant colors to return
        
    Returns:
        List of (color, percentage) tuples
    """
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    
    pixels = list(image.getdata())
    # Filter out transparent pixels
    opaque_pixels = [p for p in pixels if p[3] > 0]
    
    if not opaque_pixels:
        return []
    
    total = len(opaque_pixels)
    color_counts = Counter(opaque_pixels)
    most_common = color_counts.most_common(n_colors)
    
    return [(color, count / total) for color, count in most_common]


def describe_palette_for_prompt(palette: ColorPalette, max_colors: int = 8) -> str:
    """
    Create a text description of a color palette for use in image generation prompts.
    
    Args:
        palette: Color palette to describe
        max_colors: Maximum number of colors to include
        
    Returns:
        Human-readable color description string
    """
    hex_colors = palette_to_hex(palette[:max_colors])
    
    # Create descriptions
    color_names = []
    for hex_color in hex_colors:
        name = get_color_name(hex_to_rgb(hex_color))
        color_names.append(f"{name} ({hex_color})")
    
    return ", ".join(color_names)


def get_color_name(rgb: RGB) -> str:
    """
    Get an approximate color name for an RGB value.
    
    Args:
        rgb: RGB tuple
        
    Returns:
        Color name string
    """
    r, g, b = rgb
    
    # Convert to HSL for better color naming
    h, l, s = colorsys.rgb_to_hls(r/255, g/255, b/255)
    h = h * 360
    
    # Very dark colors
    if l < 0.15:
        return "black"
    
    # Very light colors
    if l > 0.85:
        return "white"
    
    # Low saturation = gray
    if s < 0.15:
        if l < 0.4:
            return "dark gray"
        elif l > 0.6:
            return "light gray"
        return "gray"
    
    # Color hue names
    if h < 15 or h >= 345:
        base = "red"
    elif h < 45:
        base = "orange"
    elif h < 75:
        base = "yellow"
    elif h < 150:
        base = "green"
    elif h < 195:
        base = "cyan"
    elif h < 255:
        base = "blue"
    elif h < 285:
        base = "purple"
    else:
        base = "pink"
    
    # Add lightness modifier
    if l < 0.35:
        return f"dark {base}"
    elif l > 0.65:
        return f"light {base}"
    
    return base


def calculate_palette_similarity(
    palette1: ColorPalette,
    palette2: ColorPalette
) -> float:
    """
    Calculate similarity between two palettes (0.0 to 1.0).
    
    Args:
        palette1: First palette
        palette2: Second palette
        
    Returns:
        Similarity score (1.0 = identical)
    """
    if not palette1 or not palette2:
        return 0.0
    
    total_distance = 0
    comparisons = 0
    
    for color1 in palette1:
        # Find best match in palette2
        min_dist = float('inf')
        for color2 in palette2:
            r1, g1, b1, _ = color1
            r2, g2, b2, _ = color2
            dist = ((r1-r2)**2 + (g1-g2)**2 + (b1-b2)**2) ** 0.5
            min_dist = min(min_dist, dist)
        total_distance += min_dist
        comparisons += 1
    
    # Normalize: max distance is sqrt(3 * 255^2) ≈ 441
    max_distance = 441.67
    avg_distance = total_distance / comparisons if comparisons > 0 else max_distance
    
    return 1.0 - (avg_distance / max_distance)


def create_palette_image(
    palette: ColorPalette,
    swatch_size: int = 32,
    columns: int = 8
) -> Image.Image:
    """
    Create a visual representation of a color palette.
    
    Args:
        palette: Color palette to visualize
        swatch_size: Size of each color swatch in pixels
        columns: Number of columns in the palette image
        
    Returns:
        PIL Image showing the palette
    """
    n_colors = len(palette)
    rows = (n_colors + columns - 1) // columns
    
    width = columns * swatch_size
    height = rows * swatch_size
    
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    
    for i, color in enumerate(palette):
        x = (i % columns) * swatch_size
        y = (i // columns) * swatch_size
        
        # Draw swatch
        for py in range(swatch_size):
            for px in range(swatch_size):
                image.putpixel((x + px, y + py), color)
    
    return image
