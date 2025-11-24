"""
Character Analyzer Module
Uses GPT-4.1 Vision to analyze pixel art characters and extract style metadata.
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple
from pathlib import Path

from openai import OpenAI
from PIL import Image

from ..utils.image_utils import load_image, image_to_base64, load_image_as_base64
from ..utils.color_utils import (
    extract_palette,
    palette_to_hex,
    describe_palette_for_prompt,
    ColorPalette
)
from ..utils.cost_tracker import get_tracker


@dataclass
class CharacterAnalysis:
    """Structured analysis of a pixel art character."""
    
    # Visual properties
    width: int
    height: int
    pixel_scale: int  # Estimated pixel size (1 = true pixel art, 2+ = scaled)
    
    # Color information
    palette: List[str]  # Hex colors
    palette_size: int
    dominant_color: str
    
    # Character description
    character_type: str  # e.g., "humanoid", "creature", "robot"
    view_angle: str  # e.g., "side", "front", "3/4"
    pose: str  # e.g., "standing", "idle", "walking"
    
    # Style descriptors
    art_style: str  # e.g., "retro 8-bit", "modern pixel art", "16-bit"
    outline_style: str  # e.g., "black outline", "no outline", "colored outline"
    shading_style: str  # e.g., "flat", "dithered", "gradient"
    
    # Character features
    has_animation_ready_limbs: bool
    notable_features: List[str]  # e.g., ["hat", "sword", "cape"]
    
    # Raw LLM description
    full_description: str
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_dict(cls, data: dict) -> "CharacterAnalysis":
        """Create from dictionary."""
        return cls(**data)
    
    def get_generation_prompt_context(self) -> str:
        """
        Generate context string for use in frame generation prompts.
        """
        return (
            f"{self.art_style} pixel art character, "
            f"{self.view_angle} view, "
            f"{self.character_type}, "
            f"{self.outline_style}, "
            f"{self.shading_style} shading, "
            f"color palette: {', '.join(self.palette[:6])}, "
            f"features: {', '.join(self.notable_features)}"
        )


class CharacterAnalyzer:
    """
    Analyzes pixel art characters using GPT-4.1 Vision.
    Extracts style, colors, and structural information for consistent animation.
    """
    
    ANALYSIS_PROMPT = """Analyze this pixel art character image in detail. 
I need to generate animation frames that match this character's exact style.

Please provide a JSON response with the following structure:
{
    "character_type": "humanoid/creature/robot/etc",
    "view_angle": "side/front/3-4/back",
    "pose": "standing/idle/walking/etc",
    "art_style": "describe the pixel art style (e.g., retro 8-bit, modern 16-bit, etc)",
    "outline_style": "black outline/no outline/colored outline/etc",
    "shading_style": "flat/dithered/gradient/cel-shaded",
    "has_animation_ready_limbs": true/false,
    "notable_features": ["list", "of", "distinctive", "features"],
    "pixel_scale": 1,
    "full_description": "A detailed description of the character suitable for image generation prompts"
}

Focus on details that would help recreate this exact character in different poses.
Be specific about colors, proportions, and art style.
Return ONLY valid JSON, no markdown or explanation."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4.1", track_costs: bool = True):
        """
        Initialize the character analyzer.
        
        Args:
            api_key: OpenAI API key (uses env var if not provided)
            model: Vision model to use (default: gpt-4.1)
            track_costs: Whether to track API costs
        """
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.track_costs = track_costs
    
    def analyze(self, image_path: str) -> CharacterAnalysis:
        """
        Analyze a character image and return structured analysis.
        
        Args:
            image_path: Path to the character PNG file
            
        Returns:
            CharacterAnalysis object with all extracted metadata
        """
        # Load image and extract basic info
        image = load_image(image_path)
        width, height = image.size
        
        # Extract color palette locally (more accurate than LLM)
        palette_rgba = extract_palette(image, max_colors=16)
        palette_hex = palette_to_hex(palette_rgba)
        
        # Get LLM analysis
        b64_image = load_image_as_base64(image_path)
        llm_analysis = self._get_llm_analysis(b64_image, width, height)
        
        # Combine local and LLM analysis
        return CharacterAnalysis(
            width=width,
            height=height,
            pixel_scale=llm_analysis.get("pixel_scale", 1),
            palette=palette_hex,
            palette_size=len(palette_hex),
            dominant_color=palette_hex[0] if palette_hex else "#000000",
            character_type=llm_analysis.get("character_type", "humanoid"),
            view_angle=llm_analysis.get("view_angle", "side"),
            pose=llm_analysis.get("pose", "standing"),
            art_style=llm_analysis.get("art_style", "pixel art"),
            outline_style=llm_analysis.get("outline_style", "black outline"),
            shading_style=llm_analysis.get("shading_style", "flat"),
            has_animation_ready_limbs=llm_analysis.get("has_animation_ready_limbs", True),
            notable_features=llm_analysis.get("notable_features", []),
            full_description=llm_analysis.get("full_description", "")
        )
    
    def _get_llm_analysis(self, b64_image: str, image_width: int = 64, image_height: int = 64) -> dict:
        """
        Get character analysis from GPT-4.1 Vision.
        
        Args:
            b64_image: Base64 encoded image
            image_width: Width of the image for token estimation
            image_height: Height of the image for token estimation
            
        Returns:
            Dictionary with analysis results
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": self.ANALYSIS_PROMPT
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{b64_image}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=1000,
                temperature=0.3  # Lower temperature for consistent analysis
            )
            
            # Track costs if enabled
            if self.track_costs:
                tracker = get_tracker()
                usage = response.usage
                # Estimate image tokens
                image_tokens = tracker.estimate_vision_tokens(image_width, image_height, "high")
                tracker.track_vision_api(
                    model=self.model,
                    input_tokens=usage.prompt_tokens if usage else 500,
                    output_tokens=usage.completion_tokens if usage else 300,
                    image_tokens=image_tokens,
                    description="Character analysis"
                )
            
            # Parse JSON response
            content = response.choices[0].message.content
            
            # Clean up response if it contains markdown
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            return json.loads(content.strip())
            
        except json.JSONDecodeError as e:
            print(f"Warning: Could not parse LLM response as JSON: {e}")
            return {}
        except Exception as e:
            print(f"Warning: LLM analysis failed: {e}")
            return {}
    
    def get_style_prompt(self, analysis: CharacterAnalysis) -> str:
        """
        Generate a detailed style prompt for frame generation.
        
        Args:
            analysis: CharacterAnalysis object
            
        Returns:
            Detailed prompt string for image generation
        """
        return (
            f"{analysis.art_style} style, "
            f"{analysis.outline_style}, "
            f"{analysis.shading_style} shading, "
            f"{analysis.view_angle} view, "
            f"exact colors: {', '.join(analysis.palette[:8])}, "
            f"{analysis.width}x{analysis.height} pixels, "
            f"transparent background, "
            f"matching style exactly: {analysis.full_description}"
        )


def analyze_character(image_path: str, api_key: Optional[str] = None) -> CharacterAnalysis:
    """
    Convenience function to analyze a character image.
    
    Args:
        image_path: Path to character image
        api_key: Optional OpenAI API key
        
    Returns:
        CharacterAnalysis object
    """
    analyzer = CharacterAnalyzer(api_key=api_key)
    return analyzer.analyze(image_path)
