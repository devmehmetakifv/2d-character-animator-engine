"""
Frame Generator Module
Uses GPT-Image-1 to generate animation frames based on pose descriptions.
Includes post-processing for style consistency.
"""

import os
import time
from typing import List, Optional, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from PIL import Image
from tqdm import tqdm

from .analyzer import CharacterAnalysis
from .pose_planner import AnimationPlan, AnimationFrame
from ..utils.image_utils import (
    load_image,
    image_to_base64,
    base64_to_image,
    load_image_as_base64,
    resize_pixel_art,
    crop_to_content,
    add_padding,
    ensure_square
)
from ..utils.color_utils import (
    extract_palette,
    quantize_to_palette,
    palette_to_hex,
    describe_palette_for_prompt
)
from ..utils.cost_tracker import get_tracker


class FrameGenerator:
    """
    Generates animation frames using GPT-Image-1.
    Supports both pure generation and reference-guided generation.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-image-1",
        quality: str = "medium",
        track_costs: bool = True
    ):
        """
        Initialize the frame generator.
        
        Args:
            api_key: OpenAI API key
            model: Image generation model (gpt-image-1, gpt-image-1-mini)
            quality: Image quality (low, medium, high)
            track_costs: Whether to track API costs
        """
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.quality = quality
        self.track_costs = track_costs
    
    def generate_frames(
        self,
        reference_image_path: str,
        character_analysis: CharacterAnalysis,
        animation_plan: AnimationPlan,
        parallel: bool = False,
        progress_callback: Optional[callable] = None
    ) -> List[Image.Image]:
        """
        Generate all animation frames.
        
        Args:
            reference_image_path: Path to the original character image
            character_analysis: Analysis of the character
            animation_plan: Plan with all frame descriptions
            parallel: Whether to generate frames in parallel
            progress_callback: Optional callback for progress updates
            
        Returns:
            List of PIL Images for each frame
        """
        # Load reference and extract palette
        reference_image = load_image(reference_image_path)
        palette = extract_palette(reference_image, max_colors=16)
        
        # Get style context for prompts
        style_context = character_analysis.get_generation_prompt_context()
        
        frames = []
        
        if parallel:
            frames = self._generate_parallel(
                reference_image,
                palette,
                style_context,
                character_analysis,
                animation_plan,
                progress_callback
            )
        else:
            frames = self._generate_sequential(
                reference_image,
                palette,
                style_context,
                character_analysis,
                animation_plan,
                progress_callback
            )
        
        return frames
    
    def _generate_sequential(
        self,
        reference_image: Image.Image,
        palette: List[Tuple],
        style_context: str,
        character_analysis: CharacterAnalysis,
        animation_plan: AnimationPlan,
        progress_callback: Optional[callable]
    ) -> List[Image.Image]:
        """Generate frames one at a time."""
        frames = []
        
        for i, frame_spec in enumerate(tqdm(animation_plan.frames, desc="Generating frames")):
            try:
                frame = self._generate_single_frame(
                    reference_image,
                    palette,
                    style_context,
                    character_analysis,
                    frame_spec,
                    animation_plan.animation_type
                )
                frames.append(frame)
                
                if progress_callback:
                    progress_callback(i + 1, animation_plan.frame_count)
                    
            except Exception as e:
                print(f"Error generating frame {i}: {e}")
                # Use reference as fallback
                frames.append(reference_image.copy())
            
            # Rate limiting - be gentle with the API
            time.sleep(0.5)
        
        return frames
    
    def _generate_parallel(
        self,
        reference_image: Image.Image,
        palette: List[Tuple],
        style_context: str,
        character_analysis: CharacterAnalysis,
        animation_plan: AnimationPlan,
        progress_callback: Optional[callable]
    ) -> List[Image.Image]:
        """Generate frames in parallel (faster but uses more API quota)."""
        frames = [None] * animation_plan.frame_count
        
        def generate_frame(frame_spec):
            return (
                frame_spec.frame_index,
                self._generate_single_frame(
                    reference_image,
                    palette,
                    style_context,
                    character_analysis,
                    frame_spec,
                    animation_plan.animation_type
                )
            )
        
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(generate_frame, frame_spec): frame_spec
                for frame_spec in animation_plan.frames
            }
            
            completed = 0
            for future in as_completed(futures):
                try:
                    idx, frame = future.result()
                    frames[idx] = frame
                    completed += 1
                    
                    if progress_callback:
                        progress_callback(completed, animation_plan.frame_count)
                        
                except Exception as e:
                    frame_spec = futures[future]
                    print(f"Error generating frame {frame_spec.frame_index}: {e}")
                    frames[frame_spec.frame_index] = reference_image.copy()
        
        return frames
    
    def _generate_single_frame(
        self,
        reference_image: Image.Image,
        palette: List[Tuple],
        style_context: str,
        character_analysis: CharacterAnalysis,
        frame_spec: AnimationFrame,
        animation_type: str
    ) -> Image.Image:
        """
        Generate a single animation frame.
        
        Uses GPT-Image-1 with the reference image for style consistency.
        """
        # Build the generation prompt
        prompt = self._build_frame_prompt(
            style_context,
            character_analysis,
            frame_spec,
            animation_type,
            palette
        )
        
        # Generate the frame
        generated_image = self._call_image_api(prompt, reference_image)
        
        # Post-process to match original style
        processed_frame = self._post_process_frame(
            generated_image,
            reference_image,
            palette,
            character_analysis
        )
        
        return processed_frame
    
    def _build_frame_prompt(
        self,
        style_context: str,
        character_analysis: CharacterAnalysis,
        frame_spec: AnimationFrame,
        animation_type: str,
        palette: List[Tuple]
    ) -> str:
        """Build the prompt for frame generation."""
        
        # Color description
        hex_colors = palette_to_hex(palette[:8])
        color_desc = ", ".join(hex_colors)
        
        # Build comprehensive prompt
        prompt_parts = [
            f"Generate a single frame of {animation_type} animation",
            f"Pixel art character in {character_analysis.art_style} style",
            f"{character_analysis.view_angle} view angle",
            f"Pose: {frame_spec.pose_description}",
            f"Motion: {frame_spec.movement_description}",
            f"Character type: {character_analysis.character_type}",
            f"Style: {character_analysis.outline_style}, {character_analysis.shading_style} shading",
            f"EXACT color palette: {color_desc}",
            f"Notable features: {', '.join(character_analysis.notable_features[:5])}",
            f"Image size: {character_analysis.width}x{character_analysis.height} pixels",
            "Transparent background",
            "Single character, centered in frame",
            "Maintain exact same character design as reference",
            "Clean pixel art with no anti-aliasing"
        ]
        
        # Add key changes for this frame
        if frame_spec.key_changes:
            changes = ", ".join(frame_spec.key_changes[:4])
            prompt_parts.append(f"Key pose elements: {changes}")
        
        return ". ".join(prompt_parts)
    
    def _call_image_api(
        self,
        prompt: str,
        reference_image: Image.Image
    ) -> Image.Image:
        """
        Call the GPT-Image-1 API to generate an image.
        """
        try:
            # Convert reference to base64
            ref_b64 = image_to_base64(reference_image)
            
            # Use the images.edit endpoint with the reference
            # This provides better style consistency
            response = self.client.images.edit(
                model=self.model,
                image=self._image_to_file_like(reference_image),
                prompt=prompt,
                n=1,
                size="1024x1024"  # API requirement, we'll resize after
            )
            
            # Track costs
            if self.track_costs:
                tracker = get_tracker()
                # Estimate prompt tokens (~4 chars per token)
                prompt_tokens = len(prompt) // 4
                tracker.track_image_edit(
                    model=self.model,
                    quality=self.quality,
                    count=1,
                    input_tokens=prompt_tokens,
                    description="Frame generation (edit)"
                )
            
            # Get the generated image
            if hasattr(response.data[0], 'b64_json') and response.data[0].b64_json:
                return base64_to_image(response.data[0].b64_json)
            elif hasattr(response.data[0], 'url') and response.data[0].url:
                # Download from URL
                import httpx
                img_data = httpx.get(response.data[0].url).content
                import io
                return Image.open(io.BytesIO(img_data)).convert("RGBA")
            else:
                raise ValueError("No image data in response")
                
        except Exception as e:
            # Check if it's a verification error
            error_str = str(e)
            if "403" in error_str or "verified" in error_str.lower():
                if self.model != "dall-e-3":
                    print(f"Edit API failed (organization not verified), trying generation: {e}")
                    return self._call_generation_api(prompt)
            # Fallback to pure generation if edit fails for other reasons
            print(f"Edit API failed, trying generation: {e}")
            return self._call_generation_api(prompt)
    
    def _call_generation_api(self, prompt: str) -> Image.Image:
        """Fallback to pure image generation."""
        # Map quality for different models
        model = self.model
        quality = self.quality
        size = "1024x1024"
        
        # DALL-E 3 uses different quality values
        if model == "dall-e-3":
            quality = "hd" if self.quality == "high" else "standard"
        
        try:
            response = self.client.images.generate(
                model=model,
                prompt=prompt,
                n=1,
                size=size,
                quality=quality
            )
        except Exception as e:
            # If gpt-image-1 fails with 403, suggest dall-e-3
            if "403" in str(e) or "verified" in str(e).lower():
                raise RuntimeError(
                    f"Model '{model}' requires organization verification. "
                    f"Either verify at https://platform.openai.com/settings/organization/general "
                    f"or use --model dall-e-3 instead."
                ) from e
            raise
        
        # Track costs
        if self.track_costs:
            tracker = get_tracker()
            # Estimate prompt tokens (~4 chars per token)
            prompt_tokens = len(prompt) // 4
            tracker.track_image_generation(
                model=self.model,
                quality=self.quality,
                count=1,
                input_tokens=prompt_tokens,
                description="Frame generation (generate)"
            )
        
        if hasattr(response.data[0], 'b64_json') and response.data[0].b64_json:
            return base64_to_image(response.data[0].b64_json)
        elif hasattr(response.data[0], 'url') and response.data[0].url:
            import httpx
            import io
            img_data = httpx.get(response.data[0].url).content
            return Image.open(io.BytesIO(img_data)).convert("RGBA")
        else:
            raise ValueError("No image data in response")
    
    def _image_to_file_like(self, image: Image.Image):
        """Convert PIL Image to file-like object for API."""
        import io
        buffer = io.BytesIO()
        # Ensure RGBA mode and save as PNG
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        image.save(buffer, format="PNG")
        buffer.seek(0)
        buffer.name = "image.png"
        return buffer
    
    def _post_process_frame(
        self,
        generated: Image.Image,
        reference: Image.Image,
        palette: List[Tuple],
        character_analysis: CharacterAnalysis
    ) -> Image.Image:
        """
        Post-process generated frame to match original style.
        
        Steps:
        1. Resize to match original dimensions
        2. Quantize colors to original palette
        3. Clean up edges
        4. Ensure consistent transparency
        """
        target_width = character_analysis.width
        target_height = character_analysis.height
        
        # Step 1: Resize with nearest-neighbor (pixel art friendly)
        frame = resize_pixel_art(
            generated,
            (target_width, target_height),
            maintain_aspect=True
        )
        
        # Step 2: Ensure correct size with padding if needed
        if frame.size != (target_width, target_height):
            frame = add_padding(frame, (target_width, target_height), anchor="bottom-center")
        
        # Step 3: Quantize to original palette for color consistency
        # This is optional but helps maintain exact pixel art palette
        frame = quantize_to_palette(frame, palette, dither=False)
        
        return frame


class ReferenceGuidedGenerator(FrameGenerator):
    """
    Enhanced frame generator that uses the reference image more heavily.
    Better for maintaining exact character likeness.
    """
    
    def _generate_single_frame(
        self,
        reference_image: Image.Image,
        palette: List[Tuple],
        style_context: str,
        character_analysis: CharacterAnalysis,
        frame_spec: AnimationFrame,
        animation_type: str
    ) -> Image.Image:
        """
        Generate frame using reference-guided approach.
        Sends reference image with each request for better consistency.
        """
        prompt = self._build_frame_prompt(
            style_context,
            character_analysis,
            frame_spec,
            animation_type,
            palette
        )
        
        # Enhanced prompt with explicit reference instruction
        enhanced_prompt = (
            f"Based on the provided reference character, create the EXACT SAME character "
            f"in a different pose. {prompt}. "
            f"The character must be IDENTICAL to the reference in every way except pose."
        )
        
        try:
            # Use chat completions with vision for better reference following
            ref_b64 = image_to_base64(reference_image)
            
            response = self.client.chat.completions.create(
                model="gpt-4.1",  # Vision model
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": enhanced_prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{ref_b64}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                tools=[
                    {
                        "type": "image_generation",
                        "quality": self.quality
                    }
                ],
                max_tokens=1000
            )
            
            # Extract generated image from response
            for output in response.choices[0].message.tool_calls or []:
                if output.function.name == "image_generation":
                    # Parse the result
                    import json
                    result = json.loads(output.function.arguments)
                    if "image" in result:
                        return base64_to_image(result["image"])
            
            # Fallback to standard generation
            return self._call_image_api(prompt, reference_image)
            
        except Exception as e:
            print(f"Reference-guided generation failed: {e}")
            return self._call_image_api(prompt, reference_image)


def generate_animation_frames(
    reference_path: str,
    character_analysis: CharacterAnalysis,
    animation_plan: AnimationPlan,
    api_key: Optional[str] = None,
    model: str = "gpt-image-1",
    quality: str = "medium"
) -> List[Image.Image]:
    """
    Convenience function to generate animation frames.
    
    Args:
        reference_path: Path to reference character image
        character_analysis: Character analysis object
        animation_plan: Animation plan with frame descriptions
        api_key: Optional OpenAI API key
        model: Image generation model
        quality: Image quality
        
    Returns:
        List of generated frame images
    """
    generator = FrameGenerator(api_key=api_key, model=model, quality=quality)
    return generator.generate_frames(
        reference_path,
        character_analysis,
        animation_plan
    )
