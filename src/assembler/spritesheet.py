"""
Spritesheet Assembler Module
Combines generated animation frames into spritesheet format.
Supports various layouts and export options.
"""

import math
from typing import List, Optional, Tuple, Union
from pathlib import Path
from dataclasses import dataclass

from PIL import Image

from ..utils.image_utils import save_image, add_padding, crop_to_content


@dataclass
class SpritesheetConfig:
    """Configuration for spritesheet generation."""
    columns: int = 0  # 0 = auto-calculate
    rows: int = 0  # 0 = auto-calculate
    padding: int = 0  # Padding between frames
    margin: int = 0  # Margin around the entire sheet
    background_color: Tuple[int, int, int, int] = (0, 0, 0, 0)  # Transparent
    normalize_frame_sizes: bool = True  # Ensure all frames same size
    include_metadata: bool = False  # Include JSON metadata file


@dataclass
class SpritesheetMetadata:
    """Metadata about the generated spritesheet."""
    total_frames: int
    columns: int
    rows: int
    frame_width: int
    frame_height: int
    sheet_width: int
    sheet_height: int
    animation_type: str
    fps_recommendation: int
    loop: bool
    
    def to_dict(self) -> dict:
        return {
            "total_frames": self.total_frames,
            "columns": self.columns,
            "rows": self.rows,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "sheet_width": self.sheet_width,
            "sheet_height": self.sheet_height,
            "animation_type": self.animation_type,
            "fps_recommendation": self.fps_recommendation,
            "loop": self.loop,
            "frames": [
                {
                    "index": i,
                    "x": (i % self.columns) * self.frame_width,
                    "y": (i // self.columns) * self.frame_height,
                    "width": self.frame_width,
                    "height": self.frame_height
                }
                for i in range(self.total_frames)
            ]
        }


class SpritesheetAssembler:
    """
    Assembles animation frames into spritesheet format.
    """
    
    def __init__(self, config: Optional[SpritesheetConfig] = None):
        """
        Initialize the assembler.
        
        Args:
            config: Spritesheet configuration
        """
        self.config = config or SpritesheetConfig()
    
    def assemble(
        self,
        frames: List[Image.Image],
        animation_type: str = "animation",
        fps: int = 8,
        loop: bool = True
    ) -> Tuple[Image.Image, SpritesheetMetadata]:
        """
        Assemble frames into a spritesheet.
        
        Args:
            frames: List of PIL Image frames
            animation_type: Name of the animation
            fps: Recommended playback FPS
            loop: Whether animation should loop
            
        Returns:
            Tuple of (spritesheet Image, metadata)
        """
        if not frames:
            raise ValueError("No frames provided")
        
        # Normalize frame sizes if requested
        if self.config.normalize_frame_sizes:
            frames = self._normalize_frames(frames)
        
        # Calculate layout
        frame_width, frame_height = frames[0].size
        columns, rows = self._calculate_layout(len(frames), frame_width, frame_height)
        
        # Calculate sheet dimensions
        padding = self.config.padding
        margin = self.config.margin
        
        sheet_width = (frame_width * columns) + (padding * (columns - 1)) + (margin * 2)
        sheet_height = (frame_height * rows) + (padding * (rows - 1)) + (margin * 2)
        
        # Create spritesheet canvas
        spritesheet = Image.new(
            "RGBA",
            (sheet_width, sheet_height),
            self.config.background_color
        )
        
        # Place frames
        for idx, frame in enumerate(frames):
            col = idx % columns
            row = idx // columns
            
            x = margin + (col * (frame_width + padding))
            y = margin + (row * (frame_height + padding))
            
            # Paste frame (use alpha for transparency)
            spritesheet.paste(frame, (x, y), frame if frame.mode == "RGBA" else None)
        
        # Create metadata
        metadata = SpritesheetMetadata(
            total_frames=len(frames),
            columns=columns,
            rows=rows,
            frame_width=frame_width,
            frame_height=frame_height,
            sheet_width=sheet_width,
            sheet_height=sheet_height,
            animation_type=animation_type,
            fps_recommendation=fps,
            loop=loop
        )
        
        return spritesheet, metadata
    
    def _normalize_frames(self, frames: List[Image.Image]) -> List[Image.Image]:
        """
        Ensure all frames have the same dimensions.
        Uses the maximum dimensions found.
        """
        # Find maximum dimensions
        max_width = max(f.size[0] for f in frames)
        max_height = max(f.size[1] for f in frames)
        
        # Resize/pad frames to match
        normalized = []
        for frame in frames:
            if frame.size == (max_width, max_height):
                normalized.append(frame)
            else:
                # Center the frame in the larger canvas
                padded = add_padding(frame, (max_width, max_height), anchor="center")
                normalized.append(padded)
        
        return normalized
    
    def _calculate_layout(
        self,
        frame_count: int,
        frame_width: int,
        frame_height: int
    ) -> Tuple[int, int]:
        """
        Calculate optimal grid layout for frames.
        
        Returns:
            Tuple of (columns, rows)
        """
        # Use configured values if provided
        if self.config.columns > 0 and self.config.rows > 0:
            return self.config.columns, self.config.rows
        
        if self.config.columns > 0:
            rows = math.ceil(frame_count / self.config.columns)
            return self.config.columns, rows
        
        if self.config.rows > 0:
            columns = math.ceil(frame_count / self.config.rows)
            return columns, self.config.rows
        
        # Auto-calculate for roughly square output
        # Prefer horizontal layouts for typical game use
        columns = math.ceil(math.sqrt(frame_count))
        
        # Common layouts for standard frame counts
        if frame_count <= 4:
            columns = frame_count  # Single row
        elif frame_count <= 8:
            columns = 4  # 2 rows
        elif frame_count <= 16:
            columns = 4  # 4 rows
        else:
            columns = 8  # Many rows
        
        rows = math.ceil(frame_count / columns)
        
        return columns, rows
    
    def save_spritesheet(
        self,
        spritesheet: Image.Image,
        metadata: SpritesheetMetadata,
        output_path: Union[str, Path],
        save_metadata: bool = True
    ) -> None:
        """
        Save spritesheet and optionally metadata to disk.
        
        Args:
            spritesheet: The spritesheet image
            metadata: Spritesheet metadata
            output_path: Output file path
            save_metadata: Whether to save JSON metadata
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save spritesheet
        save_image(spritesheet, output_path)
        
        # Save metadata if requested
        if save_metadata or self.config.include_metadata:
            import json
            metadata_path = output_path.with_suffix(".json")
            with open(metadata_path, "w") as f:
                json.dump(metadata.to_dict(), f, indent=2)


class HorizontalStripAssembler(SpritesheetAssembler):
    """
    Creates a horizontal strip (single row) spritesheet.
    Common format for many game engines.
    """
    
    def __init__(self, padding: int = 0):
        config = SpritesheetConfig(
            columns=0,  # Will be set to frame count
            rows=1,
            padding=padding
        )
        super().__init__(config)
    
    def _calculate_layout(
        self,
        frame_count: int,
        frame_width: int,
        frame_height: int
    ) -> Tuple[int, int]:
        return frame_count, 1


class VerticalStripAssembler(SpritesheetAssembler):
    """
    Creates a vertical strip (single column) spritesheet.
    """
    
    def __init__(self, padding: int = 0):
        config = SpritesheetConfig(
            columns=1,
            rows=0,  # Will be set to frame count
            padding=padding
        )
        super().__init__(config)
    
    def _calculate_layout(
        self,
        frame_count: int,
        frame_width: int,
        frame_height: int
    ) -> Tuple[int, int]:
        return 1, frame_count


class GridAssembler(SpritesheetAssembler):
    """
    Creates a grid spritesheet with specified dimensions.
    """
    
    def __init__(self, columns: int = 4, padding: int = 0):
        config = SpritesheetConfig(
            columns=columns,
            rows=0,  # Auto-calculate
            padding=padding
        )
        super().__init__(config)


def create_spritesheet(
    frames: List[Image.Image],
    output_path: Union[str, Path],
    animation_type: str = "animation",
    fps: int = 8,
    loop: bool = True,
    columns: int = 0,
    padding: int = 0,
    save_metadata: bool = True
) -> Tuple[Image.Image, SpritesheetMetadata]:
    """
    Convenience function to create and save a spritesheet.
    
    Args:
        frames: List of frame images
        output_path: Where to save the spritesheet
        animation_type: Name of the animation
        fps: Recommended playback FPS
        loop: Whether animation loops
        columns: Number of columns (0 = auto)
        padding: Padding between frames
        save_metadata: Whether to save JSON metadata
        
    Returns:
        Tuple of (spritesheet image, metadata)
    """
    config = SpritesheetConfig(
        columns=columns,
        padding=padding,
        include_metadata=save_metadata
    )
    
    assembler = SpritesheetAssembler(config)
    spritesheet, metadata = assembler.assemble(frames, animation_type, fps, loop)
    assembler.save_spritesheet(spritesheet, metadata, output_path, save_metadata)
    
    return spritesheet, metadata


def create_animation_preview(
    frames: List[Image.Image],
    output_path: Union[str, Path],
    fps: int = 8,
    loop_count: int = 0  # 0 = infinite
) -> None:
    """
    Create an animated GIF preview of the animation.
    
    Args:
        frames: List of frame images
        output_path: Output GIF path
        fps: Frames per second
        loop_count: Number of loops (0 = infinite)
    """
    if not frames:
        raise ValueError("No frames provided")
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Calculate duration per frame in milliseconds
    duration = int(1000 / fps)
    
    # Convert frames to P mode for GIF (with transparency)
    gif_frames = []
    for frame in frames:
        # Convert RGBA to P with transparency
        if frame.mode == "RGBA":
            # Create a version with a background color for GIF
            background = Image.new("RGBA", frame.size, (255, 255, 255, 255))
            background.paste(frame, mask=frame.split()[3])
            gif_frames.append(background.convert("P", palette=Image.ADAPTIVE))
        else:
            gif_frames.append(frame.convert("P", palette=Image.ADAPTIVE))
    
    # Save as animated GIF
    gif_frames[0].save(
        output_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration,
        loop=loop_count,
        optimize=True
    )
