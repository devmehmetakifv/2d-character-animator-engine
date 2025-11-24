"""
Cost Tracker Module
Tracks API usage and calculates costs based on OpenAI's latest pricing.

Pricing data last updated: November 2025
Source: https://openai.com/api/pricing/
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime
import json


# ============================================================================
# PRICING DATA (November 2025)
# ============================================================================

# Text Model Pricing (per 1M tokens)
TEXT_MODEL_PRICING = {
    # GPT-4.1 Series
    "gpt-4.1": {
        "input": 3.00,
        "cached_input": 0.75,
        "output": 12.00,
    },
    "gpt-4.1-mini": {
        "input": 0.80,
        "cached_input": 0.20,
        "output": 3.20,
    },
    "gpt-4.1-nano": {
        "input": 0.20,
        "cached_input": 0.05,
        "output": 0.80,
    },
    # GPT-5 Series (for reference)
    "gpt-5.1": {
        "input": 1.25,
        "cached_input": 0.125,
        "output": 10.00,
    },
    "gpt-5-mini": {
        "input": 0.25,
        "cached_input": 0.025,
        "output": 2.00,
    },
    "gpt-5-nano": {
        "input": 0.05,
        "cached_input": 0.005,
        "output": 0.40,
    },
    "gpt-5-pro": {
        "input": 15.00,
        "cached_input": 15.00,  # No cached discount
        "output": 120.00,
    },
    # Legacy models (fallback)
    "gpt-4o": {
        "input": 2.50,
        "cached_input": 1.25,
        "output": 10.00,
    },
    "gpt-4o-mini": {
        "input": 0.15,
        "cached_input": 0.075,
        "output": 0.60,
    },
}

# Image Model Pricing
IMAGE_MODEL_PRICING = {
    "gpt-image-1": {
        "input_per_1m_tokens": 5.00,
        "cached_input_per_1m_tokens": 1.25,
        # Image output costs (per image, square)
        "output_low": 0.01,
        "output_medium": 0.04,
        "output_high": 0.17,
    },
    "gpt-image-1-mini": {
        "input_per_1m_tokens": 2.00,
        "cached_input_per_1m_tokens": 0.20,
        # Estimated at ~40% of full model
        "output_low": 0.004,
        "output_medium": 0.016,
        "output_high": 0.068,
    },
    # Legacy DALL-E (for reference)
    "dall-e-3": {
        "input_per_1m_tokens": 0,  # No token cost
        "output_1024x1024_standard": 0.04,
        "output_1024x1024_hd": 0.08,
        "output_1792x1024_standard": 0.08,
        "output_1792x1024_hd": 0.12,
    },
    "dall-e-2": {
        "output_1024x1024": 0.02,
        "output_512x512": 0.018,
        "output_256x256": 0.016,
    },
}

# Vision pricing (images in input)
VISION_PRICING = {
    # GPT-4.1 vision - images are converted to tokens
    # Approximately 85 tokens per image tile (512x512)
    # High detail: up to 2048x2048 = ~765 tokens
    # Low detail: fixed 85 tokens
    "tokens_per_tile": 85,
    "tile_size": 512,
    "max_tiles_high_detail": 9,  # 3x3 grid max
    "low_detail_tokens": 85,
}


@dataclass
class APICall:
    """Record of a single API call."""
    timestamp: datetime
    model: str
    call_type: str  # "text", "vision", "image_generation", "image_edit"
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    images_generated: int = 0
    image_quality: str = "medium"
    image_size: str = "1024x1024"
    cost: float = 0.0
    description: str = ""
    
    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "model": self.model,
            "call_type": self.call_type,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "images_generated": self.images_generated,
            "image_quality": self.image_quality,
            "cost": self.cost,
            "description": self.description,
        }


@dataclass 
class CostSummary:
    """Summary of costs for a run."""
    total_cost: float = 0.0
    text_api_cost: float = 0.0
    vision_api_cost: float = 0.0
    image_generation_cost: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_tokens: int = 0
    total_images_generated: int = 0
    api_calls: int = 0
    duration_seconds: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "total_cost": round(self.total_cost, 6),
            "breakdown": {
                "text_api": round(self.text_api_cost, 6),
                "vision_api": round(self.vision_api_cost, 6),
                "image_generation": round(self.image_generation_cost, 6),
            },
            "tokens": {
                "input": self.total_input_tokens,
                "output": self.total_output_tokens,
                "cached": self.total_cached_tokens,
            },
            "images_generated": self.total_images_generated,
            "api_calls": self.api_calls,
            "duration_seconds": round(self.duration_seconds, 2),
        }


class CostTracker:
    """
    Tracks API costs throughout an animation generation run.
    
    Usage:
        tracker = CostTracker()
        tracker.start()
        
        # Track text API calls
        tracker.track_text_api(model="gpt-4.1", input_tokens=500, output_tokens=200)
        
        # Track vision API calls  
        tracker.track_vision_api(model="gpt-4.1", input_tokens=1000, output_tokens=300)
        
        # Track image generation
        tracker.track_image_generation(model="gpt-image-1", quality="medium", count=1)
        
        summary = tracker.get_summary()
        tracker.print_summary()
    """
    
    def __init__(self):
        self.calls: List[APICall] = []
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
    
    def start(self) -> None:
        """Start tracking a new run."""
        self.calls = []
        self.start_time = datetime.now()
        self.end_time = None
    
    def stop(self) -> None:
        """Stop tracking."""
        self.end_time = datetime.now()
    
    def track_text_api(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        description: str = ""
    ) -> float:
        """
        Track a text API call (chat completions).
        
        Returns:
            Cost of this call
        """
        cost = self._calculate_text_cost(model, input_tokens, output_tokens, cached_tokens)
        
        call = APICall(
            timestamp=datetime.now(),
            model=model,
            call_type="text",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            cost=cost,
            description=description
        )
        self.calls.append(call)
        
        return cost
    
    def track_vision_api(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        image_tokens: int = 0,
        cached_tokens: int = 0,
        description: str = ""
    ) -> float:
        """
        Track a vision API call (text + image input).
        
        Args:
            image_tokens: Additional tokens from image input
            
        Returns:
            Cost of this call
        """
        total_input = input_tokens + image_tokens
        cost = self._calculate_text_cost(model, total_input, output_tokens, cached_tokens)
        
        call = APICall(
            timestamp=datetime.now(),
            model=model,
            call_type="vision",
            input_tokens=total_input,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            cost=cost,
            description=description
        )
        self.calls.append(call)
        
        return cost
    
    def track_image_generation(
        self,
        model: str,
        quality: str = "medium",
        count: int = 1,
        input_tokens: int = 0,
        description: str = ""
    ) -> float:
        """
        Track an image generation API call.
        
        Args:
            model: Image model (gpt-image-1, gpt-image-1-mini)
            quality: low, medium, high
            count: Number of images generated
            input_tokens: Prompt tokens
            
        Returns:
            Cost of this call
        """
        cost = self._calculate_image_cost(model, quality, count, input_tokens)
        
        call = APICall(
            timestamp=datetime.now(),
            model=model,
            call_type="image_generation",
            input_tokens=input_tokens,
            images_generated=count,
            image_quality=quality,
            cost=cost,
            description=description
        )
        self.calls.append(call)
        
        return cost
    
    def track_image_edit(
        self,
        model: str,
        quality: str = "medium",
        count: int = 1,
        input_tokens: int = 0,
        description: str = ""
    ) -> float:
        """
        Track an image edit API call.
        
        Returns:
            Cost of this call
        """
        # Image edits cost same as generation
        cost = self._calculate_image_cost(model, quality, count, input_tokens)
        
        call = APICall(
            timestamp=datetime.now(),
            model=model,
            call_type="image_edit",
            input_tokens=input_tokens,
            images_generated=count,
            image_quality=quality,
            cost=cost,
            description=description
        )
        self.calls.append(call)
        
        return cost
    
    def _calculate_text_cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0
    ) -> float:
        """Calculate cost for text/vision API call."""
        pricing = TEXT_MODEL_PRICING.get(model, TEXT_MODEL_PRICING["gpt-4.1"])
        
        # Regular input tokens (excluding cached)
        regular_input = input_tokens - cached_tokens
        
        input_cost = (regular_input / 1_000_000) * pricing["input"]
        cached_cost = (cached_tokens / 1_000_000) * pricing["cached_input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        
        return input_cost + cached_cost + output_cost
    
    def _calculate_image_cost(
        self,
        model: str,
        quality: str,
        count: int,
        input_tokens: int = 0
    ) -> float:
        """Calculate cost for image generation."""
        pricing = IMAGE_MODEL_PRICING.get(model, IMAGE_MODEL_PRICING["gpt-image-1"])
        
        # Input token cost
        token_cost = (input_tokens / 1_000_000) * pricing.get("input_per_1m_tokens", 0)
        
        # Image output cost
        quality_key = f"output_{quality}"
        per_image_cost = pricing.get(quality_key, pricing.get("output_medium", 0.04))
        image_cost = per_image_cost * count
        
        return token_cost + image_cost
    
    def estimate_vision_tokens(
        self,
        image_width: int,
        image_height: int,
        detail: str = "high"
    ) -> int:
        """
        Estimate tokens for an image in vision API.
        
        Args:
            image_width: Image width in pixels
            image_height: Image height in pixels
            detail: "low" or "high"
            
        Returns:
            Estimated token count
        """
        if detail == "low":
            return VISION_PRICING["low_detail_tokens"]
        
        # High detail: calculate tiles
        tile_size = VISION_PRICING["tile_size"]
        tokens_per_tile = VISION_PRICING["tokens_per_tile"]
        
        # Scale to max 2048 on longest side
        max_dim = max(image_width, image_height)
        if max_dim > 2048:
            scale = 2048 / max_dim
            image_width = int(image_width * scale)
            image_height = int(image_height * scale)
        
        # Calculate tiles needed
        tiles_x = (image_width + tile_size - 1) // tile_size
        tiles_y = (image_height + tile_size - 1) // tile_size
        total_tiles = min(tiles_x * tiles_y, VISION_PRICING["max_tiles_high_detail"])
        
        # Base cost + tile cost
        return 85 + (total_tiles * tokens_per_tile)
    
    def get_summary(self) -> CostSummary:
        """Get cost summary for all tracked calls."""
        summary = CostSummary()
        
        for call in self.calls:
            summary.total_cost += call.cost
            summary.total_input_tokens += call.input_tokens
            summary.total_output_tokens += call.output_tokens
            summary.total_cached_tokens += call.cached_tokens
            summary.total_images_generated += call.images_generated
            summary.api_calls += 1
            
            if call.call_type == "text":
                summary.text_api_cost += call.cost
            elif call.call_type == "vision":
                summary.vision_api_cost += call.cost
            elif call.call_type in ("image_generation", "image_edit"):
                summary.image_generation_cost += call.cost
        
        # Calculate duration
        if self.start_time:
            end = self.end_time or datetime.now()
            summary.duration_seconds = (end - self.start_time).total_seconds()
        
        return summary
    
    def print_summary(self) -> None:
        """Print a formatted cost summary to console."""
        summary = self.get_summary()
        
        print("\n" + "=" * 60)
        print("💰 COST SUMMARY")
        print("=" * 60)
        
        print(f"\n📊 API Usage:")
        print(f"   Total API Calls:      {summary.api_calls}")
        print(f"   Input Tokens:         {summary.total_input_tokens:,}")
        print(f"   Output Tokens:        {summary.total_output_tokens:,}")
        print(f"   Cached Tokens:        {summary.total_cached_tokens:,}")
        print(f"   Images Generated:     {summary.total_images_generated}")
        
        print(f"\n💵 Cost Breakdown:")
        print(f"   Text/Chat API:        ${summary.text_api_cost:.4f}")
        print(f"   Vision API:           ${summary.vision_api_cost:.4f}")
        print(f"   Image Generation:     ${summary.image_generation_cost:.4f}")
        print(f"   ─────────────────────────────")
        print(f"   TOTAL COST:           ${summary.total_cost:.4f}")
        
        print(f"\n⏱️  Duration: {summary.duration_seconds:.1f} seconds")
        
        # Cost per frame if images were generated
        if summary.total_images_generated > 0:
            cost_per_frame = summary.total_cost / summary.total_images_generated
            print(f"📈 Cost per frame:       ${cost_per_frame:.4f}")
        
        print("=" * 60 + "\n")
    
    def get_detailed_log(self) -> List[dict]:
        """Get detailed log of all API calls."""
        return [call.to_dict() for call in self.calls]
    
    def save_report(self, path: str) -> None:
        """Save detailed cost report to JSON file."""
        report = {
            "summary": self.get_summary().to_dict(),
            "calls": self.get_detailed_log(),
            "pricing_reference": {
                "text_models": TEXT_MODEL_PRICING,
                "image_models": IMAGE_MODEL_PRICING,
                "last_updated": "November 2025",
            }
        }
        
        with open(path, "w") as f:
            json.dump(report, f, indent=2)


# Global tracker instance for convenience
_global_tracker: Optional[CostTracker] = None


def get_tracker() -> CostTracker:
    """Get or create the global cost tracker."""
    global _global_tracker
    if _global_tracker is None:
        _global_tracker = CostTracker()
    return _global_tracker


def reset_tracker() -> CostTracker:
    """Reset and return a new global tracker."""
    global _global_tracker
    _global_tracker = CostTracker()
    return _global_tracker
