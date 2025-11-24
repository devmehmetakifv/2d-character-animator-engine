"""
Pose Planner Module
Generates keyframe descriptions for various animation types.
Uses predefined animation templates and LLM-enhanced pose descriptions.
"""

import json
import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from pathlib import Path

from openai import OpenAI

from .analyzer import CharacterAnalysis


@dataclass
class AnimationFrame:
    """Describes a single animation frame/pose."""
    frame_index: int
    pose_name: str
    pose_description: str
    movement_description: str
    key_changes: List[str]  # What changes from the base pose
    
    def get_generation_prompt(self, character_context: str) -> str:
        """
        Generate the full prompt for this frame.
        
        Args:
            character_context: Style context from CharacterAnalysis
            
        Returns:
            Complete prompt for image generation
        """
        return (
            f"{character_context}, "
            f"{self.pose_description}, "
            f"{self.movement_description}, "
            f"animation frame {self.frame_index + 1}"
        )


@dataclass
class AnimationPlan:
    """Complete animation plan with all keyframes."""
    animation_type: str
    frame_count: int
    loop: bool
    fps_recommendation: int
    frames: List[AnimationFrame] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "animation_type": self.animation_type,
            "frame_count": self.frame_count,
            "loop": self.loop,
            "fps_recommendation": self.fps_recommendation,
            "frames": [
                {
                    "frame_index": f.frame_index,
                    "pose_name": f.pose_name,
                    "pose_description": f.pose_description,
                    "movement_description": f.movement_description,
                    "key_changes": f.key_changes
                }
                for f in self.frames
            ]
        }


# Predefined animation templates
ANIMATION_TEMPLATES = {
    "walk": {
        "description": "Standard walk cycle",
        "loop": True,
        "fps": 8,
        "default_frames": 8,
        "keyframes": [
            {
                "pose_name": "contact_right",
                "pose_description": "right foot forward touching ground, left foot back",
                "movement_description": "weight shifting to right leg, arms in opposite swing",
                "key_changes": ["right leg extended forward", "left arm forward", "slight forward lean"]
            },
            {
                "pose_name": "recoil_right", 
                "pose_description": "right leg bearing weight, body lowering slightly",
                "movement_description": "absorbing impact, knee bending",
                "key_changes": ["right knee bent", "body lower", "arms at mid-swing"]
            },
            {
                "pose_name": "passing_right",
                "pose_description": "right leg straight, left leg passing by",
                "movement_description": "left leg swinging forward, body at normal height",
                "key_changes": ["legs close together", "left leg mid-swing", "arms crossing body"]
            },
            {
                "pose_name": "high_point_right",
                "pose_description": "pushing off right foot, left leg forward",
                "movement_description": "body at highest point in stride, pushing forward",
                "key_changes": ["right foot on toes", "left knee high", "body elevated"]
            },
            {
                "pose_name": "contact_left",
                "pose_description": "left foot forward touching ground, right foot back",
                "movement_description": "weight shifting to left leg, arms in opposite swing",
                "key_changes": ["left leg extended forward", "right arm forward", "slight forward lean"]
            },
            {
                "pose_name": "recoil_left",
                "pose_description": "left leg bearing weight, body lowering slightly",
                "movement_description": "absorbing impact, knee bending",
                "key_changes": ["left knee bent", "body lower", "arms at mid-swing"]
            },
            {
                "pose_name": "passing_left",
                "pose_description": "left leg straight, right leg passing by",
                "movement_description": "right leg swinging forward, body at normal height",
                "key_changes": ["legs close together", "right leg mid-swing", "arms crossing body"]
            },
            {
                "pose_name": "high_point_left",
                "pose_description": "pushing off left foot, right leg forward",
                "movement_description": "body at highest point in stride, pushing forward",
                "key_changes": ["left foot on toes", "right knee high", "body elevated"]
            }
        ]
    },
    
    "run": {
        "description": "Running cycle with airborne phases",
        "loop": True,
        "fps": 12,
        "default_frames": 8,
        "keyframes": [
            {
                "pose_name": "contact_right",
                "pose_description": "right foot striking ground, body leaning forward",
                "movement_description": "aggressive forward momentum, arms pumping",
                "key_changes": ["right leg extended", "strong forward lean", "left arm forward high"]
            },
            {
                "pose_name": "compression_right",
                "pose_description": "right leg compressed, absorbing impact",
                "movement_description": "storing energy for push-off",
                "key_changes": ["deep knee bend right leg", "body compressed", "arms mid-transition"]
            },
            {
                "pose_name": "drive_right",
                "pose_description": "pushing off right foot powerfully",
                "movement_description": "explosive push, left knee driving up",
                "key_changes": ["right leg fully extended", "left knee very high", "arms driving"]
            },
            {
                "pose_name": "airborne_right",
                "pose_description": "both feet off ground, left leg leading",
                "movement_description": "flight phase, body stretched",
                "key_changes": ["no ground contact", "body stretched forward", "legs in stride position"]
            },
            {
                "pose_name": "contact_left",
                "pose_description": "left foot striking ground, body leaning forward",
                "movement_description": "aggressive forward momentum, arms pumping",
                "key_changes": ["left leg extended", "strong forward lean", "right arm forward high"]
            },
            {
                "pose_name": "compression_left",
                "pose_description": "left leg compressed, absorbing impact",
                "movement_description": "storing energy for push-off",
                "key_changes": ["deep knee bend left leg", "body compressed", "arms mid-transition"]
            },
            {
                "pose_name": "drive_left",
                "pose_description": "pushing off left foot powerfully",
                "movement_description": "explosive push, right knee driving up",
                "key_changes": ["left leg fully extended", "right knee very high", "arms driving"]
            },
            {
                "pose_name": "airborne_left",
                "pose_description": "both feet off ground, right leg leading",
                "movement_description": "flight phase, body stretched",
                "key_changes": ["no ground contact", "body stretched forward", "legs in stride position"]
            }
        ]
    },
    
    "idle": {
        "description": "Subtle idle breathing animation",
        "loop": True,
        "fps": 6,
        "default_frames": 4,
        "keyframes": [
            {
                "pose_name": "neutral",
                "pose_description": "standing relaxed, normal posture",
                "movement_description": "at rest, balanced stance",
                "key_changes": ["neutral stance", "arms at sides", "looking forward"]
            },
            {
                "pose_name": "breathe_in",
                "pose_description": "chest slightly expanded, subtle rise",
                "movement_description": "breathing in, slight body expansion",
                "key_changes": ["chest expanded slightly", "shoulders up tiny bit", "body 1px taller"]
            },
            {
                "pose_name": "breathe_hold",
                "pose_description": "held breath moment, slight tension",
                "movement_description": "top of breath cycle",
                "key_changes": ["maximum expansion", "alert posture", "eyes may blink"]
            },
            {
                "pose_name": "breathe_out",
                "pose_description": "relaxing exhale, settling down",
                "movement_description": "breathing out, body relaxing",
                "key_changes": ["chest deflating", "shoulders lowering", "relaxed posture"]
            }
        ]
    },
    
    "jump": {
        "description": "Jump sequence from ground to landing",
        "loop": False,
        "fps": 10,
        "default_frames": 6,
        "keyframes": [
            {
                "pose_name": "anticipation",
                "pose_description": "crouching down, preparing to jump",
                "movement_description": "coiling energy, deep crouch",
                "key_changes": ["deep knee bend", "arms back", "body compressed low"]
            },
            {
                "pose_name": "launch",
                "pose_description": "explosive upward push, legs extending",
                "movement_description": "powerful launch, arms swinging up",
                "key_changes": ["legs pushing straight", "arms swinging up", "body elongating"]
            },
            {
                "pose_name": "rise",
                "pose_description": "ascending, legs tucking slightly",
                "movement_description": "rising through air, gaining height",
                "key_changes": ["feet leaving ground", "knees bending up", "arms up"]
            },
            {
                "pose_name": "apex",
                "pose_description": "peak of jump, maximum height",
                "movement_description": "momentary weightlessness at top",
                "key_changes": ["body at highest point", "legs tucked or extended", "arms out for balance"]
            },
            {
                "pose_name": "fall",
                "pose_description": "descending, legs extending for landing",
                "movement_description": "falling, preparing for impact",
                "key_changes": ["body descending", "legs extending down", "arms out for balance"]
            },
            {
                "pose_name": "land",
                "pose_description": "impact absorption, knees bending",
                "movement_description": "landing impact, absorbing shock",
                "key_changes": ["feet on ground", "deep knee bend", "arms forward for balance"]
            }
        ]
    },
    
    "attack": {
        "description": "Basic melee attack swing",
        "loop": False,
        "fps": 12,
        "default_frames": 6,
        "keyframes": [
            {
                "pose_name": "ready",
                "pose_description": "combat stance, weapon ready",
                "movement_description": "alert and prepared",
                "key_changes": ["weapon raised", "body turned slightly", "weight balanced"]
            },
            {
                "pose_name": "windup",
                "pose_description": "pulling back for swing",
                "movement_description": "winding up attack, building power",
                "key_changes": ["weapon pulled back far", "body coiled", "weight on back foot"]
            },
            {
                "pose_name": "swing",
                "pose_description": "mid-swing, weapon in motion",
                "movement_description": "releasing stored energy, fast motion",
                "key_changes": ["weapon mid-arc", "body rotating", "motion blur effect optional"]
            },
            {
                "pose_name": "impact",
                "pose_description": "moment of impact, full extension",
                "movement_description": "maximum reach, strike landing",
                "key_changes": ["weapon fully extended", "body stretched forward", "weight shifted"]
            },
            {
                "pose_name": "follow_through",
                "pose_description": "continuing past impact point",
                "movement_description": "momentum carrying through",
                "key_changes": ["weapon past target", "body still moving", "losing balance slightly"]
            },
            {
                "pose_name": "recovery",
                "pose_description": "returning to ready stance",
                "movement_description": "recovering balance and position",
                "key_changes": ["pulling back to center", "regaining balance", "weapon returning"]
            }
        ]
    }
}


class PosePlanner:
    """
    Plans animation keyframes based on animation type and character analysis.
    Can use predefined templates or generate custom poses via LLM.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4.1"):
        """
        Initialize the pose planner.
        
        Args:
            api_key: OpenAI API key (uses env var if not provided)
            model: Model for custom pose generation
        """
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.templates = ANIMATION_TEMPLATES
    
    def get_available_animations(self) -> List[str]:
        """Get list of available animation types."""
        return list(self.templates.keys())
    
    def plan_animation(
        self,
        animation_type: str,
        character_analysis: CharacterAnalysis,
        frame_count: Optional[int] = None,
        custom_prompt: Optional[str] = None
    ) -> AnimationPlan:
        """
        Create an animation plan for the given character and animation type.
        
        Args:
            animation_type: Type of animation (walk, run, idle, jump, attack)
            character_analysis: Analysis of the character
            frame_count: Number of frames (uses template default if not specified)
            custom_prompt: Optional custom animation description
            
        Returns:
            AnimationPlan with all frame descriptions
        """
        if animation_type in self.templates:
            return self._plan_from_template(
                animation_type,
                character_analysis,
                frame_count
            )
        else:
            return self._plan_custom_animation(
                animation_type,
                character_analysis,
                frame_count or 6,
                custom_prompt
            )
    
    def _plan_from_template(
        self,
        animation_type: str,
        character_analysis: CharacterAnalysis,
        frame_count: Optional[int] = None
    ) -> AnimationPlan:
        """
        Create animation plan from predefined template.
        """
        template = self.templates[animation_type]
        target_frames = frame_count or template["default_frames"]
        
        # Adapt template keyframes to target frame count
        keyframes = template["keyframes"]
        frames = self._interpolate_keyframes(keyframes, target_frames)
        
        # Enhance frame descriptions with character-specific details
        enhanced_frames = []
        for i, frame_data in enumerate(frames):
            enhanced_desc = self._enhance_pose_for_character(
                frame_data,
                character_analysis
            )
            enhanced_frames.append(AnimationFrame(
                frame_index=i,
                pose_name=frame_data["pose_name"],
                pose_description=enhanced_desc,
                movement_description=frame_data["movement_description"],
                key_changes=frame_data["key_changes"]
            ))
        
        return AnimationPlan(
            animation_type=animation_type,
            frame_count=target_frames,
            loop=template["loop"],
            fps_recommendation=template["fps"],
            frames=enhanced_frames
        )
    
    def _interpolate_keyframes(
        self,
        keyframes: List[dict],
        target_count: int
    ) -> List[dict]:
        """
        Adjust keyframes to match target frame count.
        If fewer frames needed, sample evenly.
        If more frames needed, duplicate strategic frames.
        """
        n_keyframes = len(keyframes)
        
        if target_count == n_keyframes:
            return keyframes
        
        if target_count < n_keyframes:
            # Sample evenly
            step = n_keyframes / target_count
            indices = [int(i * step) for i in range(target_count)]
            return [keyframes[i] for i in indices]
        
        # Need more frames - interpolate by duplication
        result = []
        ratio = target_count / n_keyframes
        
        for i, kf in enumerate(keyframes):
            # How many times to include this keyframe
            count = int((i + 1) * ratio) - len(result)
            for _ in range(max(1, count)):
                result.append(kf)
        
        # Ensure exact count
        while len(result) < target_count:
            result.append(keyframes[-1])
        
        return result[:target_count]
    
    def _enhance_pose_for_character(
        self,
        frame_data: dict,
        character_analysis: CharacterAnalysis
    ) -> str:
        """
        Enhance a generic pose description with character-specific details.
        """
        base_pose = frame_data["pose_description"]
        
        # Add character-specific context
        enhancements = []
        
        # View angle consistency
        enhancements.append(f"{character_analysis.view_angle} view")
        
        # Notable features
        if character_analysis.notable_features:
            features = character_analysis.notable_features[:3]
            enhancements.append(f"with {', '.join(features)}")
        
        # Art style
        enhancements.append(f"{character_analysis.art_style}")
        
        return f"{base_pose}, {', '.join(enhancements)}"
    
    def _plan_custom_animation(
        self,
        animation_type: str,
        character_analysis: CharacterAnalysis,
        frame_count: int,
        custom_prompt: Optional[str]
    ) -> AnimationPlan:
        """
        Generate custom animation using LLM.
        """
        prompt = f"""Create a {frame_count}-frame animation sequence for: {animation_type}

Character details:
- Type: {character_analysis.character_type}
- View: {character_analysis.view_angle}
- Style: {character_analysis.art_style}
- Features: {', '.join(character_analysis.notable_features)}

{"Additional context: " + custom_prompt if custom_prompt else ""}

Provide a JSON array with {frame_count} frames, each containing:
- pose_name: short name for the pose
- pose_description: detailed pose description
- movement_description: what motion is happening
- key_changes: list of specific changes from neutral pose

Return ONLY valid JSON array."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000,
                temperature=0.7
            )
            
            content = response.choices[0].message.content
            
            # Clean markdown if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            frames_data = json.loads(content.strip())
            
            frames = [
                AnimationFrame(
                    frame_index=i,
                    pose_name=f["pose_name"],
                    pose_description=f["pose_description"],
                    movement_description=f["movement_description"],
                    key_changes=f.get("key_changes", [])
                )
                for i, f in enumerate(frames_data)
            ]
            
            return AnimationPlan(
                animation_type=animation_type,
                frame_count=frame_count,
                loop=True,  # Assume loop for custom
                fps_recommendation=8,
                frames=frames
            )
            
        except Exception as e:
            print(f"Custom animation generation failed: {e}")
            # Fallback to simple frames
            return self._create_fallback_plan(animation_type, frame_count)
    
    def _create_fallback_plan(
        self,
        animation_type: str,
        frame_count: int
    ) -> AnimationPlan:
        """Create a simple fallback animation plan."""
        frames = [
            AnimationFrame(
                frame_index=i,
                pose_name=f"frame_{i+1}",
                pose_description=f"{animation_type} pose {i+1} of {frame_count}",
                movement_description=f"animation frame {i+1}",
                key_changes=[f"variation {i+1}"]
            )
            for i in range(frame_count)
        ]
        
        return AnimationPlan(
            animation_type=animation_type,
            frame_count=frame_count,
            loop=True,
            fps_recommendation=8,
            frames=frames
        )


def plan_animation(
    animation_type: str,
    character_analysis: CharacterAnalysis,
    frame_count: Optional[int] = None
) -> AnimationPlan:
    """
    Convenience function to plan an animation.
    
    Args:
        animation_type: Type of animation
        character_analysis: Character analysis object
        frame_count: Optional frame count override
        
    Returns:
        AnimationPlan object
    """
    planner = PosePlanner()
    return planner.plan_animation(animation_type, character_analysis, frame_count)
