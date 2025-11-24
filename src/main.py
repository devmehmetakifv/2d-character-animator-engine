"""
2D Character Animator Engine - Main CLI Entry Point

LLM-powered sprite animation generator using OpenAI's latest models.
Takes a pixel art character and generates animation spritesheets.
"""

import os
import sys
from pathlib import Path
from typing import Optional

import click
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """
    🎮 2D Character Animator Engine
    
    Generate sprite animations from static pixel art characters using AI.
    
    Example usage:
    
        # Analyze a character
        python -m src.main analyze character.png
        
        # Generate a walk animation
        python -m src.main generate character.png --animation walk
        
        # Generate multiple animations
        python -m src.main generate character.png --animation walk,run,idle
    """
    pass


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), help="Output JSON file for analysis")
@click.option("--verbose", "-v", is_flag=True, help="Show detailed analysis")
def analyze(image_path: str, output: Optional[str], verbose: bool):
    """
    Analyze a pixel art character image.
    
    Extracts style, colors, proportions, and other metadata
    useful for animation generation.
    """
    from .engine.analyzer import CharacterAnalyzer
    
    click.echo(f"🔍 Analyzing character: {image_path}")
    
    try:
        analyzer = CharacterAnalyzer()
        analysis = analyzer.analyze(image_path)
        
        # Display results
        click.echo("\n📊 Character Analysis Results:")
        click.echo(f"  Dimensions: {analysis.width}x{analysis.height} pixels")
        click.echo(f"  Character Type: {analysis.character_type}")
        click.echo(f"  View Angle: {analysis.view_angle}")
        click.echo(f"  Art Style: {analysis.art_style}")
        click.echo(f"  Outline Style: {analysis.outline_style}")
        click.echo(f"  Shading: {analysis.shading_style}")
        click.echo(f"  Color Palette: {len(analysis.palette)} colors")
        
        if analysis.notable_features:
            click.echo(f"  Notable Features: {', '.join(analysis.notable_features)}")
        
        if verbose:
            click.echo(f"\n📝 Full Description:")
            click.echo(f"  {analysis.full_description}")
            click.echo(f"\n🎨 Color Palette:")
            for i, color in enumerate(analysis.palette[:8]):
                click.echo(f"  {i+1}. {color}")
        
        # Save to file if requested
        if output:
            import json
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(analysis.to_dict(), f, indent=2)
            click.echo(f"\n💾 Analysis saved to: {output}")
        
        click.echo("\n✅ Analysis complete!")
        
    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
@click.option("--animation", "-a", default="walk", help="Animation type(s): walk,run,idle,jump,attack or custom")
@click.option("--frames", "-f", type=int, default=0, help="Number of frames (0 = use default)")
@click.option("--output", "-o", type=click.Path(), help="Output path for spritesheet")
@click.option("--columns", "-c", type=int, default=4, help="Columns in spritesheet")
@click.option("--quality", "-q", type=click.Choice(["low", "medium", "high"]), default="medium", help="Image quality")
@click.option("--model", "-m", default="gpt-image-1", help="Image generation model")
@click.option("--preview", "-p", is_flag=True, help="Generate animated GIF preview")
@click.option("--no-metadata", is_flag=True, help="Skip generating JSON metadata")
@click.option("--no-cost-tracking", is_flag=True, help="Disable cost tracking")
@click.option("--save-cost-report", type=click.Path(), help="Save detailed cost report to JSON file")
def generate(
    image_path: str,
    animation: str,
    frames: int,
    output: Optional[str],
    columns: int,
    quality: str,
    model: str,
    preview: bool,
    no_metadata: bool,
    no_cost_tracking: bool,
    save_cost_report: Optional[str]
):
    """
    Generate animation spritesheet(s) for a character.
    
    Supported animations: walk, run, idle, jump, attack
    
    Examples:
    
        python -m src.main generate character.png --animation walk
        
        python -m src.main generate character.png -a walk,run -f 8 -o output/
    """
    from .engine.analyzer import CharacterAnalyzer
    from .engine.pose_planner import PosePlanner
    from .engine.frame_generator import FrameGenerator
    from .assembler.spritesheet import create_spritesheet, create_animation_preview
    from .utils.cost_tracker import get_tracker, reset_tracker
    
    # Initialize cost tracking
    track_costs = not no_cost_tracking
    if track_costs:
        tracker = reset_tracker()
        tracker.start()
    
    # Parse animation types
    animation_types = [a.strip() for a in animation.split(",")]
    
    click.echo(f"🎬 Starting animation generation")
    click.echo(f"  Character: {image_path}")
    click.echo(f"  Animations: {', '.join(animation_types)}")
    click.echo(f"  Quality: {quality}")
    click.echo(f"  Model: {model}")
    if track_costs:
        click.echo(f"  💰 Cost tracking: ENABLED")
    
    try:
        # Step 1: Analyze character
        click.echo("\n📊 Step 1/4: Analyzing character...")
        analyzer = CharacterAnalyzer(track_costs=track_costs)
        analysis = analyzer.analyze(image_path)
        click.echo(f"  ✓ Detected: {analysis.character_type}, {analysis.art_style}")
        
        # Initialize other components
        planner = PosePlanner()
        generator = FrameGenerator(model=model, quality=quality, track_costs=track_costs)
        
        # Process each animation
        for anim_type in animation_types:
            click.echo(f"\n🎯 Generating '{anim_type}' animation...")
            
            # Step 2: Plan animation
            click.echo(f"  📋 Step 2/4: Planning keyframes...")
            frame_count = frames if frames > 0 else None
            plan = planner.plan_animation(anim_type, analysis, frame_count)
            click.echo(f"  ✓ Planned {plan.frame_count} frames at {plan.fps_recommendation} FPS")
            
            # Step 3: Generate frames
            click.echo(f"  🖼️  Step 3/4: Generating frames...")
            
            def progress_callback(current, total):
                pct = int(current / total * 100)
                click.echo(f"\r  ✓ Generated {current}/{total} frames ({pct}%)", nl=False)
            
            generated_frames = generator.generate_frames(
                image_path,
                analysis,
                plan,
                progress_callback=progress_callback
            )
            click.echo()  # New line after progress
            
            # Step 4: Assemble spritesheet
            click.echo(f"  📦 Step 4/4: Assembling spritesheet...")
            
            # Determine output path
            if output:
                if len(animation_types) > 1:
                    output_dir = Path(output)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    output_path = output_dir / f"{anim_type}_spritesheet.png"
                else:
                    output_path = Path(output)
            else:
                output_path = Path("output") / f"{Path(image_path).stem}_{anim_type}_spritesheet.png"
            
            spritesheet, metadata = create_spritesheet(
                generated_frames,
                output_path,
                animation_type=anim_type,
                fps=plan.fps_recommendation,
                loop=plan.loop,
                columns=columns,
                save_metadata=not no_metadata
            )
            
            click.echo(f"  ✓ Saved: {output_path}")
            click.echo(f"    Size: {metadata.sheet_width}x{metadata.sheet_height} ({metadata.columns}x{metadata.rows} grid)")
            
            # Generate preview GIF if requested
            if preview:
                gif_path = output_path.with_suffix(".gif")
                create_animation_preview(
                    generated_frames,
                    gif_path,
                    fps=plan.fps_recommendation
                )
                click.echo(f"  ✓ Preview: {gif_path}")
        
        click.echo("\n✅ Animation generation complete!")
        
        # Print cost summary
        if track_costs:
            tracker.stop()
            tracker.print_summary()
            
            # Save detailed report if requested
            if save_cost_report:
                tracker.save_report(save_cost_report)
                click.echo(f"📄 Cost report saved to: {save_cost_report}")
        
    except Exception as e:
        # Still print cost summary on error if tracking was enabled
        if track_costs:
            tracker = get_tracker()
            tracker.stop()
            click.echo("\n⚠️  Partial cost summary (generation incomplete):")
            tracker.print_summary()
        
        click.echo(f"\n❌ Error: {e}", err=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


@cli.command()
def list_animations():
    """
    List all available animation presets.
    """
    from .engine.pose_planner import ANIMATION_TEMPLATES
    
    click.echo("📚 Available Animation Presets:\n")
    
    for name, template in ANIMATION_TEMPLATES.items():
        click.echo(f"  🎬 {name}")
        click.echo(f"     Description: {template['description']}")
        click.echo(f"     Default frames: {template['default_frames']}")
        click.echo(f"     Recommended FPS: {template['fps']}")
        click.echo(f"     Loops: {'Yes' if template['loop'] else 'No'}")
        click.echo()
    
    click.echo("💡 Tip: You can also specify custom animations by name!")
    click.echo("   The AI will generate appropriate keyframes.")


@cli.command()
@click.argument("spritesheet_path", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), help="Output GIF path")
@click.option("--fps", type=int, default=8, help="Playback FPS")
def preview(spritesheet_path: str, output: Optional[str], fps: int):
    """
    Generate an animated GIF preview from an existing spritesheet.
    
    Requires the JSON metadata file to be present alongside the spritesheet.
    """
    import json
    from PIL import Image
    from .assembler.spritesheet import create_animation_preview
    
    spritesheet_path = Path(spritesheet_path)
    metadata_path = spritesheet_path.with_suffix(".json")
    
    if not metadata_path.exists():
        click.echo(f"❌ Metadata file not found: {metadata_path}", err=True)
        click.echo("   Run 'generate' with metadata enabled, or provide frame info manually.")
        sys.exit(1)
    
    try:
        # Load metadata
        with open(metadata_path) as f:
            metadata = json.load(f)
        
        # Load spritesheet
        spritesheet = Image.open(spritesheet_path)
        
        # Extract frames
        frames = []
        for frame_info in metadata["frames"]:
            x, y = frame_info["x"], frame_info["y"]
            w, h = frame_info["width"], frame_info["height"]
            frame = spritesheet.crop((x, y, x + w, y + h))
            frames.append(frame)
        
        # Create preview
        output_path = Path(output) if output else spritesheet_path.with_suffix(".gif")
        create_animation_preview(
            frames,
            output_path,
            fps=fps or metadata.get("fps_recommendation", 8)
        )
        
        click.echo(f"✅ Preview saved: {output_path}")
        
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@cli.command()
def check():
    """
    Check if the environment is properly configured.
    """
    click.echo("🔧 Checking environment...\n")
    
    # Check API key
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        masked = api_key[:8] + "..." + api_key[-4:]
        click.echo(f"  ✓ OPENAI_API_KEY: {masked}")
    else:
        click.echo("  ❌ OPENAI_API_KEY: Not set")
        click.echo("     Set it in .env file or environment variable")
    
    # Check required packages
    packages = ["openai", "PIL", "numpy", "click", "tqdm"]
    click.echo("\n  📦 Required packages:")
    
    for package in packages:
        try:
            if package == "PIL":
                import PIL
                version = PIL.__version__
            else:
                mod = __import__(package)
                version = getattr(mod, "__version__", "installed")
            click.echo(f"    ✓ {package}: {version}")
        except ImportError:
            click.echo(f"    ❌ {package}: Not installed")
    
    # Check output directory
    output_dir = Path("output")
    if output_dir.exists():
        click.echo(f"\n  ✓ Output directory exists: {output_dir.absolute()}")
    else:
        click.echo(f"\n  ℹ️  Output directory will be created: {output_dir.absolute()}")
    
    click.echo("\n✅ Environment check complete!")


@cli.command()
@click.option("--estimate", "-e", type=click.Choice(["walk", "run", "idle", "jump", "attack"]), 
              help="Estimate cost for a specific animation")
@click.option("--frames", "-f", type=int, default=8, help="Number of frames for estimate")
@click.option("--quality", "-q", type=click.Choice(["low", "medium", "high"]), default="medium", 
              help="Image quality for estimate")
def costs(estimate: Optional[str], frames: int, quality: str):
    """
    Show API pricing information and estimate costs.
    
    Pricing data as of November 2025.
    """
    from .utils.cost_tracker import TEXT_MODEL_PRICING, IMAGE_MODEL_PRICING
    
    click.echo("\n" + "=" * 60)
    click.echo("💰 OpenAI API Pricing (November 2025)")
    click.echo("=" * 60)
    
    click.echo("\n📝 Text/Vision Models (per 1M tokens):")
    click.echo("-" * 45)
    click.echo(f"  {'Model':<20} {'Input':>10} {'Output':>10}")
    click.echo("-" * 45)
    for model, prices in TEXT_MODEL_PRICING.items():
        if "gpt-4.1" in model or "gpt-5" in model:
            click.echo(f"  {model:<20} ${prices['input']:>9.2f} ${prices['output']:>9.2f}")
    
    click.echo("\n🖼️  Image Generation Models:")
    click.echo("-" * 45)
    click.echo(f"  {'Model':<20} {'Low':>8} {'Medium':>8} {'High':>8}")
    click.echo("-" * 45)
    for model, prices in IMAGE_MODEL_PRICING.items():
        if "gpt-image" in model:
            low = prices.get('output_low', 0)
            med = prices.get('output_medium', 0)
            high = prices.get('output_high', 0)
            click.echo(f"  {model:<20} ${low:>7.3f} ${med:>7.3f} ${high:>7.3f}")
    
    if estimate:
        click.echo("\n" + "=" * 60)
        click.echo(f"📊 Cost Estimate: {estimate.upper()} Animation")
        click.echo("=" * 60)
        
        # Estimate costs
        # Character analysis: ~1 vision API call
        analysis_input_tokens = 800  # prompt + image
        analysis_output_tokens = 400
        analysis_cost = (analysis_input_tokens / 1_000_000 * 3.00) + (analysis_output_tokens / 1_000_000 * 12.00)
        
        # Frame generation: frames * image cost
        quality_costs = {"low": 0.01, "medium": 0.04, "high": 0.17}
        per_frame_cost = quality_costs[quality]
        generation_cost = frames * per_frame_cost
        
        # Input tokens for prompts (~200 tokens per frame)
        prompt_token_cost = (frames * 200 / 1_000_000) * 5.00
        
        total = analysis_cost + generation_cost + prompt_token_cost
        
        click.echo(f"\n  Configuration:")
        click.echo(f"    Animation: {estimate}")
        click.echo(f"    Frames: {frames}")
        click.echo(f"    Quality: {quality}")
        
        click.echo(f"\n  Estimated Costs:")
        click.echo(f"    Character Analysis:  ${analysis_cost:.4f}")
        click.echo(f"    Prompt Tokens:       ${prompt_token_cost:.4f}")
        click.echo(f"    Image Generation:    ${generation_cost:.4f} ({frames} × ${per_frame_cost:.2f})")
        click.echo(f"    ─────────────────────────────")
        click.echo(f"    ESTIMATED TOTAL:     ${total:.4f}")
        
        click.echo(f"\n  💡 Tips to reduce costs:")
        click.echo(f"    • Use 'low' quality for testing (${frames * 0.01:.2f} vs ${generation_cost:.2f})")
        click.echo(f"    • Use gpt-image-1-mini for drafts")
        click.echo(f"    • Reduce frame count where possible")
    
    click.echo("\n" + "=" * 60)
    click.echo("📖 Source: https://openai.com/api/pricing/")
    click.echo("=" * 60 + "\n")


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
