# 🎮 2D Character Animator Engine

**LLM-Powered Sprite Animation Generator**

Transform static pixel art characters into animated spritesheets using OpenAI's latest AI models.

## ✨ Features

- **AI-Powered Analysis**: GPT-4.1 Vision analyzes your character's style, colors, and proportions
- **Smart Frame Generation**: GPT-Image-1 generates consistent animation frames
- **Multiple Animation Types**: Walk, run, idle, jump, attack + custom animations
- **Style Preservation**: Maintains pixel art aesthetics with palette matching
- **Spritesheet Export**: Industry-standard spritesheet format with metadata
- **GIF Preview**: Instant animated preview generation
- **Cost Tracking**: Real-time API cost tracking with detailed summary after each run

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Copy `.env.example` to `.env` and add your OpenAI API key:

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-your-key-here
```

### 3. Generate Animations

```bash
# Analyze your character
python -m src.main analyze character.png --verbose

# Generate a walk animation
python -m src.main generate character.png --animation walk

# Generate multiple animations with preview GIFs
python -m src.main generate character.png -a walk,run,idle -f 8 --preview

# Generate with custom output location
python -m src.main generate character.png -a jump -o output/my_jump.png
```

## 📖 Usage Guide

### Commands

| Command | Description |
|---------|-------------|
| `analyze` | Analyze a character image and extract style metadata |
| `generate` | Generate animation spritesheet(s) |
| `list-animations` | Show available animation presets |
| `preview` | Create GIF from existing spritesheet |
| `check` | Verify environment configuration |
| `costs` | Show API pricing information |

### Generate Options

```
Options:
  -a, --animation TEXT     Animation type(s): walk,run,idle,jump,attack
  -f, --frames INTEGER     Number of frames (0 = use default)
  -o, --output PATH        Output path for spritesheet
  -c, --columns INTEGER    Columns in spritesheet (default: 4)
  -q, --quality [low|medium|high]  Image quality
  -m, --model TEXT         Image generation model
  -p, --preview           Generate animated GIF preview
  --no-metadata           Skip generating JSON metadata
```

### Examples

```bash
# Basic walk animation
python -m src.main generate character.png -a walk

# 12-frame run animation with high quality
python -m src.main generate character.png -a run -f 12 -q high

# Multiple animations to a folder
python -m src.main generate character.png -a walk,run,idle,jump -o output/

# Custom animation (AI will generate keyframes)
python -m src.main generate character.png -a "celebrate" -f 6
```

## 🏗️ Architecture

```
2d-character-animator-engine/
├── character.png           # Your input character
├── src/
│   ├── main.py            # CLI entry point
│   ├── engine/
│   │   ├── analyzer.py    # GPT-4.1 Vision character analysis
│   │   ├── pose_planner.py    # Animation keyframe planning
│   │   └── frame_generator.py # GPT-Image-1 frame generation
│   ├── assembler/
│   │   └── spritesheet.py # Spritesheet composition
│   └── utils/
│       ├── image_utils.py # Pillow image operations
│       ├── color_utils.py # Color palette handling
│       └── cost_tracker.py # API cost tracking
├── animations/            # Animation preset configs
├── output/               # Generated spritesheets
└── requirements.txt
```

## 🔧 Pipeline

1. **Character Analysis** (GPT-4.1 Vision)
   - Extract art style, colors, proportions
   - Identify character type and features
   - Build style context for generation

2. **Pose Planning**
   - Load animation template or generate custom
   - Create frame-by-frame pose descriptions
   - Adapt poses to character specifics

3. **Frame Generation** (GPT-Image-1)
   - Generate each frame with style consistency
   - Use reference image for character likeness
   - Post-process for pixel art quality

4. **Spritesheet Assembly** (Pillow)
   - Normalize frame sizes
   - Compose into grid layout
   - Export with metadata

## 🎨 Supported Animations

| Animation | Frames | FPS | Loop |
|-----------|--------|-----|------|
| Walk | 8 | 8 | ✓ |
| Run | 8 | 12 | ✓ |
| Idle | 4 | 6 | ✓ |
| Jump | 6 | 10 | ✗ |
| Attack | 6 | 12 | ✗ |
| Custom | Variable | 8 | ✓ |

## 📋 Output Format

### Spritesheet
- PNG with transparency
- Grid layout (configurable columns)
- Normalized frame sizes

### Metadata (JSON)
```json
{
  "total_frames": 8,
  "columns": 4,
  "rows": 2,
  "frame_width": 64,
  "frame_height": 64,
  "animation_type": "walk",
  "fps_recommendation": 8,
  "loop": true,
  "frames": [
    {"index": 0, "x": 0, "y": 0, "width": 64, "height": 64},
    ...
  ]
}
```

## 🔑 API Models Used

| Model | Purpose | Notes |
|-------|---------|-------|
| GPT-4.1 | Character analysis, pose planning | Vision-capable |
| GPT-Image-1 | Frame generation | High quality |
| GPT-Image-1-mini | Frame generation (budget) | Faster, cheaper |

## 💰 Cost Tracking

The engine includes built-in cost tracking to monitor API usage.

### Viewing Pricing

```bash
# Show current API pricing
python -m src.main costs
```

### Cost Summary

After each `generate` command, you'll see a detailed cost breakdown:

```
═══════════════════════════════════════════════════════════════════════
                         💰 API COST SUMMARY
═══════════════════════════════════════════════════════════════════════

📊 Vision API (GPT-4.1)
   Calls: 1 | Input: 1,500 tokens | Output: 500 tokens
   Cost: $0.0070

🎨 Image Generation (gpt-image-1)
   Images generated: 8 | Quality: medium | Size: 1024x1024
   Cost: $0.3200

───────────────────────────────────────────────────────────────────────
💵 TOTAL COST: $0.3270
   Duration: 45.2s
═══════════════════════════════════════════════════════════════════════
```

### Pricing (November 2025)

| Model | Input | Output | Images |
|-------|-------|--------|--------|
| GPT-4.1 | $2.00/1M tokens | $8.00/1M tokens | - |
| GPT-Image-1 | $5.00/1M tokens | - | $0.01-$0.17/image |
| GPT-Image-1-mini | $2.00/1M tokens | - | $0.005-$0.085/image |

Image costs vary by size and quality:
- **Low quality**: ~$0.01 (mini: $0.005)
- **Medium quality**: ~$0.04 (mini: $0.02)
- **High quality**: ~$0.08-$0.17 (mini: $0.04-$0.085)

## 💡 Tips for Best Results

1. **Input Quality**: Use clean, well-defined pixel art characters
2. **Clear Silhouette**: Characters with distinct outlines work best
3. **Consistent Style**: The AI preserves your art style better with consistent inputs
4. **Color Palette**: Limited palettes (8-16 colors) produce more consistent results
5. **Side View**: Side-view characters typically animate better than front-view

## 📄 License

MIT License - Feel free to use in your games!

## 🤝 Contributing

Contributions welcome! Please open an issue or PR.
