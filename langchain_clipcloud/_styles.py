"""ClipCloud styles. The style sets the look, the size and the price.

The live list comes from GET /api/styles. This copy is used for the tool description
and to fix the letter case of a style name an agent typed.
"""

from __future__ import annotations

DEFAULT_STYLE = "HD-HQ"

#: name -> (width, height, short note)
STYLES: dict[str, tuple[int, int, str]] = {
    "HD-HQ": (1024, 1024, "high quality, square, good default"),
    "lowquality": (512, 512, "draft, fastest and cheapest"),
    "standard-512": (512, 512, "basic quality, small"),
    "standard": (1024, 1024, "fast, simple scenes"),
    "smallHQ": (512, 512, "high quality, small"),
    "FullHD-HQ-h": (1536, 1024, "best quality, horizontal"),
    "FullHD-HQ-v": (1024, 1536, "best quality, vertical"),
    "standard-2": (1280, 832, "alternative model, wide"),
    "standard-2-FullHD": (1536, 1024, "alternative model, wide Full HD"),
    "photorealistic-1": (1280, 1024, "realistic photo"),
    "photo-horizontal": (2560, 1408, "large wide photo, landscapes"),
    "photo-portrait": (896, 1152, "portrait photo of a person"),
    "anime": (1024, 1024, "anime"),
    "illustration": (1024, 1024, "book illustration"),
    "aquarelle": (1024, 1024, "watercolor"),
    "pixel-art": (1024, 1024, "pixel art"),
    "pop-art": (1024, 1024, "pop art poster"),
    "pop-art-512": (512, 512, "pop art, small"),
    "graffiti": (1216, 832, "graffiti on a wall"),
    "oldphoto": (1024, 1024, "vintage photo"),
    "baroque": (1024, 1024, "baroque painting"),
    "neon-lines": (1152, 896, "neon line art on black"),
    "neon-noir": (1024, 1024, "dark scenes lit by neon"),
    "tilt-shift": (1024, 1024, "miniature effect, best from above"),
    "HQ-768-512-h": (768, 512, "high quality, horizontal"),
    "HQ-832-448-h": (832, 448, "high quality, horizontal"),
    "HQ-832-640-h": (832, 640, "high quality, horizontal"),
    "HQ-1024-640-h": (1024, 640, "high quality, horizontal"),
    "HQ-1200-640-h": (1216, 640, "high quality, horizontal"),
    "HQ-1280-720-h": (1280, 768, "high quality, horizontal"),
    "HQ-1920-1024-h": (1920, 1024, "horizontal, upscaled, slow"),
    "HQ-4K-h": (3840, 2048, "4K horizontal, upscaled, slow"),
    "HQ-512-768-v": (512, 768, "high quality, vertical"),
    "HQ-640-1024-v": (640, 1024, "high quality, vertical"),
    "HQ-1024-1920-v": (1024, 1920, "vertical, upscaled, slow"),
}

_BY_LOWER = {name.lower(): name for name in STYLES}


def normalize_style(name: str) -> str:
    """Returns the known spelling of a style name. Unknown names pass through for the API to check."""
    cleaned = (name or "").strip()
    return _BY_LOWER.get(cleaned.lower(), cleaned)


def style_summary() -> str:
    """One line per style, for tool descriptions."""
    return "; ".join(f"{n} {w}x{h} ({note})" for n, (w, h, note) in STYLES.items())
