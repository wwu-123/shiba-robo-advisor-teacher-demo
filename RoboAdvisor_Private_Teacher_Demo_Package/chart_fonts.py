# -*- coding: utf-8 -*-
"""Cross-platform Traditional Chinese font setup for Matplotlib charts.

The app deliberately does not bundle font files. It first checks common OS font
locations, then asks Matplotlib to use an installed CJK font family. On Windows,
Microsoft JhengHei is preferred because it covers Traditional Chinese well.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import matplotlib
from matplotlib import font_manager


PREFERRED_FONT_FAMILIES = [
    "Microsoft JhengHei",
    "Microsoft JhengHei UI",
    "Microsoft YaHei",
    "Noto Sans CJK TC",
    "Noto Sans TC",
    "PingFang TC",
    "Heiti TC",
    "PMingLiU",
    "MingLiU",
    "DFKai-SB",
    "Arial Unicode MS",
    "SimHei",
    "WenQuanYi Zen Hei",
]


def _common_font_files() -> list[Path]:
    candidates: list[Path] = []

    windir = Path(os.environ.get("WINDIR", r"C:\\Windows"))
    candidates.extend([
        windir / "Fonts" / "msjh.ttc",       # Microsoft JhengHei
        windir / "Fonts" / "msjhbd.ttc",
        windir / "Fonts" / "msjhl.ttc",
        windir / "Fonts" / "mingliu.ttc",    # PMingLiU / MingLiU
        windir / "Fonts" / "kaiu.ttf",        # DFKai-SB
        windir / "Fonts" / "msyh.ttc",        # Microsoft YaHei
    ])

    candidates.extend([
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJKtc-Regular.otf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJKtc-Regular.ttf"),
        Path("/usr/share/fonts/truetype/arphic/uming.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    ])
    return candidates


def configure_chinese_font() -> Optional[str]:
    """Set a Matplotlib CJK font and return its family name if found.

    It handles both font files installed in common OS locations and fonts already
    registered with Matplotlib. It always disables the Unicode-minus glyph issue.
    """
    matplotlib.rcParams["axes.unicode_minus"] = False

    # Explicit file registration helps Windows even when Matplotlib's font cache
    # was created before the font was installed.
    for font_path in _common_font_files():
        if font_path.is_file():
            try:
                font_manager.fontManager.addfont(str(font_path))
                family = font_manager.FontProperties(fname=str(font_path)).get_name()
                if family:
                    matplotlib.rcParams["font.family"] = "sans-serif"
                    matplotlib.rcParams["font.sans-serif"] = [family] + PREFERRED_FONT_FAMILIES
                    return family
            except Exception:
                # Try the other installed font candidates rather than preventing
                # the application from starting because one font file is invalid.
                continue

    # Fallback to fonts that the user's OS has already registered.
    for family in PREFERRED_FONT_FAMILIES:
        try:
            font_manager.findfont(
                font_manager.FontProperties(family=family),
                fallback_to_default=False,
            )
            matplotlib.rcParams["font.family"] = "sans-serif"
            matplotlib.rcParams["font.sans-serif"] = [family] + PREFERRED_FONT_FAMILIES
            return family
        except (ValueError, OSError):
            continue

    # Keep the application usable, but let the UI explain how to fix missing glyphs.
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = PREFERRED_FONT_FAMILIES + ["DejaVu Sans"]
    return None
