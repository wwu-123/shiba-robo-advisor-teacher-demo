# -*- coding: utf-8 -*-
"""Reliable Traditional Chinese font setup for Matplotlib on Windows and Streamlit Cloud.

The deployment installs fonts-noto-cjk through packages.txt. This module resolves
an actual font file and applies it directly to every Text artist in each figure,
so axis labels, tick labels, titles, and legends do not depend on fallback order.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import matplotlib
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from matplotlib.ft2font import FT2Font

PREFERRED_FAMILIES = [
    "Noto Sans CJK TC",
    "Microsoft JhengHei",
    "Microsoft JhengHei UI",
    "PingFang TC",
    "Noto Sans TC",
    "Noto Sans CJK JP",  # same collection includes Traditional Chinese glyphs
    "AR PL UMing TW",
    "PMingLiU",
    "MingLiU",
    "DFKai-SB",
    "WenQuanYi Zen Hei",
    "Microsoft YaHei",
]
REQUIRED_GLYPHS = "理財小幫手ETF報酬率風險投資組合股票債券配置"
_SELECTED_FONT_PATH: Optional[Path] = None
_SELECTED_FONT_FAMILY: Optional[str] = None


def _candidate_files() -> list[Path]:
    windir = Path(os.environ.get("WINDIR", r"C:\\Windows"))
    candidates = [
        windir / "Fonts" / "msjh.ttc",
        windir / "Fonts" / "msjhbd.ttc",
        windir / "Fonts" / "mingliu.ttc",
        windir / "Fonts" / "kaiu.ttf",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJKtc-Regular.otf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJKtc-Regular.ttf"),
        Path("/usr/share/fonts/truetype/arphic/uming.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
    ]
    return candidates


def _fc_match_paths() -> list[Path]:
    """Ask fontconfig for the resolved CJK font file, if available."""
    fc_match = shutil.which("fc-match")
    if not fc_match:
        return []
    found: list[Path] = []
    for family in PREFERRED_FAMILIES:
        try:
            result = subprocess.run(
                [fc_match, "-f", "%{file}", family],
                capture_output=True, text=True, timeout=3, check=False,
            )
            raw = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
            path = Path(raw) if raw else None
            if path and path.is_file() and path not in found:
                found.append(path)
        except Exception:
            continue
    return found


def _supports_required_glyphs(path: Path) -> bool:
    try:
        charmap = FT2Font(str(path)).get_charmap()
        return all(ord(char) in charmap for char in REQUIRED_GLYPHS)
    except Exception:
        # Some TTC collections cannot be inspected by a particular FreeType build.
        # They are still registered and tested through normal Matplotlib rendering.
        return path.suffix.lower() in {".ttc", ".otc"}


def configure_chinese_font() -> Optional[str]:
    """Register a usable CJK font and set Matplotlib defaults."""
    global _SELECTED_FONT_PATH, _SELECTED_FONT_FAMILY
    matplotlib.rcParams["axes.unicode_minus"] = False

    candidates = _candidate_files() + _fc_match_paths()
    seen: set[str] = set()
    for path in candidates:
        try:
            resolved = str(path.resolve())
            if resolved in seen or not path.is_file():
                continue
            seen.add(resolved)
            if not _supports_required_glyphs(path):
                continue
            font_manager.fontManager.addfont(resolved)
            family = FontProperties(fname=resolved).get_name()
            if not family:
                continue
            _SELECTED_FONT_PATH = Path(resolved)
            _SELECTED_FONT_FAMILY = family
            matplotlib.rcParams["font.family"] = "sans-serif"
            matplotlib.rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return family
        except Exception:
            continue

    # Font-family fallback in case direct file lookup is unavailable.
    for family in PREFERRED_FAMILIES:
        try:
            path = font_manager.findfont(
                FontProperties(family=family), fallback_to_default=False
            )
            if _supports_required_glyphs(Path(path)):
                _SELECTED_FONT_PATH = Path(path)
                _SELECTED_FONT_FAMILY = family
                matplotlib.rcParams["font.family"] = family
                matplotlib.rcParams["axes.unicode_minus"] = False
                return family
        except Exception:
            continue

    _SELECTED_FONT_PATH = None
    _SELECTED_FONT_FAMILY = None
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    return None


def apply_chinese_font(fig):
    """Apply the resolved CJK font directly to all titles, axes, ticks and legends."""
    if _SELECTED_FONT_PATH is None:
        configure_chinese_font()
    if _SELECTED_FONT_PATH is None:
        return False

    for artist in fig.findobj(match=Text):
        try:
            prop = FontProperties(
                fname=str(_SELECTED_FONT_PATH),
                size=artist.get_fontsize(),
                weight=artist.get_fontweight(),
                style=artist.get_fontstyle(),
            )
            artist.set_fontproperties(prop)
        except Exception:
            continue
    fig.canvas.draw()
    return True


def font_status() -> dict:
    return {
        "family": _SELECTED_FONT_FAMILY,
        "path": str(_SELECTED_FONT_PATH) if _SELECTED_FONT_PATH else None,
        "ready": _SELECTED_FONT_PATH is not None,
    }
