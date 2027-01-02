"""生成 uvr-lite ♪ 图标（ico）及 Inno Setup 向导配图（bmp）。

用法: python scripts/make_icon.py
输出:
  - uvr_lite/ui/resources/uvr-lite.ico（多尺寸）
  - installer/assets/wizard-banner.bmp（安装向导左侧大图，328×628）
  - installer/assets/wizard-small.bmp（安装向导右上角小图，110×110）
配色: 直接从 uvr_lite/ui/theme.py 的 TOKENS 读取，与桌面主题保持一致。
字体: 依次尝试 Segoe UI Symbol / Segoe UI Emoji / DejaVu Sans，均无则用默认字体。
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from uvr_lite.ui.theme import TOKENS  # noqa: E402

OUT_DIR = ROOT / "uvr_lite" / "ui" / "resources"
WIZARD_DIR = ROOT / "installer" / "assets"

SIZE = 256
RADIUS = 56


def _rgba(hex_color: str) -> tuple[int, int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)


BG = _rgba(TOKENS["paper"])
BG_CARD = _rgba(TOKENS["paper_2"])
BORDER = _rgba(TOKENS["rule"])
FG = _rgba(TOKENS["accent"])
INK_2 = _rgba(TOKENS["ink_2"])
ACCENT_WASH = _rgba(TOKENS["accent_wash"])

FONT_CANDIDATES = [
    ("C:/Windows/Fonts/seguisym.ttf", 186),   # Segoe UI Symbol（含 U+266A ♪）
    ("C:/Windows/Fonts/seguiemj.ttf", 186),   # Segoe UI Emoji（回退）
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 186),  # Linux
    ("C:/Windows/Fonts/arial.ttf", 186),      # 最后回退
]


def find_font(size: int | None = None) -> ImageFont.FreeTypeFont:
    for path, default_size in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size or default_size)
    return ImageFont.load_default()


def draw_icon() -> Image.Image:
    """深岩灰底圆角 + 琥珀金 ♪，256x256 RGBA。"""
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(
        [0, 0, SIZE - 1, SIZE - 1],
        radius=RADIUS,
        fill=BG,
        outline=BORDER,
        width=6,
    )
    pad = 26
    d.rounded_rectangle(
        [pad, pad, SIZE - 1 - pad, SIZE - 1 - pad],
        radius=RADIUS - 14,
        fill=BG_CARD,
    )

    font = find_font()
    glyph = "\u266a"  # ♪
    bbox = d.textbbox((0, 0), glyph, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    # 水平居中；垂直方向微调 8px（♪ 视觉重心略偏下）
    x = (SIZE - w) / 2 - bbox[0]
    y = (SIZE - h) / 2 - bbox[1] - 8
    d.text((x, y), glyph, font=font, fill=FG)
    return img


def draw_wizard_banner(icon: Image.Image) -> Image.Image:
    """Inno Setup 欢迎/完成页左侧竖图（328×628 RGB，适配 100%~200% DPI）。"""
    w, h = 328, 628
    img = Image.new("RGB", (w, h), BG[:3])
    d = ImageDraw.Draw(img)

    # 底部层次色块与琥珀分隔线
    d.rectangle([0, h - 140, w, h], fill=BG_CARD[:3])
    d.rectangle([0, h - 142, w, h - 140], fill=ACCENT_WASH[:3])
    d.rectangle([w - 2, 0, w, h], fill=BORDER[:3])

    # 居中放置主图标
    badge = icon.resize((164, 164), Image.Resampling.LANCZOS)
    bx = (w - badge.width) // 2
    by = 156
    img.paste(badge, (bx, by), badge)

    # 图标下方简洁品牌名
    title_font = find_font(34)
    title = "uvr-lite"
    tb = d.textbbox((0, 0), title, font=title_font)
    tw = tb[2] - tb[0]
    d.text(((w - tw) / 2 - tb[0], by + badge.height + 28), title, font=title_font, fill=FG[:3])

    # 底部装饰声波条
    bar_heights = [18, 34, 52, 28, 62, 40, 24, 48, 30, 18]
    bar_w = 8
    gap = 12
    total_w = len(bar_heights) * bar_w + (len(bar_heights) - 1) * gap
    start_x = (w - total_w) // 2
    cy = h - 70
    for i, bh in enumerate(bar_heights):
        x0 = start_x + i * (bar_w + gap)
        color = FG[:3] if i in (2, 4, 7) else INK_2[:3]
        d.rounded_rectangle([x0, cy - bh // 2, x0 + bar_w, cy + bh // 2], radius=4, fill=color)

    return img


def draw_wizard_small(icon: Image.Image) -> Image.Image:
    """Inno Setup 内页右上角小图（110×110 RGB，高 DPI 清晰）。"""
    size = 110
    img = Image.new("RGB", (size, size), (255, 255, 255))
    badge = icon.resize((96, 96), Image.Resampling.LANCZOS)
    offset = (size - badge.width) // 2
    img.paste(badge, (offset, offset), badge)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WIZARD_DIR.mkdir(parents=True, exist_ok=True)

    img = draw_icon()
    img.save(OUT_DIR / "uvr-lite.ico", sizes=[
        (16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256),
    ])
    draw_wizard_banner(img).save(WIZARD_DIR / "wizard-banner.bmp", format="BMP")
    draw_wizard_small(img).save(WIZARD_DIR / "wizard-small.bmp", format="BMP")

    print(f"OK: {OUT_DIR / 'uvr-lite.ico'}")
    print(f"OK: {WIZARD_DIR / 'wizard-banner.bmp'}")
    print(f"OK: {WIZARD_DIR / 'wizard-small.bmp'}")


if __name__ == "__main__":
    main()
