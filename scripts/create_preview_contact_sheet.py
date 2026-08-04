from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ):
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument(
        "items",
        nargs="+",
        help="label=absolute_png_path",
    )
    args = parser.parse_args()

    parsed: list[tuple[str, Path]] = []
    for item in args.items:
        label, separator, raw_path = item.partition("=")
        if not separator:
            raise ValueError(f"Invalid item: {item}")
        parsed.append((label, Path(raw_path)))

    columns = 2 if len(parsed) > 1 else 1
    rows = (len(parsed) + columns - 1) // columns
    panel_width = 900
    panel_height = 690
    title_height = 82
    label_height = 54
    margin = 24
    canvas = Image.new(
        "RGB",
        (
            columns * panel_width + (columns + 1) * margin,
            title_height
            + rows * (panel_height + label_height)
            + (rows + 1) * margin,
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    title_font = _font(34)
    label_font = _font(26)
    note_font = _font(20)
    draw.text((margin, 22), args.title, fill="#173B5E", font=title_font)
    draw.text(
        (canvas.width - 365, 30),
        "绿色：原始范围  红色：规范输出",
        fill="#52677A",
        font=note_font,
    )

    for index, (label, path) in enumerate(parsed):
        row, column = divmod(index, columns)
        x = margin + column * (panel_width + margin)
        y = title_height + margin + row * (panel_height + label_height)
        with Image.open(path) as source:
            image = ImageOps.contain(
                source.convert("RGB"),
                (panel_width, panel_height),
                method=Image.Resampling.LANCZOS,
            )
        panel = Image.new("RGB", (panel_width, panel_height), "white")
        panel.paste(
            image,
            ((panel_width - image.width) // 2, (panel_height - image.height) // 2),
        )
        canvas.paste(panel, (x, y))
        draw.rectangle(
            (x, y, x + panel_width, y + panel_height),
            outline="#D5DEE7",
            width=2,
        )
        draw.text(
            (x + 8, y + panel_height + 10),
            label,
            fill="#1E2F3F",
            font=label_font,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, optimize=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
