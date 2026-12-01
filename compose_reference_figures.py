"""Assemble the audited standalone PNGs into manuscript figure groups."""
from pathlib import Path
import re
import os
from string import ascii_lowercase

from PIL import Image, ImageChops, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures" / "individual_reference_style"
OUTPUT = FIGURES / "composites"
DPI = 600
PANEL_WIDTH = 4015
GUTTER = 105
MARGIN = 100
TAG_BAND = 150
CAPTION_MARGIN = 350

# Each row is a sequence of source panels. The second S2 row gives the
# correlation matrix more space than its companion without enlarging the PNG.
ROWS = {
    "1": (("1a", "1b"), ("1c", "1d")),
    "2": (("2c", "2d"), ("2e", "2f"), ("2g", "2i_01")),
    "3": (("3a", "3b"), ("3c", "3d"), ("3e",)),
    "4": (("4a", "4b"), ("4c", "4d_01"), ("4d_02", "4e")),
    "5": (("5a", "5b", "5c"), ("5d", "5e")),
    "6": (("6a_01", "6a_02", "6a_03"), ("6a_04", "6a_05", "6b")),
    "7": (("7a", "7b"), ("7c_01", "7c_02", "7d")),
    "S1": (("S1a", "S1c", "S1d"), ("S1e", "S1g"), ("S1h",)),
    "S2": (("S2b_01", "S2c"), ("S2e", "S2h")),
}


def get_panel(path):
    with Image.open(path) as source:
        img = source.convert("RGBA")
    white = Image.new("RGBA", img.size, "white")
    white.alpha_composite(img)
    panel = white.convert("RGB")
    background = Image.new("RGB", panel.size, "white")
    bounds = ImageChops.difference(panel, background).getbbox()
    if bounds is None:
        raise ValueError(f"Empty panel {path}")
    left, top, right, bottom = bounds
    padding = 26
    cropped = panel.crop((max(0, left-padding), max(0, top-padding),
                          min(panel.width, right+padding), min(panel.height, bottom+padding)))
    return cropped, 2 if panel.width > 3000 else 1


def compose(group, rows, font):
    content_width = PANEL_WIDTH*2+GUTTER
    canvas_width = content_width+2*MARGIN
    panels = []
    y = MARGIN
    for row in rows:
        prepared = []
        for code in row:
            source = FIGURES / f"fig{group}" / f"Figure_{code}.png"
            image, units = get_panel(source)
            cell_width = PANEL_WIDTH if units == 2 else PANEL_WIDTH//2
            if code == "S2e":
                cell_width = round(PANEL_WIDTH*.83)
            prepared.append((source, image, cell_width))
        # When a row uses three or four narrow slots, account for the extra gutter.
        total = sum(cell for _, _, cell in prepared)
        factor = min(1, (content_width-GUTTER*(len(row)-1))/total)
        widths = [int(cell*factor) for _, _, cell in prepared]
        row_width = sum(widths)+GUTTER*(len(row)-1)
        x = MARGIN+(content_width-row_width)//2
        row_height = 0
        for (source, panel, _), cell_width in zip(prepared, widths):
            if panel.width > cell_width:
                scale = cell_width/panel.width
                panel = panel.resize((cell_width, round(panel.height*scale)), Image.Resampling.LANCZOS)
            panels.append((source, panel, x+(cell_width-panel.width)//2, y))
            row_height = max(row_height, panel.height)
            x += cell_width+GUTTER
        y += TAG_BAND+row_height+GUTTER

    result = Image.new("RGB", (canvas_width, y-GUTTER+CAPTION_MARGIN), "white")
    draw = ImageDraw.Draw(result)
    for letter, (_, image, x, y) in zip(ascii_lowercase, panels):
        text = f"({letter})"
        result.paste(image, (x, y+TAG_BAND))
        draw.text((x+8, y+3), text, font=font, fill="#111111", anchor="lt")
    file = OUTPUT / f"Composite_Figure_{group}.png"
    result.save(file, dpi=(DPI,DPI), optimize=True)
    return file, len(panels)


def main():
    expected = {FIGURES / f"fig{group}" / f"Figure_{code}.png"
                for group, rows in ROWS.items() for row in rows for code in row}
    actual = set(FIGURES.glob("fig*/*.png"))
    if expected != actual or len(expected) != 47:
        raise ValueError(f"Panel set differs from layout. Missing {expected-actual}. Extra {actual-expected}.")
    OUTPUT.mkdir(exist_ok=True)
    font = ImageFont.truetype(os.environ.get("CO2_BOLD_FONT", "arialbd.ttf"), 115)
    for group, rows in ROWS.items():
        file, count = compose(group, rows, font)
        print(f"Saved {file.name} with {count} panels", flush=True)
    write_panel_map()


def write_panel_map():
    descriptions = dict(re.findall(
        r"^(Figure_\S+\.png)[ \t]+(.+)$",
        (FIGURES / "Figure_Descriptions.txt").read_text(encoding="utf8"),
        re.MULTILINE,
    ))
    lines = [
        "# Composite figures", "",
        "These nine 600 dpi PNGs combine the 47 audited standalone panels.",
        "The 350 px blank margin below the panels leaves room for a caption.",
        "All composites are 8,335 px wide. Set the desired width in Word with the aspect ratio locked.",
        "Letters follow reading order within each composite. The links identify the corresponding standalone PNGs.",
        "Full panel descriptions and source details are in [Figure_Descriptions.txt](../Figure_Descriptions.txt).", "",
        "| Composite | Letter | Standalone PNG | Panel description |",
        "| --- | --- | --- | --- |",
    ]
    for group, rows in ROWS.items():
        codes = [code for row in rows for code in row]
        for letter, code in zip(ascii_lowercase, codes):
            name = f"Figure_{code}.png"
            lines.append(f"| [{group}](Composite_Figure_{group}.png) | ({letter}) | "
                         f"[{name}](../fig{group}/{name}) | {descriptions[name]} |")
    (OUTPUT / "Panel_Map.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
