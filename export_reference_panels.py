"""Render publication panels at their final physical dimensions."""
import re

import numpy as np
from matplotlib import font_manager, patheffects, rcParams
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.legend import Legend
from matplotlib.text import Text
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import Bbox


DPI = 600
AXIS_LABEL_SIZE = 12
LEGEND_FONT_SIZE = 7
PANEL_TITLE = re.compile(r'^\(([a-z])\)\s*(.+)$')
WIDE = {
    "1a", "1b", "1c", "1d", "2d", "2e", "2f", "2g", "2i",
    "3a", "3b", "3c", "3d", "3e", "4a", "4b", "4c", "4d", "4e",
    "5a", "5d", "5e", "6b", "6c", "7a", "7b", "7d",
    "S1a", "S1e", "S1g", "S1h", "S2b", "S2c", "S2d", "S2e", "S2h",
}
OMIT = {
    "2a", "2b", "2h", "2_Model_Key",
    "6c", "6d", "7e", "S1b", "S1f", "S2a", "S2d", "S2f",
}
KEEP_INSTANCES = {"2i": {1}, "6a": {1, 2, 3, 4, 5}, "S2b": {1}}


SUBSCRIPT = "₀₁₂₃₄₅₆₇₈₉"
SUPERSCRIPT = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺"
SCRIPT = re.compile(f"([{SUBSCRIPT}]+|[{SUPERSCRIPT}]+)")


def scientific_text(value):
    def format_script(match):
        token = match[0]
        if token[0] in SUBSCRIPT:
            return "$_{"+token.translate(str.maketrans(SUBSCRIPT, "0123456789"))+"}$"
        return "$^{"+token.translate(str.maketrans(SUPERSCRIPT, "0123456789-+"))+"}$"
    return SCRIPT.sub(format_script, value)


def style_text(figure, axes):
    for artist in figure.findobj(match=Text):
        artist.set_text(scientific_text(artist.get_text()))
        artist.set_fontfamily("Arial")
        artist.set_fontweight("normal")
        artist.set_fontsize(8)
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_fontsize(AXIS_LABEL_SIZE)
            axis.set_tick_params(labelsize=8)
            axis.labelpad = 4


def legend_items(legend):
    if legend is None:
        return [], []
    return list(legend.legend_handles), [label.get_text() for label in legend.get_texts()]


def axis_title(ax):
    return ax.get_title(loc="left") or ax.get_title()


def wrap_axis_label(label, renderer, max_width):
    """Wrap only when the text exceeds the available physical length."""
    font = FontProperties(family="Arial", size=AXIS_LABEL_SIZE)
    lines = []
    line = ""
    for word in label.get_text().split():
        candidate = f"{line} {word}".strip()
        width = renderer.get_text_width_height_descent(candidate, font, "$" in candidate)[0]
        if line and width > max_width:
            lines.append(line)
            line = word
        else:
            line = candidate
    label.set_text("\n".join([*lines, line]))


def fit_plot(fig, ax, colorbars, bottom, ceiling):
    """Expand the plot until its rendered decorations meet the canvas margins."""
    target = np.array([.024, bottom, .976, ceiling])
    rect = np.array([.14, bottom+.12, .83 if colorbars else .94, ceiling-.10])
    axes = [ax, *colorbars]
    for cb in colorbars:
        # Use the standalone panel geometry for the colorbar.
        cb.set_axes_locator(None)
        cb.set_box_aspect(None)
        cb.set_aspect("auto")
    renderer = fig.canvas.get_renderer()
    for _ in range(12):
        left, lower, right, top = rect
        ax.set_position([left, lower, right-left, top-lower])
        for cb in colorbars:
            cb.set_position([right+.018, lower, .016, top-lower])
        bounds = Bbox.union([a.get_tightbbox(renderer) for a in axes])
        offsets = target-bounds.transformed(fig.transFigure.inverted()).extents
        if np.max(np.abs(offsets)) < .002:
            return
        rect += offsets*.82


def place_legend(fig, ax, colorbars, handles, labels):
    """Embed a legend over the least crowded part of the existing data axes."""
    font = FontProperties(family="Arial", size=LEGEND_FONT_SIZE)
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer)
    padding = renderer.points_to_pixels(3)
    legend = Legend(
        ax, handles, [scientific_text(label) for label in labels], loc="upper left",
        bbox_to_anchor=(0, 1), bbox_transform=ax.transAxes, borderaxespad=0,
        frameon=True, framealpha=1, facecolor="white", edgecolor="#D1D5DA",
        prop=font, handlelength=1.1, labelspacing=.24, borderpad=.30, ncols=1,
    )
    box = legend.get_window_extent(renderer)
    width, height = box.width, box.height
    if width+2*padding >= bounds.width or height+2*padding >= bounds.height:
        raise ValueError(f"Vertical legend does not fit within the axes: {labels}")

    # Ignore the grid and color field when finding room, but keep heatmap
    # markers and other overlaid data visible in the occupancy check.
    hidden = [line for line in [*ax.get_xgridlines(), *ax.get_ygridlines()] if line.get_visible()]
    hidden.extend(bar._colorbar.mappable for bar in colorbars if bar._colorbar.mappable.get_visible())
    for artist in hidden:
        artist.set_visible(False)
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    pixels = rgb[
        rgb.shape[0]-int(bounds.y1)+2:rgb.shape[0]-int(bounds.y0)-2,
        int(bounds.x0)+2:int(bounds.x1)-2,
    ]
    ink = (1-pixels.min(axis=2)/255)**2
    for artist in hidden:
        artist.set_visible(True)

    w = int(np.ceil(width+2*padding))
    h = int(np.ceil(height+2*padding))
    x_max, y_max = ink.shape[1]-w, ink.shape[0]-h
    corners = [(x_max, 0), (0, 0), (x_max, y_max), (0, y_max)]
    x, y = min(corners, key=lambda c: ink[c[1]:c[1]+h, c[0]:c[0]+w].sum())
    if ink[y:y+h, x:x+w].sum() > 3:
        # Try local shifts before settling for the least overlap. Prefer a
        # corner when the reduction in overlap elsewhere is negligible.
        integral = np.pad(ink, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        xx, yy = np.meshgrid(np.linspace(0, x_max, 45).astype(int),
                             np.linspace(0, y_max, 45).astype(int))
        scores = (integral[yy+h, xx+w]-integral[yy, xx+w]
                  -integral[yy+h, xx]+integral[yy, xx])
        distance = np.minimum(xx, x_max-xx)+np.minimum(yy, y_max-yy)
        i, j = np.unravel_index(np.argmin(scores+.012*distance), scores.shape)
        x, y = xx[i,j], yy[i,j]

    # Keep the field visible through the legend where there is no empty patch.
    if colorbars:
        legend.get_frame().set_alpha(.38)
        for text in legend.get_texts():
            text.set_path_effects([patheffects.withStroke(linewidth=1.25, foreground="white")])
    elif ink[y:y+h, x:x+w].sum() > 3:
        legend.get_frame().set_alpha(.68)
    anchor = ((x+padding+2)/bounds.width, 1-(y+padding+2)/bounds.height)
    legend.set_bbox_to_anchor(anchor, transform=ax.transAxes)
    legend.set_zorder(12)
    ax.add_artist(legend)
    legend_box = legend.get_window_extent(renderer)
    if not (bounds.contains(legend_box.x0, legend_box.y0) and bounds.contains(legend_box.x1, legend_box.y1)):
        raise ValueError(f"Legend exceeds the plotting rectangle: {labels}")


def export_panels(fig, group, folder, structure_regions, names, colors):
    font_manager.findfont("Arial", fallback_to_default=False)
    rcParams.update({"mathtext.fontset":"custom", "mathtext.rm":"Arial", "mathtext.it":"Arial",
                     "mathtext.bf":"Arial", "mathtext.default":"regular"})
    positions = {ax: ax.get_position(original=True).frozen() for ax in fig.axes}
    legends = [legend_items(legend) for legend in fig.legends]
    for legend in fig.legends:
        legend.set_visible(False)
    for artist in [*fig.texts, *fig.artists]:
        artist.set_visible(False)
    colorbars = {}
    panels = {}
    for ax, position in positions.items():
        cb = getattr(ax, "_colorbar", None)
        if cb is not None:
            colorbars.setdefault(cb.mappable.axes, []).append(ax)
            continue
        title = axis_title(ax)
        match = PANEL_TITLE.match(title)
        panel = group+match[1] if match else None
        for code, (parent, region, _) in structure_regions.items():
            if parent == group and region.contains(*((position.x0+position.x1)/2, (position.y0+position.y1)/2)):
                panel = code
        if panel is None and group == "2" and title == "":
            panel, title = "2_Model_Key", "Model key"
        if panel and panel not in OMIT:
            panels.setdefault(panel, []).append((ax, match[2] if match else title))

    records = []
    for code, entries in panels.items():
        structure = code in structure_regions
        work = [entries] if structure else [[entry] for entry in entries]
        for index, subset in enumerate(work, 1):
            if code in KEEP_INSTANCES and index not in KEEP_INSTANCES[code]:
                continue
            ax, title = subset[0]
            selected = [a for a, _ in subset]
            bars = colorbars.get(ax, [])
            wide = code in WIDE
            fig.set_size_inches((17 if wide else 8.5)/2.54, 11/2.54)
            for item in fig.axes:
                item.set_visible(item in selected or item in bars)
            for item in selected:
                item.set_position(positions[item])
            if not structure:
                for location in ("left", "center", "right"):
                    ax.set_title("", loc=location)
                if code == "1b":
                    for annotation in ax.texts:
                        annotation.set_rotation(35)
                        annotation.set_rotation_mode("anchor")
                        annotation.set_ha("left")
                handles, labels = legend_items(ax.get_legend())
                if ax.get_legend() is not None:
                    ax.get_legend().set_visible(False)
                if code in {"2d", "S2b"}:
                    handles, labels = ax.get_legend_handles_labels()
                if code == "2e":
                    handles = [Line2D([], [], color=colors[name], marker="o") for name in names[-2:]]
                    labels = names[-2:]
                if code == "2f":
                    ax.set_yticks(np.arange(len(names)), names)
                    ax.set_ylabel("Model")
                if code in {"6a", "6b", "6c", "S2a"} and legends:
                    extra, extra_labels = legends[0]
                    if code == "6a":
                        present_colors = {to_rgba(line.get_color()) for line in ax.lines}
                        pairs = [(h, t) for h, t in zip(extra, extra_labels) if to_rgba(h.get_color()) in present_colors]
                        extra, extra_labels = map(list, zip(*pairs)) if pairs else ([], [])
                    handles += extra
                    labels += extra_labels
                if code == "S2f":
                    ax.set_ylabel("Predicted CO₂ ΔE")
                if code == "S2a":
                    ax.set_ylabel("PDOS (states eV⁻¹)")
            style_text(fig, selected+bars)
            if structure:
                title = {
                    "2g":"Archived MLIP winners and DFT-relaxed structures",
                    "5a":"Relaxed adsorbate and modifier neighbourhoods",
                    "S2e":"The 50 modifier identities",
                }[code]
                outer = Bbox.union([positions[a] for a in selected])
                rows = sorted({round(positions[a].y0, 8) for a in selected}, reverse=True)
                columns = sorted({round(positions[a].x0, 8) for a in selected})
                if code in {"2g", "5a"}:
                    # Give each neighbourhood more vertical space on the final canvas.
                    if code == "2g":
                        rows, columns = range(2), range(2)
                    ncols = len(columns)
                    for j, a in enumerate(selected):
                        row, col = divmod(j, ncols)
                        a.set_position([.025+col*.95/ncols, .035+(len(rows)-row-1)*.92/len(rows),
                                        .95/ncols-.006, .88/len(rows)])
                else:
                    for a in selected:
                        p = positions[a]
                        a.set_position([.025+.95*(p.x0-outer.x0)/outer.width,
                                        .035+.921*(p.y0-outer.y0)/outer.height,
                                        .95*p.width/outer.width, .921*p.height/outer.height])
            elif not ax.axison:
                ax.set_position([.028, .035, .944, .93])
            else:
                renderer = fig.canvas.get_renderer()
                wrap_axis_label(ax.xaxis.label, renderer, fig.bbox.width*.88)
                for y_label in [ax.yaxis.label, *[bar.yaxis.label for bar in bars]]:
                    wrap_axis_label(y_label, renderer, fig.bbox.height*.75)
                fit_plot(fig, ax, bars, .025, .974)
                if handles:
                    place_legend(fig, ax, bars, handles, labels)

            suffix = f"_{index:02}" if len(work)>1 else ""
            filename = f"Figure_{code}{suffix}.png"
            fig.savefig(folder/filename, dpi=DPI, facecolor="white")
            records.append((filename, title))
    return records
