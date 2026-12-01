"""Depth-sorted metallic ball-and-stick rendering in Matplotlib data coordinates."""

from functools import lru_cache

from ase.data import covalent_radii
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
import numpy as np


NONMETALS = {"H", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I"}


ELEMENTS = {
    "H": ("#E4E7EB", .14),
    "C": ("#40434B", .24),
    "O": ("#CA322B", .235),
    "N": ("#225AB8", .245),
    "P": ("#CE821A", .275),
    "S": ("#BE8728", .28),
    "Cr": ("#8593A5", .30),
    "Zn": ("#7E9EAD", .30),
    "Zr": ("#8F88AB", .31),
    "Fe": ("#9A532F", .30),
    "Ce": ("#8A9C96", .31),
}


@lru_cache(maxsize=32)
def sphere(color):
    """Return a small transparent sphere with diffuse and specular illumination."""
    n = 104
    q = (np.arange(n) - (n - 1) / 2) / ((n - 1) / 2)
    x, y = np.meshgrid(q, q[::-1])
    radius = np.hypot(x, y)
    z = np.sqrt(np.maximum(0, 1 - radius**2))
    normal = np.stack([x, y, z], axis=-1)
    light = np.array([-.43, .53, .73])
    light /= np.linalg.norm(light)
    halfway = light + [0, 0, 1]
    halfway /= np.linalg.norm(halfway)
    diffuse = np.maximum(normal @ light, 0)
    specular = np.maximum(normal @ halfway, 0) ** 31
    broad_gloss = np.maximum(normal @ halfway, 0) ** 8
    reflected = np.maximum(normal @ np.array([.56, -.7, .44]), 0) ** 3
    base = np.array(to_rgb(color))
    rgb = base * (.25 + .78 * diffuse[..., None]) + .24 * broad_gloss[..., None]
    rgb += .65 * specular[..., None] + reflected[..., None] * [.12, .13, .15]
    rgb *= (1 - .35 * np.clip((radius - .88) / .12, 0, 1))[..., None]
    alpha = np.clip((1 - radius) * n * .5 + .45, 0, 1)
    return np.dstack((np.clip(rgb, 0, 1), alpha))


def bonds_for_positions(atoms, positions, selected):
    """Display plausible covalent contacts using the same cutoff for all views."""
    bonds = []
    symbols = atoms.get_chemical_symbols()
    for offset, i in enumerate(selected):
        for j in selected[offset + 1:]:
            if symbols[i] not in NONMETALS and symbols[j] not in NONMETALS:
                continue
            distance = np.linalg.norm(positions[i] - positions[j])
            maximum = 1.2 * (covalent_radii[atoms.numbers[i]] + covalent_radii[atoms.numbers[j]])
            if .60 < distance < maximum:
                bonds.append((i, j))
    return bonds


def unwrap_fragments(atoms, center):
    """Put each molecular fragment in a consistent periodic image around the view center."""
    symbols = atoms.get_chemical_symbols()
    vectors = atoms.get_all_distances(mic=True, vector=True)
    distances = np.linalg.norm(vectors, axis=2)
    neighbours = {i: [] for i in range(len(atoms))}
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            if symbols[i] not in NONMETALS or symbols[j] not in NONMETALS:
                continue
            if symbols[i] == symbols[j] == "O":
                continue
            cutoff = 1.2 * (covalent_radii[atoms.numbers[i]] + covalent_radii[atoms.numbers[j]])
            if .60 < distances[i, j] < cutoff:
                neighbours[i].append(j)
                neighbours[j].append(i)
    positions = vectors[center].copy()
    remaining = set(range(len(atoms)))
    fragments = []
    for root in sorted(remaining, key=lambda i: (distances[center, i], i)):
        if root not in remaining:
            continue
        remaining.remove(root)
        visited = [root]
        for i in visited:
            for j in neighbours[i]:
                if j in remaining:
                    positions[j] = positions[i] + vectors[i, j]
                    remaining.remove(j)
                    visited.append(j)
        fragments.append(visited)
    return positions, fragments


def render_metallic(ax, coordinates, symbols, selected, bonds, foreground=(), size=1, stick=1):
    """Render balls and two-tone sticks using the supplied viewing coordinates."""
    foreground = set(foreground)
    events = [(coordinates[i, 2], True, i, None) for i in selected]
    for i, j in bonds:
        events.append(((3 * coordinates[i, 2] + coordinates[j, 2]) / 4, False, i, j))
        events.append(((3 * coordinates[j, 2] + coordinates[i, 2]) / 4, False, j, i))
    for order, (_, is_atom, i, j) in enumerate(sorted(events, key=lambda event: event[0])):
        z = 3 + order
        x, y = coordinates[i, :2]
        color, radius = ELEMENTS.get(symbols[i], ("#876B54", .27))
        if is_atom:
            r = radius * size * (1.15 if i in foreground else 1)
            ax.imshow(sphere(color), extent=(x-r, x+r, y-r, y+r), interpolation="bilinear", zorder=z)
            if i in foreground:
                ax.add_patch(Circle((x, y), r*1.12, fill=False, ec="#7C4519", lw=.55, zorder=z+.3))
            continue
        middle = (coordinates[i, :2] + coordinates[j, :2]) / 2
        xs, ys = [x, middle[0]], [y, middle[1]]
        width = stick * (1.18 if i in foreground or j in foreground else 1)
        rgb = np.array(to_rgb(color))
        if symbols[i] == "H":
            rgb = rgb*.78
        for factor, shade, layer in [(2.65, rgb*.34, 0), (1.90, rgb*.78, .1),
                                      (.59, rgb*.70+.29, .2)]:
            ax.plot(xs, ys, color=np.clip(shade, 0, 1), lw=width*factor, zorder=z+layer,
                    solid_capstyle="round")


def project_modifier(parts):
    """Arrange the archived builder conformers with no added interfragment bonds."""
    coordinates, symbols, bonds = [], [], []
    left = 0
    for atoms in parts:
        pos = atoms.positions - atoms.positions.mean(axis=0)
        # Face planar rings toward the viewer, then tilt enough to retain depth.
        _, _, principal = np.linalg.svd(pos, full_matrices=True)
        basis = np.array([[.936, .274, -.221], [-.223, .943, .171], [.274, -.11, .955]])
        xyz = pos @ principal.T @ basis
        xyz[:, 0] += left - xyz[:, 0].min()
        xyz[:, 1] -= (xyz[:, 1].min() + xyz[:, 1].max()) / 2
        left = xyz[:, 0].max() + 1.5
        offset = len(symbols)
        bonds += [(i+offset,j+offset) for i,j in bonds_for_positions(atoms, pos, list(range(len(atoms))))]
        coordinates.extend(xyz)
        symbols.extend(atoms.get_chemical_symbols())
    return np.array(coordinates), symbols, bonds
