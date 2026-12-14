"""Listing of the figure PNGs written by the project scripts."""

from __future__ import annotations

from pathlib import Path

from backend.config import Settings
from backend.schemas import Figure, FigureList

STATIC_PREFIX = "/static/output/"


def figure_entry(group: str, png: Path, output_dir: Path) -> Figure:
    """Figure model for one PNG inside the output folder."""
    rel = png.relative_to(output_dir).as_posix()
    stat = png.stat()
    return Figure(group=group, name=png.stem, file=png.name, path="output/" + rel,
                  url=STATIC_PREFIX + rel, size_bytes=stat.st_size, modified=stat.st_mtime)


def figures_in(group: str, folder: Path, output_dir: Path) -> list[Figure]:
    """Every PNG of one figure folder, sorted by file name."""
    if not folder.is_dir():
        return []
    pngs = sorted((p for p in folder.iterdir() if p.suffix.lower() == ".png"), key=lambda p: p.name)
    return [figure_entry(group, png, output_dir) for png in pngs]


def list_figures(settings: Settings) -> FigureList:
    """All figure PNGs of all groups."""
    figures = [fig for group, folder in settings.figure_dirs
               for fig in figures_in(group, folder, settings.output_dir)]
    return FigureList(count=len(figures), figures=figures)
