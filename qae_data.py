"""Zugriff auf die eingefrorenen Messtabellen (data/qae_*.json, erzeugt von tools/qae_make_tables.py). Nur Lesen, mit Zwischenspeicher."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    return json.loads((DATA_DIR / f"qae_{name}.json").read_text(encoding="utf-8"))


def cell_key(fam: str, dens: float, n: int) -> str:
    return f"{fam}|{dens}|{n}"


def proof(fam: str, dens: float, n: int):
    """Beweis-Zelle (k von 6 bewiesen, Wandzeit, Knoten) oder None, wenn nicht gemessen."""
    return load("beweis")["cells"].get(cell_key(fam, dens, n))


def table(fam: str, dens: float, n: int):
    """Heuristik-Zelle der Haupttabelle oder None (nur n = 20, 30, 40, 60 gemessen)."""
    return load("tabelle")["cells"].get(cell_key(fam, dens, n))


def proof_ns(fam: str, dens: float):
    """Alle gemessenen n der Beweis-Tabelle für eine Zelle, aufsteigend."""
    return sorted(int(k.split("|")[2]) for k in load("beweis")["cells"] if k.startswith(f"{fam}|{dens}|"))
