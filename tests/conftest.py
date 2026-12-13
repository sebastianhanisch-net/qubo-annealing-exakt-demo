"""Gemeinsamer Importpfad: der Wurzelordner der Demo steht im Suchpfad der Tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
