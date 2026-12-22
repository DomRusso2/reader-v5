"""Reader V5: ink reader for 8 to 9.4 um scans of the Herculaneum scrolls."""
from .infer import find_direction, read_slab
from .network import ReaderV5, load_reader

__version__ = "5.0.0"
__all__ = ["ReaderV5", "find_direction", "load_reader", "read_slab"]
