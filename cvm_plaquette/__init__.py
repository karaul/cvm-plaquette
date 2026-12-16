"""cvm_plaquette: closed-form cluster variation method with the minimal ring cluster."""

from . import kagome, qca, square_octagon
from .model import *  # noqa: F401,F403
from .model import __all__ as _model_all

__version__ = "1.1.0"
__all__ = list(_model_all) + ["kagome", "qca", "square_octagon"]
