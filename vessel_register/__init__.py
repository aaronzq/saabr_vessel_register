"""Rigid registration of microscope image pairs.

Typical use::

    from vessel_register import VesselRegistrar, read_plane
    registrar = VesselRegistrar(read_plane("Ref1.tif"), background_workers=4)
    print(registrar.register(read_plane("Variants10.tif")).summary())
"""

from .registrar import AlignmentResult, VesselRegistrar
from .background import BackgroundResult, sliding_paraboloid, subtract_background
from .io import read_plane, write_plane
from .pipeline import (Candidate, RegistrationResult, RegistrationSettings, register, register_files,
                       signed_pearson, warp_to_reference)

__version__ = "0.1.0"

__all__ = ["VesselRegistrar", "AlignmentResult", "BackgroundResult", "Candidate", "RegistrationResult", "RegistrationSettings", "read_plane",
           "register", "register_files", "signed_pearson", "sliding_paraboloid", "subtract_background",
           "warp_to_reference", "write_plane"]
