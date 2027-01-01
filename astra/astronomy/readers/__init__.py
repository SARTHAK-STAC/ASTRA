"""Observation reader interfaces for ASTRA v0.3."""

from astra.astronomy.readers.base import ObservationReader, ReaderRegistry
from astra.astronomy.readers.psrfits import PsrfitsReader
from astra.astronomy.readers.sigproc import SigprocFilterbankReader

__all__ = ["ObservationReader", "PsrfitsReader", "ReaderRegistry", "SigprocFilterbankReader"]
