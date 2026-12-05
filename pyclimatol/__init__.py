"""
pyclimatol - Python implementation of Climatol (v4.5-0) for climate series
quality control, homogenization, and missing data infilling, with Numba
GIL-free multithreading.
"""

from .dahstat import dahstat
from .dd2m import dd2m
from .homogen import homogen
from .io.rda import load_rda, save_rda
from .io.read_dat import read_dat
from .quality_control import quality_control
from .tests import cuct, snht, wtest
from .tools import QCthresholds, datrestore, datsubset, outrename
from .utils import r3, unsufix

__version__ = '4.5.0'
__author__ = 'Ing. Kevin David Condori'
__email__ = 'ingkevindavid@gmail.com'
__license__ = 'GPL-3.0-or-later'

__all__ = [
    'homogen',
    'dd2m',
    'dahstat',
    'read_dat',
    'save_rda',
    'load_rda',
    'snht',
    'cuct',
    'wtest',
    'quality_control',
    'datrestore',
    'outrename',
    'datsubset',
    'QCthresholds',
    'unsufix',
    'r3',
]
