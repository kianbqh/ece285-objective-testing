"""Public import-only adapter; invoke one alias per process, without reading implementation text."""
import importlib
import sys
import types
from pathlib import Path

def load(alias, directory=None):
    if alias not in ('A','B'):
        raise ValueError('Choose A or B')
    course=Path(__file__).resolve().parents[2]
    opaque=Path(directory) if directory else course/'.local/real-ddpm-pair-20261205/opaque'
    pkg_dir=(opaque/alias/'ddpm_torch').resolve()
    if not (pkg_dir/'diffusion.py').is_file():
        raise FileNotFoundError('Anonymous snapshot unavailable')
    sys.dont_write_bytecode=True
    name='_blind_course_ddpm_'+alias
    package=types.ModuleType(name)
    package.__path__=[str(pkg_dir)]
    package.__package__=name
    sys.modules[name]=package
    return importlib.import_module(name+'.diffusion').GaussianDiffusion
