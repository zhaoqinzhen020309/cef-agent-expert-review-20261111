"""Load pinned upstream packages and configure their offline runtime."""

from importlib import import_module
from importlib.util import find_spec
import os
from pathlib import Path
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
VENDORS = dict(textgrad=('textgrad', 'textgrad'), gepa=('gepa/src', 'gepa'),
               shinka=('ShinkaEvolve', 'shinka'))
ENV = dict(PYTHONUTF8='1', TEXTGRAD_DISABLE_LOGGING='1', LITELLM_LOCAL_MODEL_COST_MAP='True',
           SHINKA_PRICING_MODE='offline', SHINKA_GOOGLE_GENAI_IP_FAMILY='system',
           SHINKA_LLM_TIMEOUT='1800', LITELLM_TELEMETRY='False')


def _logsumexp(a, axis=None, b=None, keepdims=False, return_sign=False):
    import numpy as np

    values = np.asarray(a, dtype=np.result_type(np.asarray(a).dtype, np.float64))
    if b is not None:
        values, b = np.broadcast_arrays(values, b)
        values = np.where(b == 0, -np.inf, values)
    with np.errstate(invalid='ignore', divide='ignore'):
        largest = np.max(values, axis=axis, keepdims=True, initial=-np.inf)
        shift = np.where(np.isfinite(largest), largest, 0)
        result = np.exp(values - shift)
        if b is not None:
            result = result * b
        result = result.sum(axis=axis, keepdims=True)
        sign = np.sign(result)
        value = np.log(np.abs(result) if return_sign else result) + shift
    if not keepdims:
        value = np.squeeze(value, axis=axis)
        sign = np.squeeze(sign, axis=axis)
    return (value, sign) if return_sign else value


def configure():
    os.environ.update(ENV)
    # Loopback requests must remain direct even on proxy-configured hosts.
    no_proxy = os.environ.get('NO_PROXY') or os.environ.get('no_proxy', '')
    os.environ['NO_PROXY'] = os.environ['no_proxy'] = ','.join(
        dict.fromkeys(filter(None, [*no_proxy.split(','), '127.0.0.1', 'localhost'])))
    if 'scipy' not in sys.modules and find_spec('scipy') is None:
        scipy = ModuleType('scipy')
        scipy.__path__ = []
        scipy.special = ModuleType('scipy.special')
        scipy.special.logsumexp = _logsumexp
        sys.modules.update({'scipy': scipy, 'scipy.special': scipy.special})
    if 'instructor' not in sys.modules and find_spec('instructor') is None:
        instructor = ModuleType('instructor')
        instructor.Instructor = type('Instructor', (), {})
        instructor.AsyncInstructor = type('AsyncInstructor', (), {})
        sys.modules['instructor'] = instructor


def vendor(method):
    configure()
    relative, package = VENDORS[method]
    path = ROOT / 'third_party' / relative
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    if method == 'gepa' and not (path / 'gepa' / 'examples').joinpath('aime.py').is_file():
        # GEPA exposes AIME at import time. Its example dataset is unused here.
        examples = ModuleType('gepa.examples')
        examples.__path__ = []
        examples.aime = ModuleType('gepa.examples.aime')
        sys.modules.setdefault('gepa.examples', examples)
        sys.modules.setdefault('gepa.examples.aime', examples.aime)
    module = import_module(package)
    if not Path(module.__file__).resolve().is_relative_to(path):
        raise ImportError(f'{package} must come from the pinned copy in third_party')
    return module
