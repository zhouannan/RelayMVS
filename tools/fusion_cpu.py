"""Run fusion.py on the CPU, for example while the GPU is training.

fusion.py moves every sample to the GPU with utils.tocuda; the fusion arithmetic itself (misc/fusion.py)
follows the device of its inputs.  This wrapper keeps the samples on the CPU and then runs fusion.py
unchanged, so results match the GPU path up to floating-point summation order.

    cd <code>; CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 python tools/fusion_cpu.py <fusion.py arguments>
"""

import runpy
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import utils  # noqa: E402


def stay(value):
    if isinstance(value, dict):
        return {key: stay(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(stay(item) for item in value)
    return value


utils.tocuda = stay
sys.argv = [str(CODE / "fusion.py")] + sys.argv[1:]
runpy.run_path(str(CODE / "fusion.py"), run_name="__main__")
