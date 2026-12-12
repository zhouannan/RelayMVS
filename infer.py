"""RelayMVS depth estimation with the E inference path enabled by default."""

import os
from pathlib import Path

from test_stage_refine import build_parser, run

# View counts include the reference. Maximum dimensions are height, width.
INPUTS = {
    "dtu": (5, 1152, 1536),
    "tt": (20, 1088, 1920),
    "eth3d": (11, 1600, 2432),
    "blended": (5, 576, 768),
}


def parse_args(argv=None):
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(config=str(Path(__file__).resolve().parent / "config/mr_mvs_v2_multiscale.json"),
                        refine_iters=0, readout="expectation", chunk_size=24,
                        view_cache_size=48, pair_cache_size=64,
                        num_view=None, max_h=None, max_w=None)
    parser.add_argument("--variant", choices=("e", "c", "r3"), default="e",
                        help="E uses layered hand-off and peak remeasurement. C only remeasures. R3 uses one pass.")
    args = parser.parse_args(argv)
    for key, value in zip(("num_view", "max_h", "max_w"), INPUTS[args.dataset]):
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def configure(variant):
    os.environ["MRMVS_HANDOFF"] = "234" if variant == "e" else "0"
    os.environ["MRMVS_REMEASURE"] = "0.5" if variant in ("c", "e") else "0"


if __name__ == "__main__":
    options = parse_args()
    configure(options.variant)
    run(options)
