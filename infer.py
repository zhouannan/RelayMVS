"""Estimate depth maps with RelayMVS."""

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
    parser.set_defaults(config=str(Path(__file__).resolve().parent / "config/inference.json"),
                        refine_iters=0, readout="expectation", chunk_size=24,
                        view_cache_size=48, pair_cache_size=64,
                        num_view=None, max_h=None, max_w=None)
    parser.add_argument("--no-lsh", dest="lsh", action="store_false",
                        help="Disable layered surface hand-off between scales.")
    parser.add_argument("--no-remeasurement", dest="remeasurement", action="store_false",
                        help="Skip the second full-resolution matching pass.")
    args = parser.parse_args(argv)
    for key, value in zip(("num_view", "max_h", "max_w"), INPUTS[args.dataset]):
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def configure(*, lsh=True, remeasurement=True):
    os.environ["RELAYMVS_HANDOFF"] = "234" if lsh else "0"
    os.environ["RELAYMVS_REMEASURE"] = "0.5" if remeasurement else "0"


if __name__ == "__main__":
    options = parse_args()
    configure(lsh=options.lsh, remeasurement=options.remeasurement)
    run(options)
