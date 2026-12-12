import hashlib
import re
from os import PathLike

import torch


ALPHA_KEY = re.compile(r"^fusions\.(\d+)\.alpha_net\.")
V2_KEY = re.compile(r"^(?:fusions\.\d+\.)?(consensus|reliability_head|view_gate|surface_refine)\.")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_state(checkpoint):
    if isinstance(checkpoint, (str, PathLike)):
        # The original upstream BLD file includes its pickled ConfigParser.
        checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get(
        "state_dict", checkpoint.get("model", checkpoint)
    )
    result = {}
    for key, value in state.items():
        key = key[7:] if key.startswith("module.") else key
        if "pe_dict" not in key:
            result[key] = value
    return result


def alpha_keys(state, stages=(0, 1, 2)):
    stages = set(int(stage) for stage in stages)
    return {
        key: value
        for key, value in state.items()
        if (match := ALPHA_KEY.match(key))
        and int(match.group(1)) in stages
    }


def load_model_checkpoint(
    model,
    checkpoint_path,
    *,
    alpha_checkpoint_path=None,
    require_alpha=False,
    base_initialization=False,
):
    state = checkpoint_state(checkpoint_path)
    if base_initialization and any(V2_KEY.match(k) or ALPHA_KEY.match(k) for k in state):
        raise ValueError("Fresh initialization requires a plain MVSFormer++ base checkpoint. Use --resume for a v2 training run.")
    if base_initialization and alpha_checkpoint_path:
        raise ValueError("A plain base initialization cannot include an AlphaNet override")
    if alpha_checkpoint_path:
        alpha_state = alpha_keys(
            checkpoint_state(alpha_checkpoint_path),
            stages=(0, 1, 2, 3),
        )
        if not alpha_state:
            raise ValueError(
                f"No AlphaNet tensors found in {alpha_checkpoint_path}"
            )
        state.update(alpha_state)

    present_alpha = alpha_keys(state)
    if require_alpha:
        present_stages = {
            int(ALPHA_KEY.match(key).group(1))
            for key in present_alpha
        }
        if present_stages != {0, 1, 2}:
            raise ValueError(
                "Monocular inference requires trained AlphaNet weights for "
                f"stages 1-3; found stages {sorted(stage + 1 for stage in present_stages)}"
            )

    incompatible = model.load_state_dict(state, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    if any(V2_KEY.match(key) for key in unexpected) or (base_initialization and unexpected):
        raise RuntimeError("Checkpoint and model configurations differ: " + ", ".join(unexpected[:20]))
    missing = list(incompatible.missing_keys)
    # The surface step holds four scalars with usable defaults, so a network trained without it
    # can still be evaluated with it.
    required_missing = [
        key for key in missing
        if not ALPHA_KEY.match(key) and not (base_initialization and V2_KEY.match(key))
        and not key.startswith("surface_refine.")
    ]
    if required_missing:
        raise RuntimeError(
            "Checkpoint is missing required model tensors: "
            + ", ".join(required_missing[:20])
        )
    print(f"Loaded checkpoint: {checkpoint_path}")
    if alpha_checkpoint_path:
        print(f"Loaded AlphaNet override: {alpha_checkpoint_path}")
    print(
        f"Checkpoint report: missing={len(missing)}, "
        f"unexpected={len(unexpected)}, alpha_tensors={len(present_alpha)}, "
        f"fresh_v2_tensors={sum(bool(V2_KEY.match(key)) for key in missing)}"
    )
    if unexpected:
        print("Ignored unexpected keys:", unexpected[:20])
    return {
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "alpha_tensors": len(present_alpha),
    }
