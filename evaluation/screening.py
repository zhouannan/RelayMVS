"""Paired scene comparisons and out-of-sample checks against T&T server scores."""

from itertools import combinations
from pathlib import Path

import numpy as np


FORMAT = "tanks-depth-screen-v1"
SIGNALS = {"f_01": 1, "precision_01": 1, "recall_01": 1, "visible_coverage": 1,
           "thickness_p90_native_px": -1, "planarity_p50": 1, "isolated_fraction": -1,
           "largest_smooth_hole_fraction": -1, "smooth_double_layer_fraction": -1,
           "front_float_fraction": -1, "spacing_24nn_p90_native_px": -1, "patch_coverage": 1,
           "point_support_any": 1, "point_support_two_views": 1, "untestable_point_fraction": -1}


def compatible(a, b):
    if (a["format"] != FORMAT or b["format"] != FORMAT or a["split"] != b["split"]
            or a["protocol"] != b["protocol"]):
        raise ValueError("The split, sampling, cameras and rendering protocol must match")


def slope(pairs):
    # One coefficient through the origin. Each scene has equal total weight.
    if not pairs:
        return None
    counts = {}
    for p in pairs:
        counts[p["scene"]] = counts.get(p["scene"], 0) + 1
    x = np.array([p["local_delta"] for p in pairs])
    y = np.array([p["official_delta"] for p in pairs])
    w = np.array([1 / counts[p["scene"]] for p in pairs])
    denominator = np.sum(w * x * x)
    return max(0., float(np.sum(w * x * y) / denominator)) if denominator > 1e-12 else 0.


def holdout_summary(rows, key, deadband):
    rows = [r for r in rows if r[key] is not None]
    if not rows:
        return None
    errors = np.array([abs(r[key] - r["official_delta"]) for r in rows])
    null_errors = np.array([abs(r["official_delta"]) for r in rows])
    eligible = [r for r in rows if abs(r["official_delta"]) > deadband + 1e-9]
    hits = sum(r["official_delta"] * r[key] > 0 for r in eligible)
    scenes = sorted({r["scene"] for r in rows})
    # Resample entire scenes; pairwise comparisons sharing a scene/run are dependent.
    group_stats = []
    for s in scenes:
        group = [r for r in rows if r["scene"] == s]
        elig = [r for r in eligible if r["scene"] == s]
        gain = np.mean([abs(r["official_delta"]) - abs(r["official_delta"] - r[key]) for r in group])
        group_stats.append([gain, sum(r["official_delta"] * r[key] > 0 for r in elig), len(elig)])
    rng = np.random.default_rng(941)
    boot = np.array(group_stats)[rng.integers(len(scenes), size=(2000, len(scenes)))].sum(axis=1)
    hit_rate = boot[boot[:, 2] > 0, 1] / boot[boot[:, 2] > 0, 2]
    return {"pairs": len(rows), "material_pairs": len(eligible), "direction_hits": hits,
            "direction_fraction": hits / len(eligible) if eligible else None,
            "mae_points": float(errors.mean()), "unchanged_mae_points": float(null_errors.mean()),
            "abs_error_p90_points": float(np.quantile(errors, .90)),
            "scene_bootstrap_mae_gain_p05": float(np.quantile(boot[:, 0] / len(scenes), .05)),
            "scene_bootstrap_direction_p05": float(np.quantile(hit_rate, .05)) if len(hit_rate) else None}


def backtest(reports, labels, deadband=.1, path_map=None):
    if not reports or labels.get("metric") != "official_tanks_and_temples_fscore" or not np.isfinite(deadband) or deadband < 0:
        raise ValueError("Expected official T&T F-scores in percentage points and a nonnegative deadband")
    if labels.get("split", reports[0]["split"]) != reports[0]["split"]:
        raise ValueError("The official labels belong to a different split")
    matched, fingerprints, anchors = {}, {}, {}
    for r in reports:
        compatible(reports[0], r)
        run = r["run"]
        if run in matched:
            raise ValueError(f"Duplicate --run-id {run}")
        meta = labels["runs"][run]
        directory = Path(meta["directory"])
        matched[run], anchors[run] = {}, {}
        for scene, entry in r["scenes"].items():
            expected = directory / meta.get("files", {}).get(scene, scene + ".ply")
            if path_map and (Path(path_map[0]) == expected or Path(path_map[0]) in expected.parents):
                expected = Path(path_map[1]) / expected.relative_to(path_map[0])
            if Path(entry["ply"]).resolve() != expected.resolve():
                raise ValueError(f"Historical label points to a different PLY for {run}/{scene}")
            digest = meta.get("sample_sha256", {}).get(scene)
            if digest is not None and digest != entry["point_sample_sha256"]:
                raise ValueError(f"Historical point sample changed for {run}/{scene}")
            score = float(meta["scores"][scene])
            if not np.isfinite(score) or not 0 <= score <= 100:
                raise ValueError(f"Invalid official score for {run}/{scene}")
            if fingerprints.setdefault(scene, entry["evidence_sha256"]) != entry["evidence_sha256"]:
                raise ValueError(f"Fixed evidence changed for {scene}")
            matched[run][scene] = entry["metrics"]
            anchors[run][scene] = {"fscore": score, "sample": entry["point_sample_sha256"]}

    pairs = []
    diagnostic = {key: [0, 0] for key in SIGNALS}
    for a, b in combinations(sorted(matched), 2):
        for scene in sorted(matched[a].keys() & matched[b].keys()):
            left, right = matched[a][scene], matched[b][scene]
            obs = anchors[b][scene]["fscore"] - anchors[a][scene]["fscore"]
            pairs.append({"scene": scene, "runs": [a, b], "local_delta": 100 * (right["f_01"] - left["f_01"]),
                          "official_delta": obs})
            if abs(obs) > deadband + 1e-9:
                for k, sign in SIGNALS.items():
                    if left[k] is not None and right[k] is not None:
                        diagnostic[k][0] += int(sign * (right[k] - left[k]) * obs > 0)
                        diagnostic[k][1] += 1
    for p in pairs:
        train = [q for q in pairs if q["scene"] != p["scene"]]
        simple = slope(train)
        p["leave_scene_out"] = None if simple is None else simple * p["local_delta"]
        # For each endpoint hold out that whole run AND this whole scene. Average
        # the two predictions once per pair, preserving unique comparison counts.
        crossed = [slope([q for q in train if run not in q["runs"]]) for run in p["runs"]]
        p["leave_scene_and_run_out"] = (float(np.mean(crossed)) * p["local_delta"]
                                         if all(x is not None for x in crossed) else None)
    folds = {k: holdout_summary(pairs, k, deadband) for k in ("leave_scene_out", "leave_scene_and_run_out")}
    packages = []
    for a, b in combinations(reports, 2):
        if not (a["full_split"] and b["full_split"] and a["scenes"].keys() == b["scenes"].keys()):
            continue
        outcome = compare(b, a)
        change = [anchors[b["run"]][s]["fscore"] - anchors[a["run"]][s]["fscore"] for s in a["scenes"]]
        packages.append({"baseline": a["run"], "candidate": b["run"], "official_delta_points": float(np.mean(change)),
                         "local_f_delta_points": outcome["mean_local_f_delta_points"],
                         "geometry_decision": outcome["decision"]})
    supported = len(matched) >= 3 and len(fingerprints) >= 3 and all(
        v and v["scene_bootstrap_mae_gain_p05"] > 0 and (v["scene_bootstrap_direction_p05"] or 0) > .5
        for v in folds.values())
    return {"format": "tanks-server-calibration-v1", "split": reports[0]["split"],
            "protocol": reports[0]["protocol"], "evidence": fingerprints, "anchors": anchors,
            "status": "provisional_delta_supported" if supported else "direction_unvalidated",
            "official_deadband_points": deadband, "slope": slope(pairs),
            "max_abs_local_delta": max((abs(p["local_delta"]) for p in pairs), default=0.),
            "holdouts": folds, "pairs": pairs, "complete_package_comparisons": packages, "signal_direction_hits": {
                k: {"hits": a, "comparisons": b, "expected_sign": SIGNALS[k]} for k, (a, b) in diagnostic.items()}}


def paired_interval(candidate, baseline, key):
    if [v["view"] for v in candidate] != [v["view"] for v in baseline]:
        raise ValueError("Mismatched reference views")
    delta = 100 * np.array([x[key] - y[key] for x, y in zip(candidate, baseline)])
    n = len(delta)
    if n < 4:
        return None
    block = max(2, round(np.sqrt(n)))
    starts = np.random.default_rng(1711).integers(n, size=(1000, (n + block - 1) // block))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    return np.quantile(delta[index].mean(axis=1), [.05, .95]).tolist()


def compare(candidate, baseline, calibration=None):
    compatible(candidate, baseline)
    if calibration and (calibration["format"] != "tanks-server-calibration-v1"
                        or calibration["split"] != candidate["split"] or calibration["protocol"] != candidate["protocol"]):
        raise ValueError("Calibration split or protocol differs from this run")
    rows = {}
    for scene, c in candidate["scenes"].items():
        b = baseline["scenes"][scene]
        if c["evidence_sha256"] != b["evidence_sha256"]:
            raise ValueError(f"Reference depth or camera differs for {scene}")
        if calibration and calibration["evidence"].get(scene) != c["evidence_sha256"]:
            raise ValueError(f"Calibration used different reference evidence for {scene}")
        delta = {k: c["metrics"][k] - b["metrics"][k] for k in SIGNALS
                 if c["metrics"][k] is not None and b["metrics"][k] is not None}
        delta_f = 100 * delta["f_01"]
        bands = {k: paired_interval(c["views"], b["views"], k) for k in ("f_01", "recall_01", "precision_01")}
        f, r, p = (bands[k] for k in ("f_01", "recall_01", "precision_01"))
        if c["point_sample_sha256"] == b["point_sample_sha256"]:
            flag = "same_sample"
        elif f and f[1] < 0 and (r[1] < 0 or p[1] < 0):
            flag = "proxy_regression"
        elif f and f[0] > 0 and (r[0] > 0 or p[0] > 0):
            flag = "proxy_improvement"
        else:
            flag = "mixed_or_unresolved"
        reasons = []
        if r and r[1] < 0 and (delta.get("largest_smooth_hole_fraction", 0) > 0 or delta.get("patch_coverage", 0) < 0):
            reasons.append("coverage_loss")
        if p and p[1] < 0 and (delta.get("thickness_p90_native_px", 0) > 0 or delta.get("front_float_fraction", 0) > 0):
            reasons.append("surface_noise")
        if r and p and ((r[0] > 0 and p[1] < 0) or (p[0] > 0 and r[1] < 0)):
            reasons.append("precision_coverage_tradeoff")
        if delta.get("spacing_24nn_p90_native_px", 0) > 0 and delta.get("isolated_fraction", 0) > 0:
            reasons.append("more_dispersed")
        predicted, anchored, reason = None, None, "no_calibration"
        if calibration:
            reason = calibration["status"]
            if reason == "provisional_delta_supported":
                if abs(delta_f) > calibration["max_abs_local_delta"] + 1e-8:
                    reason = "outside_historical_range"
                else:
                    predicted = calibration["slope"] * delta_f
                    anchor = calibration["anchors"].get(baseline["run"], {}).get(scene)
                    if anchor and anchor["sample"] == b["point_sample_sha256"]:
                        anchored = float(np.clip(anchor["fscore"] + predicted, 0, 100))
        rows[scene] = {"flag": flag, "geometry_signals": reasons, "local_f_delta_points": delta_f, "feature_deltas": delta,
                       "paired_view_p05_p95_points": bands, "calibration_status": reason,
                       "estimated_server_delta_points": predicted, "estimated_server_f": anchored}
        losses = sorted(((cv["view"], 100 * (cv["f_01"] - bv["f_01"])) for cv, bv in zip(c["views"], b["views"])),
                        key=lambda item: item[1])
        rows[scene]["largest_view_drops"] = [{"view": view, "local_f_delta_points": d}
                                             for view, d in losses[:3] if d < 0]
    values = list(rows.values())
    count = len(values)
    mean_local = float(np.mean([v["local_f_delta_points"] for v in values]))
    def mean_if_all(key):
        vals = [v[key] for v in values]
        return float(np.mean(vals)) if all(x is not None for x in vals) else None
    prediction = mean_if_all("estimated_server_delta_points")
    band = None
    if all(v["flag"] == "same_sample" for v in values):
        decision = "unchanged_sample"
    elif prediction is not None:
        # A historical error scale, not a confidence interval for hidden GT.
        band = calibration["holdouts"]["leave_scene_and_run_out"]["abs_error_p90_points"]
        decision = ("shortlist" if prediction > band else
                    "hold_regression" if prediction < -band else "review_small_delta")
    elif sum(v["flag"] == "proxy_regression" for v in values) > count / 2 and mean_local < 0:
        decision = "hold_geometry_regression"
    elif (sum(v["flag"] == "proxy_improvement" for v in values) > count / 2 and mean_local > 0
          and not any(v["flag"] == "proxy_regression" or "coverage_loss" in v["geometry_signals"] for v in values)):
        decision = "shortlist_local_only"
    else:
        decision = "manual_review"
    return {"baseline": baseline["run"], "decision": decision, "full_split": candidate["full_split"],
            "scene_count": count, "mean_local_f_delta_points": mean_local,
            "estimated_server_delta_points": prediction, "estimated_server_f": mean_if_all("estimated_server_f"),
            "historical_scene_error_p90_points": band, "scenes": rows}
