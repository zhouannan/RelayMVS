"""Short, human-readable companions to the complete evaluation JSON."""

DECISIONS = {
    "unchanged_sample": "抽样结果相同，保留现有版本",
    "shortlist": "列入本周候选",
    "shortlist_local_only": "本地几何改善，优先复查",
    "hold_regression": "预估回退，暂缓本轮",
    "hold_geometry_regression": "本地几何明显退化，暂缓本轮",
    "review_small_delta": "变化落在历史误差范围，待复核",
    "manual_review": "升降信号混合，待复核",
}
FLAGS = {"same_sample": "抽样相同", "proxy_regression": "本地下降",
         "proxy_improvement": "本地上升", "mixed_or_unresolved": "未分出高低"}
REASONS = {"coverage_loss": "缺面扩大", "surface_noise": "表面噪声增大",
           "precision_coverage_tradeoff": "精度与覆盖取舍", "more_dispersed": "点分布变疏"}


def number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def markdown(report):
    kind = report["format"]
    if kind == "tanks-depth-screen-v1":
        cmp = report.get("comparison")
        title = f"{report['run']} · T&T {report['split'].title()}"
        scope = f"{len(report['scenes'])} 个场景，" + ("完整组" if report["full_split"] else "场景子集")
        if cmp is None:
            lines = [f"# {title}", "", f"{scope}。表中 F 为固定深度参照下的局部一致性百分数。", "",
                     "| 场景 | 本地 F@1% | 一致覆盖 % | 厚度 P90（原图像素足迹） | 平面度 | 最大缺口 % |",
                     "| --- | ---: | ---: | ---: | ---: | ---: |"]
            for scene, row in report["scenes"].items():
                m = row["metrics"]
                hole = m["largest_smooth_hole_fraction"]
                lines.append(f"| {scene} | {100*m['f_01']:.2f} | {100*m['recall_01']:.2f} | "
                             f"{number(m['thickness_p90_native_px'])} | {number(m['planarity_p50'],3)} | "
                             f"{number(None if hole is None else 100*hole)} |")
        else:
            lines = [f"# {title}", "", f"**{DECISIONS[cmp['decision']]}**。对照为 `{cmp['baseline']}`，{scope}。", "",
                     f"场景等权本地 F 变化为 {cmp['mean_local_f_delta_points']:+.3f} 个百分点。"]
            if cmp["estimated_server_f"] is not None:
                lines.append(f"基于已回分对照的服务器 F 估计为 {cmp['estimated_server_f']:.2f}，"
                             f"历史逐景绝对误差 P90 为 {number(cmp['historical_scene_error_p90_points'])} 分。")
            else:
                lines.append("当前仅给出本地升降信号。服务器分数估计需通过留出检验并匹配已回分的对照点云。")
            lines += ["", "各列均为候选减对照。F、P、R、缺口和孤点列使用百分点，厚度与间距使用原图像素足迹。",
                      "", "| 场景 | Δ本地F | Δ一致精度 P | Δ一致覆盖 R | Δ厚度P90 | Δ平面度 | Δ最大缺口 | Δ孤点 | Δ24邻域间距P90 | 判断 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
            for scene, row in cmp["scenes"].items():
                d = row["feature_deltas"]
                def diff(k, factor=1):
                    return number(d[k]*factor, 3) if k in d else "—"
                label = "、".join([FLAGS[row["flag"]]] + [REASONS[s] for s in row["geometry_signals"]])
                lines.append(f"| {scene} | {row['local_f_delta_points']:+.3f} | {diff('precision_01',100)} | {diff('recall_01',100)} | "
                             f"{diff('thickness_p90_native_px')} | {diff('planarity_p50')} | "
                             f"{diff('largest_smooth_hole_fraction',100)} | {diff('isolated_fraction',100)} | "
                             f"{diff('spacing_24nn_p90_native_px')} | {label} |")
            drops = [(scene, row["largest_view_drops"]) for scene, row in cmp["scenes"].items()
                     if row.get("largest_view_drops") and row["flag"] == "proxy_regression"]
            if drops:
                lines += ["", "可优先打开以下相机视图核对缺面和重影。括号内为该视图本地 F 的变化，单位为百分点。", ""]
                for scene, views in drops:
                    items = [f"`{v['view']}` ({v['local_f_delta_points']:+.2f})" for v in views]
                    lines.append(f"- {scene}　" + "、".join(items))
    elif kind == "tanks-server-calibration-v1":
        lines = ["# T&T 历史回分检验", "", f"数据组为 {report['split']}。共 {len(report['anchors'])} 次提交、"
                 f"{len(report['evidence'])} 个场景、{len(report['pairs'])} 个同场景版本对。方向统计排除官方分差"
                 f"不超过 {report['official_deadband_points']:.2f} 分的近似平局。", "",
                 "| 留出方式 | 方向命中 | 平均绝对误差（分） | 预测持平的误差（分） | 绝对误差 P90（分） |",
                 "| --- | ---: | ---: | ---: | ---: |"]
        for key, title in (("leave_scene_out","整个场景"), ("leave_scene_and_run_out","整个场景及端点提交")):
            v = report["holdouts"][key]
            if v:
                lines.append(f"| {title} | {v['direction_hits']}/{v['material_pairs']} | {v['mae_points']:.3f} | "
                             f"{v['unchanged_mae_points']:.3f} | {v['abs_error_p90_points']:.3f} |")
        if report.get("complete_package_comparisons"):
            lines += ["", "以下按完整提交包回放。几何判断只使用当时的点云和固定深度，官方分差为候选减对照。", "",
                      "| 对照 → 候选 | 本地 F 变化 | 官方 F 变化 | 几何判断 |", "| --- | ---: | ---: | --- |"]
            for p in report["complete_package_comparisons"]:
                lines.append(f"| {p['baseline']} → {p['candidate']} | {p['local_f_delta_points']:+.3f} | "
                             f"{p['official_delta_points']:+.3f} | {DECISIONS[p['geometry_decision']]} |")
        lines += ["", "各诊断量按预设方向单独比较。它们共享同一批回分，排名靠前的指标仍需用后续提交验证。", "",
                  "| 诊断量 | 方向命中 |", "| --- | ---: |"]
        for name, d in report["signal_direction_hits"].items():
            lines.append(f"| `{name}` | {d['hits']}/{d['comparisons']} |")
    elif kind == "dtu-points-v1":
        a = report["macro"]
        source = "逐点重算" if report["source"] == "python_points" else "归档 MATLAB 距离文件"
        lines = ["# DTU 点云评价", "", f"数据来自{source}。{len(report['scans'])} 个扫描的等权均值，数值越小越好，单位为 mm。",
                 "", "| 扫描 | Accuracy | Completeness | Overall |", "| --- | ---: | ---: | ---: |"]
        for name, d in list(report["scans"].items()) + [("均值", a)]:
            lines.append(f"| {name} | {d['accuracy_mm']:.5f} | {d['completeness_mm']:.5f} | {d['overall_mm']:.5f} |")
    elif kind == "tanks-public-laser-v1":
        lines = [f"# T&T 公开激光评价 · {report['scene']}", "",
                 f"距离阈值 {report['threshold_m']*1000:g} mm。Precision {report['precision_pct']:.3f}%，"
                 f"Recall {report['recall_pct']:.3f}%，F-score {report['fscore_pct']:.3f}%。",
                 "", f"评价区域内降采样点数为候选 {report['candidate_points_in_eval']:,}、"
                 f"激光 {report['laser_points_in_eval']:,}。"]
    else:
        raise ValueError(f"Unknown evaluation report format {kind}")
    return "\n".join(lines) + "\n"
