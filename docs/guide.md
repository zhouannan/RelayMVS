# Inference and evaluation

[Overview](../README.md) · [Method figures](https://zhouannan.github.io/RelayMVS/#method) · [Evaluation](#evaluation)

Run commands from the repository root. Use Python 3.10 and a CUDA build of PyTorch 2.1 or later for dataset inference. The optional attention kernels have PyTorch fallbacks.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python tools/smoke_test.py
```

The last command checks three layer selections and two calls to the shared full-resolution head on the CPU. Pass `--model PATH` to check a trained checkpoint.

## Checkpoints and data

Place the trained RelayMVS checkpoint at `weights/relaymvs/model_best.pth` and use the [inference configuration](../config/inference.json).

For inference, put one directory per scene under the input root. Store a float32 monocular depth map aligned to each RGB image. Camera files contain the world-to-camera transform, intrinsics and depth range.

```text
inputs/
  Family/
    images/00000000.jpg
    cams/00000000_cam.txt
    mono_depth/00000000.npy
    pair.txt
```

For Tanks and Temples, the loader also accepts `new_pair.txt`. It prefers `cams_1` when present. Set `MVSFORMER_TT_PREFER_CAMS=1` to prefer `cams`. The Intermediate command below checks `short_range_cameras/cams_<lowercase-scene>` first.

For ETH3D, convert undistorted high-resolution scenes with COLMAP text calibration. The optional prior generator requires [MoGe](https://github.com/microsoft/MoGe) and the [MoGe-2 ViT-L checkpoint](https://huggingface.co/Ruicheng/moge-2-vitl-normal). Repeat for each scene in the test list.

```bash
python tools/eth3d2mvs.py --scene_dir raw/bridge --out inputs/eth3d --scale 0.5
python tools/mono_moge.py --model weights/moge/model.pt --scenes inputs/eth3d/bridge
```

## Depth estimation

```bash
export CUDA_VISIBLE_DEVICES=0
MODEL=weights/relaymvs/model_best.pth
python infer.py --model "$MODEL" --dataset eth3d --testpath inputs/eth3d \
  --testlist lists/eth3d/test.txt --outdir outputs/eth3d
```

RelayMVS combines [TCE](../models/evidence.py), [SCP](../models/consensus_fusion.py), [LSH](../models/handoff.py) and [peak remeasurement](../models/networks/DINOv2_mvsformer_model.py).

For a single scene, pass a text file containing the scene name to `--testlist`. Each scene directory contains the depth maps (`depth_est` and `depth_peak`), confidence maps, images, cameras and view pairs.

| Dataset | Source views | Max. width × height |
|:---|---:|---:|
| DTU | 4 | 1536 × 1152 |
| Tanks and Temples | 19 | 1920 × 1088 |
| ETH3D | 10 | 2432 × 1600 |

```bash
python infer.py --model "$MODEL" --dataset dtu --testpath inputs/dtu \
  --testlist lists/dtu/test.txt --outdir outputs/dtu
python infer.py --model "$MODEL" --dataset tt --testpath inputs/intermediate \
  --testlist lists/tanksandtemples/intermediate.txt --use_short_range --outdir outputs/intermediate
python infer.py --model "$MODEL" --dataset tt --testpath inputs/advanced \
  --testlist lists/tanksandtemples/advanced.txt --outdir outputs/advanced
```

Run the dynamic consistency filter to export a point cloud from the peak depth maps.

```bash
python fusion.py --dense_folder outputs/eth3d/bridge --filter_method dpcd --depth_folder depth_peak
```

## Evaluation

| Dataset | Metric | RelayMVS |
|:---|:---|:---|
| [DTU](dtu.csv) | Distance (mm) ↓ | Acc. 0.26990 · Comp. 0.24951 · Overall 0.25970 |
| [Tanks and Temples](https://zhouannan.github.io/RelayMVS/data/tanks-and-temples.csv?v=e2aa93d145) | F-score ↑ | Intermediate 69.70% · Advanced 46.23% |
| ETH3D | F1 at 2 cm ↑ | Train 83.53% · [Test 88.12%](https://www.eth3d.net/result_details?id=2836) |

For [DTU evaluation](../evaluation/dtu.py), place `Points/stl` and `ObsMask` under the evaluation root.

```bash
python tools/evaluate_fusion.py dtu --gt-root ../data/dtu/evaluation \
  --points outputs/dtu --pattern 'scan{scan}/depth_peak.ply' --out outputs/dtu-report.json
```

### Comparison sources

[MVSFormer++ (Tables 2, 3 and 12)](https://arxiv.org/html/2401.11673v1) · [BridgeMVS](https://arxiv.org/html/2611.30787v1) · [EC-MVSNet](https://ojs.aaai.org/index.php/AAAI/article/download/37972/41934#page=6) · [SPE-MVS](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_SPE-MVS_Spatial_Position_Encoding_Enhanced_Multi-View_Stereo_with_Monocular_Depth_CVPR_2026_paper.pdf#page=7)

ETH3D · [Train](https://www.eth3d.net/high_res_multi_view?set=training) · [Test](https://www.eth3d.net/high_res_multi_view) · [SPE-MVS-test](https://www.eth3d.net/result_details?id=1124) · [MonoMVSNet](https://www.eth3d.net/result_details?id=2098)
