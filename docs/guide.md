# Training and inference

[Overview](../README.md) · [Method figures](https://zhouannan.github.io/RelayMVS/#method) · [Evaluation](#evaluation)

Run commands from the repository root. Use Python 3.10 and a CUDA build of PyTorch 2.1 or later for training and dataset inference. The optional attention kernels have PyTorch fallbacks.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python tools/smoke_r3e.py
```

The last command checks three layer selections and two calls to the shared full-resolution head on the CPU. Pass `--model PATH` to check a trained checkpoint.

## Checkpoints and data

Weights are separate from the source tree. Fine-tuning starts from the [MVSFormer++](https://github.com/maybeLx/MVSFormerPlusPlus) BlendedMVS checkpoint, including its DINOv2 ViT-B/14 encoder. The [training config](../config/mr_mvs_v2_multiscale.json) pins the initialization file by SHA-256 and gives the default locations. Use a trained RelayMVS checkpoint for inference.

The training loader expects these paths relative to the corresponding dataset root. Use the scene IDs in [lists](../lists).

```text
DTU/
  Cameras/{pair.txt,00000000_cam.txt,...}
  Rectified_raw/<scan>/rect_001_0_r5000.png
  Depths_raw/<scan>/{depth_map_0000.pfm,depth_visual_0000.png}
  mono_depth/<scan>/rect_001_max.npy

BlendedMVS/
  <scene>/blended_images/00000000.jpg
  <scene>/cams/{pair.txt,00000000_cam.txt,...}
  <scene>/rendered_depth_maps/00000000.pfm
  <scene>/mono_depth/00000000.npy
```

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

## Fine-tuning

The multi-scale recipe uses five views for DTU and nine for high-resolution BlendedMVS, including the reference image. The DINOv2 encoder is frozen. Train for ten epochs and select the checkpoint with the lowest mean validation Bad2 across the two datasets. Pass `--smoke_test` to check one training and validation batch per dataset before a full run.

```bash
export CUDA_VISIBLE_DEVICES=0
python train.py -c config/mr_mvs_v2_multiscale.json -e relaymvs \
  --pretrained ../weights/mvsformerpp/blended_best.pth \
  --dtu_root ../data/dtu/train --blended_root ../data/blended/highres
```

To resume, replace `--pretrained` and its path with `--resume` and a training checkpoint. Use the same sampling configuration.

## Depth estimation

```bash
export CUDA_VISIBLE_DEVICES=0
MODEL=../results/training/relaymvs/checkpoints/model_best.pth
python infer.py --model "$MODEL" --dataset eth3d --testpath inputs/eth3d \
  --testlist lists/eth3d/test.txt --outdir outputs/eth3d
```

The default E variant enables [TCE](../models/evidence.py), [SCP](../models/consensus_fusion.py), [LSH](../models/handoff.py) and [peak remeasurement](../models/networks/DINOv2_mvsformer_model.py). To process one scene, supply a text file containing just that scene name. Each scene folder contains `depth_est` (expectation by default), `depth_peak`, `confidence`, the images, cameras and view pairs.

The benchmark runs share the epoch-7 weights. Their inference settings are listed below. [infer.py](../infer.py) selects view counts and image limits by dataset.

| Dataset | Variant | Views | Max. height × width | Layered hand-off | Remeasurement |
|:---|:---|---:|---:|:---:|:---:|
| DTU | r3 | 5 | 1152 × 1536 | — | — |
| T&T | c | 20 | 1088 × 1920 | — | ✓ |
| ETH3D | e | 11 | 1600 × 2432 | ✓ | ✓ |

```bash
python infer.py --variant r3 --model "$MODEL" --dataset dtu --testpath inputs/dtu \
  --testlist lists/dtu/test.txt --outdir outputs/dtu
python infer.py --variant c --model "$MODEL" --dataset tt --testpath inputs/intermediate \
  --testlist lists/tanksandtemples/intermediate.txt --use_short_range --outdir outputs/intermediate
python infer.py --variant c --model "$MODEL" --dataset tt --testpath inputs/advanced \
  --testlist lists/tanksandtemples/advanced.txt --outdir outputs/advanced
```

For a point cloud, run the generic dynamic consistency filter on a scene. Benchmark fusion presets are separate.

```bash
python fusion.py --dense_folder outputs/eth3d/bridge --filter_method dpcd --depth_folder depth_peak
```

## Evaluation

- **DTU.** The [22-scan results](dtu.csv) use the [Python implementation of the DTU Points protocol](../evaluation/dtu.py). Accuracy is 0.27147 mm and completeness is 0.25194 mm. Their average is 0.26170 mm. The same fusion setting was used across all scans.
- **Tanks and Temples.** [Submission 11026](https://www.tanksandtemples.org/details/11026/) scores 69.31 on Intermediate and 45.39 on Advanced. Each split averages the per-scene F-scores.
- **ETH3D.** The high-resolution multi-view score uses a 2 cm tolerance. RelayMVS scores [88.12 on the test split](https://www.eth3d.net/result_details?id=2836). The training result of 83.5 averages the best ground-truth-scored candidate for each of 13 training scenes.

The reference checkpoint has SHA-256 `620dd0f867c2e941d475c98512ea0bbb3c2302523c4487d558cf56023039dbf3`.

For DTU, put `Points/stl` and `ObsMask` under the evaluation root.

```bash
python tools/evaluate_fusion.py dtu --gt-root ../data/dtu/evaluation \
  --points outputs/dtu --pattern 'scan{scan}/depth_peak.ply' --out outputs/dtu-report.json
```

### Comparison sources

The [MVSFormer++ paper](https://arxiv.org/html/2401.11673v1) reports the base results in Tables 2, 3 and 12. The [BridgeMVS tables](https://arxiv.org/html/2611.30787v1) include the earlier multi-view baselines and distinguish the high-resolution DTU variant. See also [EC-MVSNet](https://ojs.aaai.org/index.php/AAAI/article/download/37972/41934#page=6), [SPE-MVS](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_SPE-MVS_Spatial_Position_Encoding_Enhanced_Multi-View_Stereo_with_Monocular_Depth_CVPR_2026_paper.pdf#page=7) and the ETH3D [training](https://www.eth3d.net/high_res_multi_view?set=training) and [test](https://www.eth3d.net/high_res_multi_view) leaderboards. The ETH3D entries for [SPE-MVS-test](https://www.eth3d.net/result_details?id=1124) and [MonoMVSNet](https://www.eth3d.net/result_details?id=2098) use their displayed submission names.
