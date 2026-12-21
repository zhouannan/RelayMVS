# RelayMVS: Relaying Reliable Multi-View Evidence with Monocular Geometry

Annan Zhou, Siyuan You, Zhao Liu, Pengwei Zhou, Xiaosong Wei, Jian Yao, Li Li<sup>†</sup><br>
School of Remote Sensing and Information Engineering, Wuhan University<br>
<sup>†</sup> Corresponding author

[**Paper**](https://zhouannan.github.io/RelayMVS/papers/RelayMVS.pdf) · [**Appendix**](https://zhouannan.github.io/RelayMVS/papers/RelayMVS_Appendix.pdf) · [**Project page**](https://zhouannan.github.io/RelayMVS/) · [Method](#method) · [Results](#results) · [Ablations](#ablations-on-tanks-and-temples) · [Inference guide](docs/guide.md)

[![RelayMVS benchmark scores and depth comparisons with MVSFormer++ on Playground and Horse](docs/figures/00_Teaser.png?v=9c33113c5e)](https://zhouannan.github.io/RelayMVS/)

## Method

[![Four-scale RelayMVS architecture with triangulation-aware view weighting, structure-guided voting and layered surface selection](docs/figures/01_Framework.png?v=63da3d4ba6)](https://zhouannan.github.io/RelayMVS/#method)

RelayMVS uses monocular geometry to combine matching evidence across views, neighboring pixels and scales.

- **[Triangulation-Calibrated Evidence (TCE)](https://zhouannan.github.io/RelayMVS/#method-tce)** weights source views by how well they distinguish nearby depths and estimates the reliability of each pixel.
- **[Structure-Consensus Prior (SCP)](https://zhouannan.github.io/RelayMVS/#method-scp)** uses monocular depth ratios to align neighboring depth distributions on the target ray. Each round updates both the distributions and the voting confidences.
- **[Layered Surface Hand-off (LSH)](https://zhouannan.github.io/RelayMVS/#method-lsh)** compares near and far surface hypotheses with the interpolated depth at an occlusion boundary. The selected surface centers the next search window.

At full resolution, peak remeasurement reuses the matching head at half the original inverse-depth spacing.

## Results

| Method | Venue & year | DTU (mm) ↓ | T&T Intermediate (%) ↑ | T&T Advanced (%) ↑ | ETH3D Train (%) ↑ | ETH3D Test (%) ↑ |
|:---|:---|---:|---:|---:|---:|---:|
| [CasMVSNet](https://openaccess.thecvf.com/content_CVPR_2020/html/Gu_Cascade_Cost_Volume_for_High-Resolution_Multi-View_Stereo_and_Stereo_Matching_CVPR_2020_paper.html) | CVPR 2020 | 0.355 | 56.84 | 31.12 | — | — |
| [TransMVSNet](https://openaccess.thecvf.com/content/CVPR2022/html/Ding_TransMVSNet_Global_Context-Aware_Multi-View_Stereo_Network_With_Transformers_CVPR_2022_paper.html) | CVPR 2022 | 0.305 | 63.52 | 37.00 | — | — |
| [MVSFormer](https://mlanthology.org/tmlr/2022/cao2022tmlr-mvsformer/) | TMLR 2022 | 0.289 | 66.37 | 40.87 | 73.44 | 82.85 |
| [GeoMVSNet](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_GeoMVSNet_Learning_Multi-View_Stereo_With_Geometry_Perception_CVPR_2023_paper.html) | CVPR 2023 | 0.295 | 65.89 | 41.52 | — | — |
| [MVSFormer++](https://iclr.cc/virtual/2024/poster/17493) (base) | ICLR 2024 | 0.281 | 67.03 | 41.70 | — | 82.99 |
| [GoMVS](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_GoMVS_Geometrically_Consistent_Cost_Aggregation_for_Multi-View_Stereo_CVPR_2024_paper.html) | CVPR 2024 | 0.287 | 66.44 | 43.07 | 79.16 | 85.91 |
| [MonoMVSNet](https://openaccess.thecvf.com/content/ICCV2025/html/Jiang_MonoMVSNet_Monocular_Priors_Guided_Multi-View_Stereo_Network_ICCV_2025_paper.html) | ICCV 2025 | 0.278 | 68.63 | 43.58 | — | 76.49 |
| [EC-MVSNet](https://ojs.aaai.org/index.php/AAAI/article/view/37972) | AAAI 2026 | 0.275 | 69.32 | 44.63 | 79.44 | 86.01 |
| [SPE-MVS](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_SPE-MVS_Spatial_Position_Encoding_Enhanced_Multi-View_Stereo_with_Monocular_Depth_CVPR_2026_paper.html) | CVPR 2026 | 0.272 | 69.13 | 44.72 | 78.79 | 86.29 |
| [LG-MVSNet](https://arxiv.org/abs/2612.16250) | arXiv 2026 | 0.270 | 69.47 | 45.03 | — | — |
| [BridgeMVS](https://arxiv.org/abs/2611.30787) | NeurIPS 2026 | 0.268 | 69.47 | 44.80 | 79.68 | 86.78 |
| [BridgeMVS (HR)](https://arxiv.org/abs/2611.30787) | NeurIPS 2026 | 0.262 | — | — | — | — |
| **RelayMVS** | — | **[0.260](docs/dtu.csv)** | **69.70** | **46.23** | **83.53** | **[88.12](https://www.eth3d.net/result_details?id=2836)** |

ETH3D F1 at 2 cm · HR = high-resolution DTU training · [Benchmark data](docs/guide.md#evaluation)

[![Reconstruction errors on Museum and Horse with full-scene F-scores of 60.10 and 69.89 for RelayMVS](docs/figures/06_Tanks_and_Temples.png?v=7193c8d808)](https://zhouannan.github.io/RelayMVS/#comparisons-museum)

[DTU depth](https://zhouannan.github.io/RelayMVS/#comparisons-handle) · [ETH3D point clouds](https://zhouannan.github.io/RelayMVS/#comparisons-terrace) · [Martine depth errors](https://zhouannan.github.io/RelayMVS/#comparisons-regions) · [Point cloud gallery](https://zhouannan.github.io/RelayMVS/#gallery)

## Ablations on Tanks and Temples

| Configuration | Intermediate ↑ | Advanced ↑ |
|:---|---:|---:|
| MVSFormer++ | 67.03 | 41.70 |
| w/o TCE | 69.15 | 45.64 |
| w/o SCP | 68.85 | 45.15 |
| w/o LSH and remeasurement | 69.05 | 44.40 |
| w/o LSH | 69.31 | 45.39 |
| **RelayMVS (full)** | **69.70** | **46.23** |

[Component comparisons](https://zhouannan.github.io/RelayMVS/#ablations) · [Per-scene F-scores](https://zhouannan.github.io/RelayMVS/data/ablations.csv?v=6d2b65265c) · [Supplementary comparisons](https://zhouannan.github.io/RelayMVS/#supplement)

## Getting started

```bash
conda create -n relaymvs python=3.10 -y
conda activate relaymvs
python -m pip install -r requirements.txt
python tools/smoke_test.py
```

The [inference guide](docs/guide.md) covers checkpoints, data preparation, depth estimation and point cloud export.

## Acknowledgements

RelayMVS builds on [MVSFormer++](https://github.com/maybeLx/MVSFormerPlusPlus) and [DINOv2](https://github.com/facebookresearch/dinov2). We use [MoGe-2](https://github.com/microsoft/MoGe) for monocular depth.

[Apache License 2.0](LICENSE)
