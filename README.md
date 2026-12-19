# RelayMVS

**Relaying Calibrated Multi-View Evidence along Monocular Surfaces**

Annan Zhou, Yeduozi Yao, Li Wang, Shanding Ye, Pengwei Zhou, Jian Yao

[**Project Page**](https://zhouannan.github.io/RelayMVS/) · [Method](#method) · [Results](#results) · [Ablations](https://zhouannan.github.io/RelayMVS/#ablations) · [Gallery](https://zhouannan.github.io/RelayMVS/#gallery) · [Inference guide](docs/guide.md)

[![RelayMVS benchmark scores and depth maps compared with MVSFormer++ on Playground and Horse](docs/figures/00_Teaser.png?v=46125f7e4)](https://zhouannan.github.io/RelayMVS/)

*The outer ring marks the RelayMVS score on each axis. Labels show the original scores.*

## Method

[![RelayMVS architecture with four scales, view weighting, structure-guided voting and layered surface selection](docs/figures/01_Framework.png?v=948026b47)](https://zhouannan.github.io/RelayMVS/#method)

RelayMVS combines multi-view matching with the relative shape of a monocular depth map. A four-scale feature pyramid narrows the search from 32 inverse-depth hypotheses to 16, 8 and finally 4.

- **[Triangulation-Calibrated Evidence](docs/figures/02_View_Evidence.png?v=9cc2a5fdf)** weighs source views by how well they distinguish nearby depths and estimates the reliability of each pixel.
- **[Structure-Consensus Prior](docs/figures/03_Probability_Consensus.png?v=54634ba2c)** uses monocular depth ratios to transport neighboring distributions onto the reference ray. This lets pixels on a slope support one another at different depths.
- **[Layered Surface Hand-off](docs/figures/04_Layered_Hand_Off.png?v=c765107c0)** compares near and far layers with the interpolated depth at an occlusion boundary. The selected layer centers the next search window.

At full resolution, peak remeasurement reuses the matching head at half the inverse-depth spacing. The E inference path enables all three modules and remeasurement.

## Results

DTU reports overall distance in mm. Tanks and Temples and ETH3D report F-scores in percent. ETH3D uses the high-resolution multi-view benchmark at 2 cm.

| Method | Venue & year | DTU ↓ | T&T Intermediate ↑ | T&T Advanced ↑ | ETH3D Train ↑ | ETH3D Test ↑ |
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
| [BridgeMVS](https://arxiv.org/abs/2611.30787) | NeurIPS 2026 | 0.268 | 69.47 | 44.80 | 79.68 | 86.78 |
| [BridgeMVS (HR)](https://arxiv.org/abs/2611.30787) | NeurIPS 2026 | 0.262 | — | — | — | — |
| **RelayMVS** | — | **[0.260](docs/dtu.csv)** | **69.70** | **46.23** | **83.53** | **[88.12](https://www.eth3d.net/result_details?id=2836)** |

HR denotes high-resolution DTU training. [Evaluation details and sources](docs/guide.md#evaluation).

[![Museum and Horse recall maps](docs/figures/06_Tanks_and_Temples.png?v=4c0290bb6)](https://zhouannan.github.io/RelayMVS/#comparisons-museum)

## Getting started

```bash
conda create -n relaymvs python=3.10 -y
conda activate relaymvs
python -m pip install -r requirements.txt
python tools/smoke_r3e.py
```

The smoke test runs the E architecture on a small synthetic scene. For reconstruction, use a fine-tuned RelayMVS checkpoint and calibrated images with monocular depth maps. The [guide](docs/guide.md) covers data preparation, depth estimation and point-cloud export.

## Acknowledgements

RelayMVS builds on [MVSFormer++](https://github.com/maybeLx/MVSFormerPlusPlus) and [DINOv2](https://github.com/facebookresearch/dinov2). We use [MoGe-2](https://github.com/microsoft/MoGe) for monocular depth.

[Apache License 2.0](LICENSE)
