# RelayMVS

**Relaying Calibrated Multi-View Evidence along Monocular Surfaces**

Annan Zhou, Yeduozi Yao, Li Wang, Shanding Ye, Pengwei Zhou, Jian Yao

[Project page](https://zhouannan.github.io/RelayMVS/) · [Method](#method) · [Results](#results) · [Training and inference](docs/guide.md)

## Method

[![RelayMVS architecture with four scales, view weighting, structure-guided voting and layered surface selection](docs/figures/01_Framework.png)](https://zhouannan.github.io/RelayMVS/#method)

RelayMVS combines multi-view matching with the relative shape of a monocular depth map. A four-scale feature pyramid narrows the search from 32 inverse-depth hypotheses to 16, 8 and finally 4.

- **[Triangulation-Calibrated Evidence](docs/figures/02_View_Evidence.png)** weighs source views by how well they distinguish nearby depths and estimates the reliability of each pixel.
- **[Structure-Consensus Prior](docs/figures/03_Probability_Consensus.png)** uses monocular depth ratios to transport neighboring distributions onto the reference ray. This lets pixels on a slope support one another at different depths.
- **[Layered Surface Hand-off](docs/figures/04_Layered_Hand_Off.png)** compares near and far layers with the interpolated depth at an occlusion boundary. The selected layer centers the next search window.

At full resolution, [peak remeasurement](docs/figures/05_Remeasurement.png) reuses the matching head at half the inverse-depth spacing. The E inference path enables all three modules and remeasurement.

## Results

DTU reports overall distance in mm. Tanks and Temples and ETH3D report F-scores in percent. ETH3D uses the high-resolution multi-view benchmark at 2 cm.

| Method | DTU ↓ | T&T Intermediate ↑ | T&T Advanced ↑ | ETH3D Train ↑ | ETH3D Test ↑ |
|:---|---:|---:|---:|---:|---:|
| [CasMVSNet](https://arxiv.org/abs/1912.06378) | 0.355 | 56.84 | 31.12 | — | — |
| [TransMVSNet](https://arxiv.org/abs/2111.14600) | 0.305 | 63.52 | 37.00 | — | — |
| [MVSFormer](https://arxiv.org/abs/2208.02541) | 0.289 | 66.37 | 40.87 | 73.44 | 82.85 |
| [GeoMVSNet](https://github.com/doubleZ0108/GeoMVSNet) | 0.295 | 65.89 | 41.52 | — | — |
| [MVSFormer++](https://arxiv.org/html/2401.11673v1) (base) | 0.281 | 67.03 | 41.70 | — | 82.99 |
| [GoMVS](https://arxiv.org/abs/2404.07992) | 0.287 | 66.44 | 43.07 | 79.16 | 85.91 |
| [MonoMVSNet](https://arxiv.org/abs/2507.11333) | 0.278 | 68.63 | 43.58 | — | 76.49 |
| [EC-MVSNet](https://ojs.aaai.org/index.php/AAAI/article/download/37972/41934#page=6) | 0.275 | 69.32 | 44.63 | 79.44 | 86.01 |
| [SPE-MVS](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_SPE-MVS_Spatial_Position_Encoding_Enhanced_Multi-View_Stereo_with_Monocular_Depth_CVPR_2026_paper.pdf#page=7) | 0.272 | 69.13 | 44.72 | 78.79 | 86.29 |
| [BridgeMVS](https://arxiv.org/html/2611.30787v1) | 0.268 | 69.47 | 44.80 | 79.68 | 86.78 |
| [BridgeMVS (HR)](https://arxiv.org/html/2611.30787v1) | 0.262 | — | — | — | — |
| **RelayMVS** | **[0.262](docs/dtu.csv)** | **[69.31](https://www.tanksandtemples.org/details/11026/)** | **[45.39](https://www.tanksandtemples.org/details/11026/)** | **83.5** | **[88.12](https://www.eth3d.net/result_details?id=2836)** |

HR denotes high-resolution DTU training. [Evaluation details and sources](docs/guide.md#evaluation).

## Getting started

```bash
conda create -n relaymvs python=3.10 -y
conda activate relaymvs
python -m pip install -r requirements.txt
python tools/smoke_r3e.py
```

The smoke test runs the E architecture on a small synthetic scene. For reconstruction, use a fine-tuned RelayMVS checkpoint and calibrated images with monocular depth maps. The [guide](docs/guide.md) covers data preparation, fine-tuning, inference and point-cloud export.

## Acknowledgements

RelayMVS builds on [MVSFormer++](https://github.com/maybeLx/MVSFormerPlusPlus) and [DINOv2](https://github.com/facebookresearch/dinov2). We use [MoGe-2](https://github.com/microsoft/MoGe) for monocular depth.

[Apache License 2.0](LICENSE)
