# HIT-UAV: Dataset Statistics

## About

HIT-UAV is a high-altitude infrared thermal UAV detection benchmark: 2,898 thermal images (640x512) picked from 43,470 video frames flown at 60-130 m over schools, parking lots, roads and playgrounds, by day and night, with 24,751 boxes across four classes (Person, Car, Bicycle, OtherVehicle).

Computed from the canonical COCO layout produced by `detectionbench-prepare-coco --dataset hituav`. See the adapter and Hydra config for how these splits are built.

## Split Summary

| Split | Images | Instances | Instances / Image |
| :--- | ---: | ---: | ---: |
| train | 2,029 | 17,518 | 8.63 |
| valid | 290 | 2,453 | 8.46 |
| test | 579 | 4,780 | 8.26 |
| **Total** | **2,898** | **24,751** | **8.54** |

## Class Distribution

![Class distribution](class_distribution.png)

| Class | Instances | Share |
| :--- | ---: | ---: |
| Person | 12,312 | 49.7% |
| Car | 7,311 | 29.5% |
| Bicycle | 4,980 | 20.1% |
| OtherVehicle | 148 | 0.6% |

## Bounding Box Geometry

- Median box area: **0.13%** of image area (mean 0.41%)
- Instances per image: mean **8.54**, median **6**, max **42**

## References

**Citation:**

```bibtex
@article{suo2023hituav,
  title={HIT-UAV: A high-altitude infrared thermal dataset for Unmanned Aerial Vehicle-based object detection},
  author={Suo, Jiashun and Wang, Tianyi and Zhang, Xingzhou and Chen, Haiyang and Zhou, Wei and Shi, Weisong},
  journal={Scientific Data},
  volume={10},
  pages={227},
  year={2023},
  doi={10.1038/s41597-023-02066-6}
}
```

- Project website: <https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset>

---

Regenerate this report with:

```bash
python -m detectionbench.scripts.dataset_stats --coco-dir <hituav_coco> --dataset hituav --output-dir docs/datasets/hituav
```
