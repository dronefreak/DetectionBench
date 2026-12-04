# RarePlanes: Dataset Statistics

## About

RarePlanes (real) is a satellite aircraft-detection benchmark: 8,525 512x512 tiles cut from 253 Maxar WorldView-3 scenes over 112 airfields, with 25,205 aircraft boxes labelled by role (seven civil and military classes) and fine-grained attributes such as engine count, wing type and wingspan.

Computed from the canonical COCO layout produced by `detectionbench-prepare-coco --dataset rareplanes`. See the adapter and Hydra config for how these splits are built.

## Split Summary

| Split | Images | Instances | Instances / Image |
| :--- | ---: | ---: | ---: |
| train | 4,939 | 15,262 | 3.09 |
| valid | 876 | 3,131 | 3.57 |
| test | 2,710 | 6,812 | 2.51 |
| **Total** | **8,525** | **25,205** | **2.96** |

## Class Distribution

![Class distribution](class_distribution.png)

| Class | Instances | Share |
| :--- | ---: | ---: |
| Small Civil Transport/Utility | 12,944 | 51.4% |
| Medium Civil Transport/Utility | 8,997 | 35.7% |
| Large Civil Transport/Utility | 2,417 | 9.6% |
| Military Transport/Utility/AWAC | 514 | 2.0% |
| Military Fighter/Interceptor/Attack | 296 | 1.2% |
| Military Trainer | 27 | 0.1% |
| Military Bomber | 10 | 0.0% |

## Bounding Box Geometry

- Median box area: **0.53%** of image area (mean 1.72%)
- Instances per image: mean **2.96**, median **2**, max **45**

## References

**Citation:**

```bibtex
@inproceedings{shermeyer2021rareplanes,
  title={RarePlanes: Synthetic Data Takes Flight},
  author={Shermeyer, Jacob and Hossler, Thomas and Van Etten, Adam and Hogan, Daniel and Lewis, Ryan and Kim, Daeil},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  pages={207--217},
  year={2021},
  doi={10.1109/WACV48630.2021.00025}
}
```

- Project website: <https://registry.opendata.aws/rareplanes/>

---

Regenerate this report with:

```bash
python -m detectionbench.scripts.dataset_stats --coco-dir <rareplanes_coco> --dataset rareplanes --output-dir docs/datasets/rareplanes
```
