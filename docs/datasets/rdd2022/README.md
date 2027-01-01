# RDD2022 Road Damage: Dataset Statistics

## About

RDD2022 is a multi-national street-level road-damage detection benchmark: 47,420 road images from six countries (Japan, India, Czech Republic, Norway, United States, China), captured with vehicle-mounted smartphones, dashboard cameras, and drones, annotated for pavement distress across four CRDDC2022 damage types. It's used to benchmark automatic road- condition assessment across diverse road types, imaging setups, and damage conventions.

Computed from the canonical COCO layout produced by `detectionbench-prepare-coco --dataset rdd2022`. See the adapter and Hydra config for how these splits are built.

## Split Summary

| Split | Images | Instances | Instances / Image |
| :--- | ---: | ---: | ---: |
| train | 26,869 | 38,741 | 1.44 |
| valid | 5,758 | 8,177 | 1.42 |
| test | 5,758 | 8,088 | 1.40 |
| **Total** | **38,385** | **55,006** | **1.43** |

## Class Distribution

![Class distribution](class_distribution.png)

| Class | Instances | Share |
| :--- | ---: | ---: |
| longitudinal_crack | 26,016 | 47.3% |
| transverse_crack | 11,830 | 21.5% |
| alligator_crack | 10,616 | 19.3% |
| pothole | 6,544 | 11.9% |

## Per-Source Breakdown

7 distinct sources across all splits.

![Per-source image counts](source_breakdown.png)

## Bounding Box Geometry

- Median box area: **1.43%** of image area (mean 4.23%)
- Instances per image: mean **1.43**, median **1**, max **44**

## References

**Citation:**

```bibtex
@article{arya2022rdd2022,
  title = {RDD2022: A multi-national image dataset for automatic Road Damage Detection},
  author = {Arya, Deeksha and Maeda, Hiroya and Ghosh, Sanjay Kumar and Toshniwal, Durga and Sekimoto, Yoshihide},
  journal = {arXiv preprint arXiv:2209.08538},
  year = {2022}
}
```

- Project website: <https://github.com/sekilab/RoadDamageDetector>

---

Regenerate this report with:

```bash
python -m detectionbench.scripts.dataset_stats --coco-dir <rdd2022_coco> --dataset rdd2022 --output-dir docs/datasets/rdd2022 --group-label source
```
