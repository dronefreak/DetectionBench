# NOAA Arctic Seals 2019: Dataset Statistics

## About

NOAA Arctic Seals 2019 holds aerial survey images of sea ice off Kotzebue, Alaska, from four 2019 NOAA test flights, with about 14,000 boxes on ringed and bearded seals and their pups. This version uses the 4,113 colour images (6576x4384) that contain seals.

Computed from the canonical COCO layout produced by `detectionbench-prepare-coco --dataset noaaseals`. See the adapter and Hydra config for how these splits are built.

## Split Summary

| Split | Images | Instances | Instances / Image |
| :--- | ---: | ---: | ---: |
| train | 2,119 | 7,703 | 3.64 |
| valid | 742 | 2,811 | 3.79 |
| test | 1,252 | 3,797 | 3.03 |
| **Total** | **4,113** | **14,311** | **3.48** |

## Class Distribution

![Class distribution](class_distribution.png)

| Class | Instances | Share |
| :--- | ---: | ---: |
| ringed_seal | 11,382 | 79.5% |
| unknown_seal | 1,619 | 11.3% |
| bearded_seal | 692 | 4.8% |
| ringed_pup | 350 | 2.4% |
| unknown_pup | 261 | 1.8% |
| bearded_pup | 7 | 0.0% |

## Bounding Box Geometry

- Median box area: **0.01%** of image area (mean 0.01%)
- Instances per image: mean **3.48**, median **2**, max **54**

## References

**Citation:**

```bibtex
@misc{afsc2021arcticseals,
  title={A Dataset for Machine Learning Algorithm Development},
  author={{Alaska Fisheries Science Center}},
  year={2021},
  howpublished={\url{https://www.fisheries.noaa.gov/inport/item/63322}}
}
```

- Project website: <https://lila.science/datasets/noaa-arctic-seals-2019/>

---

Regenerate this report with:

```bash
python -m detectionbench.scripts.dataset_stats --coco-dir <noaaseals_coco> --dataset noaaseals --output-dir docs/datasets/noaaseals
```
