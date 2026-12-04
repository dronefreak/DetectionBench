# MOBDrone: Dataset Statistics

## About

MOBDrone is a man-overboard benchmark of 126,170 frames from 66 drone video clips over the sea (10-60 m altitude), with about 180,000 boxes for people in the water, boats, surfboards, wood and life buoys.

Computed from the canonical COCO layout produced by `detectionbench-prepare-coco --dataset mobdrone`. See the adapter and Hydra config for how these splits are built.

## Split Summary

| Split | Images | Instances | Instances / Image |
| :--- | ---: | ---: | ---: |
| train | 75,202 | 79,323 | 1.05 |
| valid | 13,363 | 12,752 | 0.95 |
| test | 37,604 | 89,612 | 2.38 |
| **Total** | **126,169** | **181,687** | **1.44** |

## Class Distribution

![Class distribution](class_distribution.png)

| Class | Instances | Share |
| :--- | ---: | ---: |
| person | 113,407 | 62.4% |
| boat | 39,966 | 22.0% |
| wood | 15,980 | 8.8% |
| life_buoy | 10,401 | 5.7% |
| surfboard | 1,933 | 1.1% |

## Bounding Box Geometry

- Median box area: **0.09%** of image area (mean 0.33%)
- Instances per image: mean **1.44**, median **1**, max **15**

## References

**Citation:**

```bibtex
@inproceedings{cafarelli2022mobdrone,
  title={MOBDrone: A Drone Video Dataset for Man OverBoard Rescue},
  author={Cafarelli, Donato and Ciampi, Luca and Vadicamo, Lucia and Gennaro, Claudio and Berton, Andrea and Paterni, Marco and Benvenuti, Chiara and Passera, Mirko and Falchi, Fabrizio},
  booktitle={Image Analysis and Processing -- ICIAP 2022},
  pages={633--644},
  year={2022},
  publisher={Springer},
  doi={10.1007/978-3-031-06430-2_53}
}
```

- Project website: <https://doi.org/10.5281/zenodo.5996890>

---

Regenerate this report with:

```bash
python -m detectionbench.scripts.dataset_stats --coco-dir <mobdrone_coco> --dataset mobdrone --output-dir docs/datasets/mobdrone
```
