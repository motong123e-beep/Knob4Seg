# Data

The repository does not redistribute any imagery or annotations. Obtain the
benchmarks from their official releases:

| Benchmark | Task | Source |
|---|---|---|
| LaSeRS | reasoning / comprehensive language-guided segmentation | earth-insights/LaSeRS |
| RRSIS-D | single-target explicit referring segmentation | RRSIS (Yuan et al., 2024) |
| EarthReason | implicit reasoning segmentation | earth-insights/EarthReason |

## Manifest format

One JSON object per line:

```json
{"id": "lasers_test_0001", "image": "images/0001.png", "instruction": "图中受灾最严重的那栋建筑", "mask": "masks/0001.png", "subset": "implicit"}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | no | unique sample id; defaults to line number |
| `image` | yes | path relative to `--data-root` |
| `instruction` | yes | user instruction in the benchmark language |
| `mask` | yes¹ | binary mask, same size as the image |
| `masks` | no | list of mask paths; use instead of `mask` for multi-target samples |
| `subset` | no | evaluation subset name, used by `--split` |

¹ Required unless `masks` is provided.

## Split statistics

| Benchmark | Train | Val | Test | Notes |
|---|---|---|---|---|
| LaSeRS | 18,098 images / 29,201 instructions | — | 1,070 images / 1,337 instructions / 1,806 targets | test split has 9 subsets |
| RRSIS-D | 12,181 | 1,740 | 3,481 | 800×800, 20 categories |
| EarthReason | 2,371 | 1,135 | 1,928 | images 123–7,617 px, 28 scene categories |

## Notes

- Masks are evaluated at the original image resolution; do not resize before
  computing IoU.
- For multi-target instructions, list every target mask under `masks`; the
  evaluator matches predictions and targets greedily by IoU before accumulation.
