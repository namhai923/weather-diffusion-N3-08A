# Weather generators A, B, C (Kaggle dataset)

All three implementations as importable modules, for `notebooks/benchmark_abc.ipynb`.

| File | Implementation | Source in the repo |
|---|---|---|
| `weather_gen_a.py` | A: Canny + Depth ControlNet, physics after diffusion | copy of `backend/weather_gen.py` |
| `weather_gen_b.py` | B: CLIP scene lock, box-aware Canny, physics prior before diffusion | module form of `notebooks/bdd100k_weather_augmentation.ipynb` |
| `weather_gen_c.py` | C: Canny + Depth + Tile ControlNet, relight prior, detail restore | copy of `weather_gen.py` (repo root) |

Entry points:

```python
import weather_gen_a as A, weather_gen_b as B, weather_gen_c as C

A.generate(img, A.Weather(precipitation=60, wetness=70, cloudiness=80))          # -> (img, meta)
B.generate(img, {"timeofday": "daytime", "weather": "clear", "scene": "city street"},
           "daytime", "rainy", labels)                                            # -> (img, meta)
C.generate(img, C.Weather(precipitation=60, wetness=70, cloudiness=80,
                          source_timeofday="daytime"), protected_boxes=boxes)     # -> (img, meta)
```

After changing A or C in the repo, refresh the copies with `python scripts/sync_kaggle_dataset.py`.

Upload: Kaggle → Datasets → New Dataset → drop this folder's files, or with the Kaggle CLI
`kaggle datasets init -p kaggle_dataset` (edit the generated `dataset-metadata.json`), then
`kaggle datasets create -p kaggle_dataset`.

Extra packages on Kaggle: `onnxruntime` and `peft` (C). The benchmark notebook installs them.
