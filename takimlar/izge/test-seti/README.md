# Jury data

The fixed subset contains 278 standing and 222 lying crops. Each image is an 80 × 80 grayscale PNG. The class order in `siniflar.txt` is standing (`ayakta`), then lying (`yatiyor`).

Source: Nilmini Pusweli (2026), [Dataset for “A Computer Vision - based system for dairy cow behaviour monitoring in a barn environment”](https://doi.org/10.5281/zenodo.20426189), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The same license applies to these adapted images.

We split by session, removed duplicates, cropped the annotated boxes and converted them to grayscale. A fixed hash ordering with seed 17 selected 500 of 979 held-out crops before scoring. Labels come from the source dataset. This test measures crop classification only.
