# EE 513 Project 3: Self-Supervised Denoising of Repeated OCT B-Scans

EE513 PSU, Fall 2026. Andrei Perez. Track C, scientific and medical imaging.

A Noise2Noise U-Net for structural retinal OCT B-scans, trained only on pairs of repeated B-scans of the same location, compared with BM3D and non-local means tuned on a held-out subject, and checked for what it removes besides noise. Public data only; no images are in this repository.

## Data

| Set | What | Used for |
|---|---|---|
| Basel vitreous OCT ([Zenodo 22914426](https://zenodo.org/records/22914426), CC BY 4.0; Sarrocco et al., *Sci Rep* 2026) | Heidelberg Spectralis, 6 healthy subjects, 132 locations, 10 ART10 frames per location (each the device average of 10 B-scans), 768 x 496 | training (subjects 1-4, 99 locations), tuning (subject 5, 16), test (subject 6, 17) |
| Duke SD-OCT denoising ([Fang et al., *BOE* 2012](https://people.duke.edu/~sf59/Fang_BOE_2012.htm), academic use) | Bioptigen, 17 eyes, one raw B-scan and a registered average each | external test on another device |


## Results 

| Method | PSNR (dB) | SSIM | CNR |
|---|---|---|---|
| one ART10 frame | 25.52 ± 1.78 | 0.438 ± 0.079 | 6.71 ± 1.55 |
| non-local means | 30.10 ± 1.93 | 0.728 ± 0.080 | 8.82 ± 3.03 |
| BM3D, white noise | 30.41 ± 1.88 | 0.745 ± 0.070 | 8.79 ± 2.97 |
| BM3D, measured noise spectrum | 30.13 ± 2.14 | 0.722 ± 0.097 | 8.71 ± 2.92 |
| Noise2Noise U-Net | **30.86 ± 1.72** | **0.766 ± 0.054** | 8.78 ± 3.04 |
| reference (mean of 8) | | | 8.40 ± 2.43 |



**Hallucination check.** `report/figures/methods.png` shows full-resolution crops of the outer retina and the vitreous. BM3D at its tuned sigma flattens the outer retinal layers into smooth bands; the network keeps speckle-scale texture closer to the reference. No method adds a structure that the reference lacks in these crops; on Duke eye 1 the network keeps the outline of the retinal pigment epithelium elevations that BM3D blurs. These are visual checks, not measurements.

**External test, Duke (17 eyes, single Bioptigen frames).** Input 17.7 ± 0.4 dB; NLM 27.4 ± 1.8; BM3D 27.7 ± 2.0 (both tuned leave-one-eye-out on Duke itself); the Basel-trained network 26.2 ± 1.6 dB, SSIM 0.58 against 0.67. A single Bioptigen frame is far noisier than an ART10 frame, and the network was never shown noise at that level: it does not transfer across devices without retraining.


```bash
uv run --group learning python -m oct3.tool INPUT_DIR OUTPUT_DIR          
```

## Reproduce

From this folder, with the course environment run

```bash
uv sync --group learning
uv run --group learning python -m pytest -q                 # 8 tests
uv run --group learning python -m oct3.run_all              # everything, using results/n2n_best.pt
uv run --group learning python -m oct3.run_all --retrain    # train again first
uv run --group learning python -m oct3.export latency       
```

