# mri_spectral_analysis

One conditioned U-Net translates images between acquisition settings: MRI field strength (0.1 T to 7 T,
MRIxFields 2026 Task 3, 3rd Place Award) and CT dose (1 to 14 mGy, CT4Harmonization phantom).
Radial spectra show which frequencies each translation recovers.

```bash
git clone --recurse-submodules https://github.com/denizberkin/mri_spectral_analysis.git
pip install -r requirements.txt        # torch from the CUDA index that matches your driver
cp .env.example .env                   # data paths
```

## Folders

| Folder | Contents |
|---|---|
| `experiment-pipeline/` | MRI training: config runner, Task 3 data, model, trainer (git submodule) |
| `mrixfields/` | MRI datasets, transforms, losses, `.env` handling |
| `ct/` | CT: DICOM export, slab split, U-Net, training, evaluation, Gaussian baseline, label swap |
| `spectra/` | Radial power and coherence (`core.py`), CT spectra (`ct.py`), MRI spectra (`mri.py`) |
| `configs/ct/` | CT runs: fixed target and any-to-any, four variants each, masked pretraining |
| `scripts/` | Command-line entry points (below) |
| `assets/` | Figures for this README |

## Model

![Conditioned U-Net](assets/architecture.png)

$$\hat{y} = x + R_\theta(X, c), \qquad c = E_{src}(s) + E_{tgt}(t) + p(z)$$

$$\tilde{h}_B = h_B + c, \qquad \tilde{h}_\ell = \bigl(1 + \gamma_\ell(c)\bigr) \odot h_\ell + \beta_\ell(c)$$

- Input $X$: in MRI, the source slice stacked with the three contrasts at the source field. In CT, the slice and its two axial neighbours.
- Labels $s$ and $t$: field and contrast in MRI (15 embedding rows), dose in CT (5 rows), with $d = 512$.
- Conditioning: $c$ is added at the bottleneck and, through FiLM, modulates every decoder block.
- Slice position $p(z)$ is used in MRI only; in CT, $p \equiv 0$.
- Zero initialisation: the residual head, the FiLM maps and the last layer of $p$ start at zero, so an untrained network returns $\hat{y} = x$.
- The "no conditioning" variant replaces both labels with a constant.

## Run

### MRI

Run from `experiment-pipeline/`. Checkpoints go to `experiment-pipeline/runs/<experiment>/artifacts/`.

```bash
python scripts/preprocess.py extract-slices --splits pro_train retro_train
cd experiment-pipeline
python -m eval_pipeline run configs/task3_retro_pretrain_big.toml --stages training   # masked pretraining + 25 epochs
python ../scripts/widen_input_channels.py --channels 4 \
    --checkpoint runs/task3_retro_pretrain_big/artifacts/task3_unet_finetune_25.pt \
    --output     runs/task3_retro_pretrain_big/artifacts/widened4_from_e25.pt
python -m eval_pipeline run configs/task3_mc_ssim_slice.toml --stages training        # 4-channel input, 8 epochs
python ../scripts/make_soup.py --out runs/task3_mc_ssim_slice/artifacts/avg_e6_e8.pt \
    --member runs/task3_mc_ssim_slice/artifacts/task3_unet_finetune_6.pt:1 \
    --member runs/task3_mc_ssim_slice/artifacts/task3_unet_finetune_7.pt:1 \
    --member runs/task3_mc_ssim_slice/artifacts/task3_unet_finetune_8.pt:1           # mean of epochs 6 to 8
cd ..
python scripts/make_task3_submission.py --tta \
    --checkpoint experiment-pipeline/runs/task3_mc_ssim_slice/artifacts/avg_e6_e8.pt
```

### CT

Set `CT4H_DATA`. Runs go to `runs/<config folder>_<config name>_s<seed>`.

```bash
python scripts/ct.py index  <dicom root>                     # series list
python scripts/ct.py export <dicom root>                     # FBP volumes, int16 HU, aligned to 14 mGy repeat 1
python scripts/ct.py pretrain configs/ct/pretrain.yaml --seed 0
python scripts/ct.py train configs/ct/any_to_any/film.yaml --seed 0
python scripts/ct.py gaussian any                            # Gaussian filter baseline
python scripts/ct.py evaluate runs/any_to_any_film_s0        # or: identity --task any
python scripts/ct.py floor                                   # single-repeat noise floor
python scripts/ct.py label-swap runs/any_to_any_film_s0
```

- Data: 12 scanners (F1 excluded), depth slabs below the phantom end: thorax and liver, train / val / test.
- Training: L1 + 0.1 (1 - SSIM), AdamW 2e-4, cosine over 30k steps, stopped at 6k, best validation checkpoint.
- Scores: repeat r against target repeat r, repeats 1 to 10. RMSE in HU, SSIM in the [-160, 240] HU window.

### Spectral analysis

```bash
python scripts/spectral.py ct runs/any_to_any_film_s0 runs/gaussian_any identity   # f_0.5 per model
python scripts/spectral.py ct-floor                                                # 14 mGy floor, noise power per dose
python scripts/spectral.py mri <prediction folder>                                 # MRI field-pair and prediction coherence
python scripts/spectral.py mri-slopes                                              # MRI alpha per volume and band
```

## Spectral measures

![Spectral measures on a synthetic pair](assets/spectra_explained.png)

- Power `P(f)`: mean Fourier power over a ring of radius f (cycles/mm), after mean removal and a Hann window.
- Slope `alpha`: fit of `P ~ f^-alpha` in the mid band (0.10 to 0.25 cycles/mm).
- Coherence `rho^2 = C^2 / (P_I P_J)`, with `C` the cross spectrum. 1 where two images share content, 0 where they do not.
- `f_0.5`: first frequency above 0.04 cycles/mm where `rho^2` falls below 0.5. Higher is better.

## Results

### Spectra

![MRI and CT spectra](assets/spectral_link.png)

- (a) 0.1 T rolls off faster. Median mid-band alpha (T2w, 40 scans per field): 5.30 at 0.1 T, 2.55 at 7 T.
- (b) T2w `f_0.5`: 0.066 to 0.078 for pairs with 0.1 T, 0.40 to 0.45 among 3, 5 and 7 T.
  The 0.1 to 7 T prediction raises it from 0.066 to 0.118.
- (c) Dots: where repeat noise reaches the 14 mGy signal. The crossing moves right as dose rises.
- (d) Input `f_0.5`: 0.132, 0.180, 0.214, 0.243 at 1, 3, 6, 10 mGy (mean 0.192); one 14 mGy repeat: 0.259.
  The Gaussian filter lowers RMSE by about 5 HU but leaves `f_0.5` at 0.192.

### Examples

![MRI and CT examples](assets/qualitative.png)

### MRI, Task 3 validation set

| Model | SSIM | nRMSE | LPIPS |
|---|---|---|---|
| *Ours, three seeds* | | | |
| No conditioning | 0.8846 ± 0.0008 | 0.3946 ± 0.0048 | 0.1213 ± 0.0015 |
| No pretraining | 0.9069 ± 0.0031 | 0.2530 ± 0.0127 | 0.0957 ± 0.0017 |
| Final | **0.9145 ± 0.0003** | **0.2347 ± 0.0014** | **0.0910 ± 0.0004** |
| *Compared methods, single runs* | | | |
| Source image | 0.8365 | 0.5216 | 0.1573 |
| Swin UNETR (3D) | 0.8582 | 0.2797 | 0.1452 |
| REFM | 0.8847 | 0.2639 | 0.1234 |
| Flow matching | 0.8867 | 0.2946 | 0.1110 |
| Ours, labels only | 0.8976 | 0.2412 | **0.0895** |
| Ours, submitted | **0.9137** | **0.2380** | 0.0909 |

Final and submitted: mean of epochs 6 to 8, four-flip test-time augmentation.

### MRI, Task 3 hidden test set (organisers)

| Method | SSIM | nRMSE | LPIPS |
|---|---|---|---|
| Conditional U-Net, cycle refinement | 0.94684 | 0.2253 | 0.0381 |
| Conditional LBM | 0.94439 | 0.2292 | 0.0453 |
| DINOv3-PE-DPT | 0.94259 | 0.2457 | 0.0613 |
| **Label-conditioned U-Net (ours)** | **0.94255** | **0.2480** | **0.0506** |
| FieldMorphUNet | 0.94202 | 0.2492 | 0.0398 |
| PSP-LDM | 0.94050 | 0.2367 | 0.0472 |
| Conditional flow matching | 0.93914 | 0.2445 | 0.0500 |

### CT, any-to-any (20 dose pairs, test slabs)

| Method | RMSE all | SSIM all | RMSE up (10) | RMSE to 14 | SSIM to 14 | f_0.5 |
|---|---|---|---|---|---|---|
| Source input | 31.42 | 0.741 | 31.42 | 26.57 | 0.767 | 0.192 |
| Gaussian filter | 28.14 | 0.755 | 25.51 | 21.77 | 0.796 | 0.192 |
| *Compared methods, three seeds* | | | | | | |
| RED-CNN | 23.06 ± 0.04 | 0.774 ± 0.000 | 17.57 ± 0.05 | 15.00 ± 0.04 | 0.834 ± 0.000 | 0.232 ± 0.001 |
| TransCT | 25.86 ± 0.26 | 0.755 ± 0.001 | 21.00 ± 0.33 | 18.62 ± 0.34 | 0.807 ± 0.001 | 0.191 ± 0.001 |
| DU-GAN | 26.81 ± 0.17 | 0.752 ± 0.003 | 22.76 ± 0.13 | 20.03 ± 0.19 | 0.790 ± 0.003 | 0.208 ± 0.006 |
| Noise2Noise U-Net | 23.04 ± 0.03 | 0.774 ± 0.002 | 17.57 ± 0.05 | 15.03 ± 0.04 | 0.834 ± 0.002 | **0.234 ± 0.006** |
| CoreDiff | 28.17 ± 3.14 | 0.741 ± 0.021 | 24.95 ± 4.44 | 21.76 ± 4.04 | 0.781 ± 0.030 | 0.182 ± 0.017 |
| REFM | 23.72 ± 0.25 | 0.771 ± 0.002 | 18.55 ± 0.41 | 15.87 ± 0.36 | 0.829 ± 0.002 | 0.226 ± 0.003 |
| *Ours, three seeds (`configs/ct/any_to_any/`)* | | | | | | |
| No conditioning | 23.11 ± 0.05 | 0.776 ± 0.003 | 17.55 ± 0.08 | 14.97 ± 0.08 | 0.834 ± 0.004 | 0.226 ± 0.007 |
| Dose labels, no FiLM | **22.92 ± 0.06** | **0.783 ± 0.001** | **17.21 ± 0.04** | **14.45 ± 0.05** | **0.840 ± 0.001** | 0.232 ± 0.004 |
| Dose labels and FiLM | 23.03 ± 0.05 | 0.779 ± 0.002 | 17.41 ± 0.08 | 14.62 ± 0.09 | 0.834 ± 0.002 | 0.219 ± 0.006 |
| FiLM and masked pretraining | 23.17 ± 0.02 | 0.777 ± 0.000 | 17.70 ± 0.02 | 14.92 ± 0.03 | 0.831 ± 0.001 | 0.212 ± 0.004 |
| Target repeat noise | 20.62 | | 14.13 | 11.33 | | 0.259 |

- RMSE in HU. Up: source dose below target. To 14: 1, 3, 6, 10 to 14 mGy.
- f_0.5 in cycles/mm, predictions to 14 mGy against the ten-repeat 14 mGy mean.
- Compared methods were trained with their own code, which is not in this repo.

### CT, fixed target (1, 3, 6, 10 to 14 mGy, test slabs)

| Method | RMSE liver | SSIM liver | RMSE thorax | SSIM thorax | f_0.5 |
|---|---|---|---|---|---|
| Low-dose input | 28.54 | 0.780 | 25.71 | 0.762 | 0.192 |
| Gaussian filter | 23.06 | 0.809 | 21.09 | 0.795 | 0.192 |
| *Compared methods, f_0.5 at seed 0* | | | | | |
| RED-CNN | 15.93 ± 0.28 | 0.844 ± 0.002 | 14.44 ± 0.29 | 0.827 ± 0.002 | 0.227 |
| TransCT | 21.39 ± 0.66 | 0.810 ± 0.004 | 17.12 ± 0.23 | 0.806 ± 0.002 | 0.189 |
| DU-GAN | 19.57 ± 0.08 | 0.823 ± 0.006 | 18.03 ± 0.28 | 0.805 ± 0.004 | 0.211 |
| Noise2Noise U-Net | 16.00 ± 0.05 | 0.844 ± 0.001 | 14.60 ± 0.06 | 0.829 ± 0.001 | **0.238** |
| CoreDiff | 19.88 ± 2.02 | 0.813 ± 0.016 | 18.08 ± 1.84 | 0.797 ± 0.016 | 0.213 |
| REFM | **15.56 ± 0.03** | 0.846 ± 0.001 | 14.07 ± 0.04 | 0.829 ± 0.001 | 0.232 |
| *Ours, three seeds (`configs/ct/fixed_target/`)* | | | | | |
| No conditioning | 15.78 ± 0.08 | **0.847 ± 0.001** | 14.13 ± 0.04 | 0.832 ± 0.001 | 0.231 ± 0.002 |
| Dose labels, no FiLM | 15.72 ± 0.10 | **0.847 ± 0.003** | **13.98 ± 0.03** | **0.834 ± 0.003** | 0.229 ± 0.006 |
| Dose labels and FiLM | 15.83 ± 0.07 | 0.844 ± 0.004 | 14.06 ± 0.02 | 0.832 ± 0.003 | 0.221 ± 0.008 |
| FiLM and masked pretraining | 16.36 ± 0.08 | 0.837 ± 0.002 | 14.37 ± 0.02 | 0.827 ± 0.002 | 0.209 ± 0.001 |
| 14 mGy repeat noise | 12.20 | | 10.95 | | 0.259 |

## Data

- MRI: MRIxFields 2026 challenge release (`DATA_DIR`).
- CT: TCIA CT4Harmonization-Multicentric, doi:10.7937/M0PB-BH69 (`CT4H_DATA`).
