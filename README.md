# FeA-GW

MATLAB code for *Scalable Multi-View Feature Selection via Feature-Adaptive Gromov-Wasserstein Geometry*.

## Structure

```text
FeA-GW/
├── FeAGW.m            # Main FeA-GW solver
├── demo.m             # Single-run demo on MSRC-v1
├── run_benchmark.m    # Multi-dataset and multi-seed benchmark script
├── core/              # Core operators, anchor initialization, and block updates
├── utils/             # Dataset loader, preprocessing, K-means evaluation, ACC/NMI
├── datasets/          # MSRC-v1, ORL, COIL-20 (.mat files included; see note for large datasets)
└── baselines/         # Seven compared multi-view feature selection methods
```

## Environment

- MATLAB R2019a or later (`double` precision, `twister` RNG)
- Statistics and Machine Learning Toolbox (for `kmeans` and `zscore`)

## Quick Start

```matlab
% Run a single seed on MSRC-v1 (datasets/MSRC_V1_5views.mat is included)
demo

% Run multi-seed benchmarks across MSRC-v1, ORL, and COIL-20
run_benchmark
```

## Datasets and Protocol

`MSRC_V1_5views.mat`, `Coil20.mat`, and `ORL_mtv.mat` are included under `datasets/`. Because `Animal.mat` (186 MB), `ALOI3v.mat` (338 MB), and `FashionMNIST_MultiView_Cell.mat` (1.36 GB) exceed GitHub's 100 MB per-file limit, they are bundled in Release `v1.0` ([large_scale_datasets.zip](https://github.com/Zzhousx/FeA-GW/releases/download/v1.0/large_scale_datasets.zip)). Unzip the archive into `datasets/` before running large-scale benchmarks.

| Dataset | File | N | C | View Dimensions | Retained d | 15% K |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| MSRC-v1 | `MSRC_V1_5views.mat` | 210 | 7 | `1302, 48, 512, 256, 210` | 2,328 | 350 |
| ORL | `ORL_mtv.mat` | 400 | 40 | `4096, 3304, 6750` | 14,150 | 2,123 |
| COIL-20 | `Coil20.mat` | 1,440 | 20 | `944, 324, 512` | 1,780 | 267 |
| Animal | `Animal.mat` | 10,158 | 50 | `4096, 4096` | 8,179 | 1,227 |
| ALOI | `ALOI3v.mat` | 10,800 | 100 | `2048, 4096, 2048` | 8,186 | 1,228 |
| FashionMNIST | `FashionMNIST_MultiView_Cell.mat` | 70,000 | 10 | `784, 256, 6084, 2304, 59, 500` | 9,693 | 1,454 |

- **Data split**: Unsupervised transductive setting using all $N$ samples (no train/test split). Ground-truth labels are used only to compute ACC and NMI.
- **Preprocessing**: Constant columns (`std == 0`) are dropped per view; retained features are z-score standardized with divisor $N$ (`std(X, 1, 1)`). Inside FeA-GW, standardized views additionally undergo sample-wise $\ell_2$ normalization followed by column z-score standardization; downstream K-means evaluation is always performed on the original standardized features.
- **Feature ranking**: Coordinates from all views are pooled and sorted by $\sqrt{d_v\,\bar{b}^{(v)}}\,w_k^{(v)}$, where $\bar{b}^{(v)}$ is the mean of the top 15% landmark-explained variances $(b_k^{(v)})_+ = \max(1 - \frac{1}{N}\sum_{n,m} P_{nm}(x_{nk}^{(v)} - a_{mk}^{(v)})^2, 0)$ in view $v$, keeping the top $K = \lceil r \sum_v d_v \rceil$ coordinates.
- **Random seeds**: `opts.seed = []` by default in `demo.m` (uses MATLAB's current RNG stream); `run_benchmark.m` runs fixed seeds `0..19` on MSRC-v1, ORL, COIL-20, Animal, and ALOI (`0..4` on FashionMNIST for FeA-GW, `0..19` for AFRC and RGWD).
- **K-means evaluation**: MATLAB built-in `kmeans` (`Start='plus'`, `Replicates=20`, `MaxIter=300`, `EmptyAction='singleton'`), Hungarian optimal matching ACC, and arithmetic-mean NMI.

## Parameters and Baselines

Default FeA-GW parameters (defined in `core/default_params.m`): $M = 30$, $\lambda = 0.02$, $\gamma = 1.0$, $\rho = 1.0$, $\varepsilon = 0.005$, $\alpha = 1.0$, $\tau = 0.1$, $N_g = 5$, pair-averaged RMS GW scaling ($\mathrm{gw} = M / V_2$), $\sigma = 10^{-4}$, $\zeta = 0.5$, $\eta_0 = 1.0$, $\eta_{\max} = 10^3$, $\mathrm{tol} = 10^{-7}$, max 100 outer iterations (300 for convergence plots), initial joint $K$-means 50 iterations (10 on FashionMNIST).

Sensitivity grids: $M \in \{5, 10, 20, 30, 40, 60, 80, 100\}$, $\lambda \in \{0.001, 0.005, 0.01, 0.02, 0.05, 0.1\}$, $\gamma \in \{0.001, 0.01, 0.1, 1, 10\}$, feature rates $r \in \{0.05, 0.10, 0.15, 0.20, 0.25\}$.

Compared baselines under `baselines/` (each folder contains its own `main.m`):
- **FSDK** (Nie et al., IEEE TNNLS 2023): $\gamma = 100$, $p = 100$.
- **JMVFG** (Fang et al., Information Fusion 2023): regularization grid $\{10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 10^2\}$.
- **CAHR** (Song et al., Pattern Recognition 2024): regularization grid $\{10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 10^2\}$.
- **CE-UMFS** (Zhou et al., IEEE TMM 2024): trade-off grid $\{10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 10^2\}$.
- **UKMFS** (Hu et al., IEEE TNNLS 2025): default kernel and regularization settings from the authors' code.
- **AFRC** (Liu et al., AAAI 2025): $\lambda = 1$, $\gamma = 1$, anchor ratio $0.04$ per view, relative tolerance $0.01$.
- **RGWD** (Cao et al., 2025): `[0,1]` scaling, $\sigma = 1$, $\varepsilon = 0.1$, 70%/20% sample split, 500/100 random subsets.
