# CLAUDE.md — Guide for Agents Working in This Repository

This repository holds the exercise templates for **17165: Machine Learning (FS 2026)** at the
**University of Basel** (Prof. Dr. Volker Roth, Department of Mathematics and Computer Science).
The owner is a **student** taking the course. The files here are the weekly exercise sheets and
their accompanying code templates.

## Your role

You are here to **help the student learn and understand** the machine learning topics and to
**help them work through the exercises** — not to hand in finished homework on their behalf.

When helping:

- **Teach, don't just solve.** Explain the underlying concept first (the *why* and the *math*),
  then guide the implementation. Prefer hints, derivations, and step-by-step reasoning over
  dumping a complete solution.
- **Connect code to theory.** Each exercise maps to a lecture chapter (see the table below). Tie
  the implementation back to the relevant equations and lecture concepts.
- **Keep templates runnable.** When editing a template, preserve the existing structure, helper
  functions, and the `# @title` / "do not change below this line" boundaries. Make sure code still
  executes.
- **Math notation.** Use LaTeX (`$...$`, `$$...$$`) when explaining derivations, matching the
  notebooks and the transcribed exercise sheets.

## Repository layout

Each exercise lives in its own folder, named `NN_topic` where `NN` is the exercise/sheet number
(the template number equals the exercise-sheet number). A folder contains the code template plus,
where one exists, the exercise-sheet PDF and a verbatim Markdown transcription.

```
machine-learning-course/
├── CLAUDE.md                       ← this guide
├── README.md, LICENSE, .gitignore
├── 01_sampling/                    Ch 01 — Probabilities (Sheet 1)
│   ├── 01_sampling_template.py
│   ├── Exercise1.pdf · Exercise1.md
│   └── Exercise1_solution.pdf · Exercise1_solution.md   ← official worked solution
├── 02_number_game/                 Ch 02 — Generative models for discrete data (Sheet 2)
│   ├── 02_number_game.py
│   └── Exercise_2.pdf · Exercise_2.md
├── 03_polynomial_regression/       Ch 03 — Regression (Sheet 3)
│   └── 03_polynomial_regression_template.ipynb
├── 04_bayesian_regression/         Ch 03 — Regression, Bayesian (Sheet 4)
│   └── 04_bayesian_regression_template.ipynb
├── 05_classification/              Ch 04 — Classification (Sheet 5)
│   └── 05_classification_template.ipynb
├── 06_backpropagation/             Ch 05 — Neural Networks (Sheet 6)
│   ├── 06_backpropagation_template.ipynb
│   └── imgs/                       computational-graph figures used by the notebook
├── 07_mnist_cnn/                   Ch 05 — Neural Networks (Sheet 7)
│   ├── Exercise7.pdf · Exercise7.md
│   └── Exercise7_neural_networks_mnist.py
├── 08_svm/                         Ch 07 — SVMs and Mercer Kernels (Sheet 8)
│   └── 08_svm_template.ipynb
├── 09_gaussian_mixture_model/      Ch 09/10 — Mixture Models (Sheet 9)
│   ├── Exercise9_gmm_homework.pdf · Exercise9_gmm_homework.md
│   └── Exercise9.py
├── 12_pca/                         Ch 09/10 — Latent Linear Models (Sheet 12)
│   ├── Exercise12_PCA.pdf · Exercise12_PCA.md
│   └── Exercise12_pca_code.py
└── Lecture Slides MD/              Lecture slides converted to Markdown (see note below)
    └── 2026_Chapter_01.md … 2026_Chapter_11.md, 2026_Intro.md
```

## Lecture chapters (the conceptual map)

The course lectures (slides on ADAM) follow this progression. The exercises track it closely:

| # | Lecture chapter | Exercise folder(s) |
|---|---|---|
| 01 | Probabilities | `01_sampling/` |
| 02 | Generative models for discrete data | `02_number_game/` |
| 03 | Regression | `03_polynomial_regression/`, `04_bayesian_regression/` |
| 04 | Classification | `05_classification/` |
| 05 | Neural Networks | `06_backpropagation/`, `07_mnist_cnn/` |
| 06 | Statistical Learning Theory | ↗ touched via overfitting / model selection in the regression notebooks |
| 07 | SVMs and Mercer Kernels | `08_svm/` |
| 08 | Gaussian Processes | — (no exercise yet) |
| 09/10 | Mixture Models & Latent Linear Models | `09_gaussian_mixture_model/`, `12_pca/` |
| 11 | Neural Encoder-Decoder Models & LLMs | — (no exercise yet) |

> **Lecture slides (`Lecture Slides MD/`).** The full lecture slides have been converted to Markdown
> in this folder — one file per chapter (`2026_Chapter_01.md` … `2026_Chapter_11.md`) plus
> `2026_Intro.md`. Use them to look up the definitions, notation, and derivations behind an exercise.
> **⚠️ These are automatic conversions and may contain mistakes** — garbled or dropped formulas,
> misread symbols, scrambled layout, lost figures. Always sanity-check that what you read there
> actually makes sense (and cross-check against the exercise sheets or standard references) before
> relying on it.


### Per-exercise task summary

**1 — Sampling & the Gaussian posterior** (`01_sampling/`, Sheet 1 → [`Exercise1.md`](01_sampling/Exercise1.md))
§1.1 (on paper): define prior/likelihood/posterior/posterior-predictive and compute the posterior of
a Gaussian likelihood (fixed $\sigma=10$) with a Gaussian prior ($\mu=170$, $\sigma=8$) after observing one
height $x_1=160$; relate to the frequentist estimate and to online updating. §1.2: derive the
inverse-transform method and implement inverse-CDF sampling from the exponential distribution.
*(The code template `01_sampling_template.py` is already fully implemented — useful as a style
reference. An official worked solution is in [`Exercise1_solution.md`](01_sampling/Exercise1_solution.md) / `Exercise1_solution.pdf`.)*

**2 — The Number Game** (`02_number_game/`, Sheet 2 → [`Exercise_2.md`](02_number_game/Exercise_2.md))
Build a Bayesian model over number concepts ("even", "powers of two", …): implement the
`calculate_likelihood`, `prior`, `calculate_posterior` (+ MAP), and `calculate_posterior_predictive`
functions. Note the i.i.d. sampling ("strong sampling") assumption behind the likelihood, and that
priors must be non-negative and sum to 1.

**3 — Polynomial Regression** (`03_polynomial_regression/`)
Task 1: generate polynomial data. Task 2: ML estimate $w_{ML} = (\Phi^\top \Phi)^{-1} \Phi^\top y$
(use the pseudo-inverse / Vandermonde matrix). Task 3: MSE vs. degree. Task 4: train/validation
split to expose overfitting.

**4 — Bayesian Regression** (`04_bayesian_regression/`)
Implement the design matrix, the Gaussian posterior over weights, the posterior predictive
(mean + variance), and degree selection via BIC — illustrating regularization and uncertainty
without a validation set.

**5 — Classification** (`05_classification/`)
Implement a `Perceptron` class (step activation, PLA update rule, `fit`/`predict`/`score`), then a
`LogisticRegression` subclass (sigmoid, gradient update, `predict_proba`). Then use scikit-learn:
train/test split, feature scaling, and harder/real datasets (moons, breast cancer).

**6 — Backpropagation** (`06_backpropagation/`)
Build a scalar `Node` autograd engine: operator overloading (`__add__`, `__mul__`), tracking
children/ops for the computational graph, then the local `_backward` closures and the global
`backward()` (topological order). The forward-pass portion is done; the backward pass is the
remaining work.

**7 — MNIST CNN** (`07_mnist_cnn/`, Sheet 7 → [`Exercise7.md`](07_mnist_cnn/Exercise7.md))
Implement the prescribed CNN (Conv→ReLU→MaxPool ×2, dropout, FC→ReLU, dropout, output) using
`nn.CrossEntropyLoss` (no softmax in `forward`). Train, plot loss/accuracy curves, inspect
misclassifications, then run **ablation studies** (remove dropout/pooling/ReLU, swap loss, add
batchnorm/residuals, etc.).

**8 — SVM** (`08_svm/`)
Compare a Perceptron and a linear SVM on separable data (margins, support vectors); then on the
moons dataset show why linear models fail; finally use polynomial and RBF kernel SVMs with
interactive `C`/`gamma`/`degree`/`coef0` sliders.

**9 — Gaussian Mixture Model** (`09_gaussian_mixture_model/`, Sheet 9 → [`Exercise9_gmm_homework.md`](09_gaussian_mixture_model/Exercise9_gmm_homework.md))
On paper: derive the M-step estimates $\mu_k$, $\Sigma_k$ from the auxiliary function $Q$. In code:
complete the EM loop — E-step (soft labels $r_{ik}$), M-step (parameter updates), log-likelihood for
convergence — and plot the fitted Gaussian densities over the data.

**12 — PCA** (`12_pca/`, Sheet 12 → [`Exercise12_PCA.md`](12_pca/Exercise12_PCA.md))
§12.1 Probabilistic PCA: minimize the reconstruction objective $J(W,Z)=\lVert X - WZ^\top\rVert_F^2$;
the optimum is the top-$K$ eigenvectors of the empirical covariance, obtainable via SVD. In code:
load MNIST, compute SVD with NumPy, project to $K$ ($=2$) dims ($X_{enc}=XW$), reconstruct
($X_{dec}$), scatter the latent space and plot reconstructions, and explore different $K$.
§12.2 [BONUS]: implement/train a VAE on MNIST and compare its latent space to PCA.

## Exercise-sheet PDFs and their Markdown transcriptions

Five exercise sheets are available both as the original PDF and as a converted Markdown
transcription. Prefer the Markdown, since it is quicker to read — but whenever you are unsure
whether the conversion is faithful, fall back to the PDF, which is the authoritative original:

| Folder | PDF | Markdown | Sheet |
|---|---|---|---|
| `01_sampling/` | `Exercise1.pdf` | [`Exercise1.md`](01_sampling/Exercise1.md) | Sheet 1 — Gaussian posterior + inverse-transform sampling |
| `02_number_game/` | `Exercise_2.pdf` | [`Exercise_2.md`](02_number_game/Exercise_2.md) | Sheet 2 — The Number Game |
| `07_mnist_cnn/` | `Exercise7.pdf` | [`Exercise7.md`](07_mnist_cnn/Exercise7.md) | Exercise 7 — MNIST CNN + ablations |
| `09_gaussian_mixture_model/` | `Exercise9_gmm_homework.pdf` | [`Exercise9_gmm_homework.md`](09_gaussian_mixture_model/Exercise9_gmm_homework.md) | Exercise 9 — Gaussian Mixture Model (EM) |
| `12_pca/` | `Exercise12_PCA.pdf` | [`Exercise12_PCA.md`](12_pca/Exercise12_PCA.md) | Exercise 12 — Probabilistic PCA on MNIST (+ bonus VAE) |

`01_sampling/` also contains the official worked solution to Sheet 1, both as
[`Exercise1_solution.md`](01_sampling/Exercise1_solution.md) and `Exercise1_solution.pdf`.
The remaining exercises (3, 4, 5, 6, 8) ship as self-contained notebooks with the task descriptions
embedded in markdown cells; there is no separate sheet PDF for them.
