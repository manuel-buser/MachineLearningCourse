---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 11 — Neural Encoder-Decoder Models
slides: 72
topics:
  - Non-linear latent variable models and the ELBO
  - Variational autoencoders (VAE), reparameterization trick, β-VAE
  - Deep Information Bottleneck (two-view setting)
  - Sequence-to-sequence models with RNN encoders/decoders
  - Attention mechanism (general formulation, KRR analogy)
  - Self-attention, masked attention, multi-head attention
  - Transformer architecture (encoder, decoder, positional encoding)
  - Reasoning in LLMs and chain-of-thought
  - RLHF (SFT, reward model, PPO)
  - LLM evaluation: Turing test, Reversal Curse, ClockBench, productivity studies
references:
  - K. Murphy, *Probabilistic Machine Learning, Advanced Topics*, MIT Press, 2023 (and its supplement)
  - Jay Alammar, *The Illustrated Transformer*, <https://jalammar.github.io/illustrated-transformer/>
  - Berchuck, Mukherjee & Medeiros, *Estimating Rates of Progression and Predicting Future Visual Fields in Glaucoma Using a Deep Variational Autoencoder*, Sci Rep 9, 18113 (2019). <https://doi.org/10.1038/s41598-019-54653-6>
  - Keller et al., *Learning Extremal Representations with Deep Archetypal Analysis*, 2020
  - Gomez-Bombarelli et al., *ACS Cent Sci*, 2018
  - Louis Tiago, *A Tutorial on Variational Autoencoders with a Concise Keras Implementation*
  - C. Joshi, *Transformers are Graph Neural Networks*, Tech. rep. 2020
  - Ouyang et al., *InstructGPT*, <https://arxiv.org/abs/2203.02155>
  - Berglund et al., *The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A"*, 2023
  - Sebastian Raschka, *The State of LLM Reasoning Model Training*, <https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training>
  - Alek Safar (Oleg Chichigin), *ClockBench: Visual Time Benchmark Where Humans Beat the Clock, LLMs Don't*, 2025
  - Niederhoffer, Kellerman, Lee, Liebscher, Rapuano, Hancock, *AI-Generated "Workslop" Is Destroying Productivity*, Harvard Business Review, Sep. 2025
  - Hersh & Hollis, *Results and implications for generative AI in a large introductory biomedical and health informatics course*, npj Digital Medicine 7:247 (2024)
  - A. Turing, *Computing Machinery and Intelligence*, Mind, 1950
---

## Slide 1: Title

Machine Learning — Volker Roth, Department of Mathematics & Computer Science, University of Basel.

## Slide 2: Chapter 11 — Neural Encoder-Decoder Models

*[Figure: high-level encoder-decoder transformer architecture (Murphy 2023, Fig. 16.1 supplement; Alammar's "Illustrated Transformer"). Two stacked blocks side by side. Left block "ENCODER" contains, bottom-to-top, **Self-Attention** then **Feed Forward**. Right block "DECODER" contains, bottom-to-top, **Self-Attention**, **Encoder-Decoder Attention**, **Feed Forward**. An arrow from the top of the encoder feeds into the encoder-decoder attention layer of the decoder. Takeaway: the decoder consumes its own previous outputs through self-attention, and additionally cross-attends to the encoder's output representations.]*

## Slide 3: Non-linear latent variable models

Latent variable $\boldsymbol{z}$ → Gaussian likelihood with **nonlinearly transformed mean** $\boldsymbol{\mu} = f(\boldsymbol{z}, \boldsymbol{\phi})$.

**Prior and likelihood:**

$$
\begin{aligned}
p(\boldsymbol{z}) &= \mathcal{N}(\mathbf{0}, \boldsymbol{I}) \\
p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi}) &= \mathcal{N}(f(\boldsymbol{z}, \boldsymbol{\phi}), \sigma^2 \boldsymbol{I}).
\end{aligned}
$$

*[Figure: plate notation graphical model. A plate of size $n$ contains latent node $\boldsymbol{z}_i$ with an arrow to observed node $\boldsymbol{x}_i$. Outside the plate, a parameter node $\boldsymbol{\phi}$ also has an arrow into $\boldsymbol{x}_i$.]*

- Given observed $\boldsymbol{x}$, we want to understand what possible values of the hidden variable $\boldsymbol{z}$ were responsible for it:

$$
p(\boldsymbol{z}\mid\boldsymbol{x}) = \frac{p(\boldsymbol{x}\mid\boldsymbol{z}) p(\boldsymbol{z})}{p(\boldsymbol{x})}.
$$

- No closed-form expression available. Cannot evaluate the denominator $p(\boldsymbol{x})$, and so we can't even compute the numerical value of the posterior for a given pair $\boldsymbol{z}$ and $\boldsymbol{x}$.

## Slide 4: Sampling

*[Figure: same plate diagram as Slide 3 — used here to anchor the sampling procedure on the same generative model.]*

- ...but it is easy to generate a new sample $\boldsymbol{x}^*$ using **sampling**:
  - Draw $\boldsymbol{z}^*$ from the prior $p(\boldsymbol{z})$, pass this through $f(\boldsymbol{z}^*, \boldsymbol{\phi})$ → mean of likelihood $p(\boldsymbol{x}^*\mid\boldsymbol{z}^*)$,
  - then draw $\boldsymbol{x}^*$ from this distribution.
- Prior and likelihood are normal distributions → sampling is easy.

## Slide 5: Evaluating marginal likelihood (evidence)

$$
\begin{aligned}
p(\boldsymbol{x}\mid\boldsymbol{\phi}) &= \int p(\boldsymbol{x}, \boldsymbol{z}\mid\boldsymbol{\phi})\, d\boldsymbol{z} \\
&= \int p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi}) p(\boldsymbol{z})\, d\boldsymbol{z} \\
&= \int \mathcal{N}(f[\boldsymbol{z}, \boldsymbol{\phi}], \sigma^2 \boldsymbol{I}) \cdot \mathcal{N}(\mathbf{0}, \boldsymbol{I})\, d\boldsymbol{z}.
\end{aligned}
$$

No closed form for this integral → lower bound (Jensen's inequality):

$$
\begin{aligned}
\log p(\boldsymbol{x}\mid\boldsymbol{\phi}) &= \log \int p(\boldsymbol{x}, \boldsymbol{z}\mid\boldsymbol{\phi})\, d\boldsymbol{z} \\
&= \log \int q(\boldsymbol{z}) \frac{p(\boldsymbol{x}, \boldsymbol{z}\mid\boldsymbol{\phi})}{q(\boldsymbol{z})}\, d\boldsymbol{z} \\
&\geq \int q(\boldsymbol{z}) \log\!\left[\frac{p(\boldsymbol{x}, \boldsymbol{z}\mid\boldsymbol{\phi})}{q(\boldsymbol{z})}\right] d\boldsymbol{z},
\end{aligned}
$$

Known as the **evidence lower bound (ELBO)**, because $p(\boldsymbol{x}\mid\boldsymbol{\phi})$ is the *evidence* (= marginal likelihood) in the context of Bayes' rule.

## Slide 6: ELBO

In practice, the distribution $q(\boldsymbol{z})$ will have some parameters $\boldsymbol{\theta}$:

$$
\operatorname{ELBO}[\boldsymbol{\theta}, \boldsymbol{\phi}] = \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log\!\left[\frac{p(\boldsymbol{x}, \boldsymbol{z}\mid\boldsymbol{\phi})}{q(\boldsymbol{z}\mid\boldsymbol{\theta})}\right] d\boldsymbol{z}.
$$

- To learn the non-linear latent variable model, we'll maximize this quantity as a function of both $\boldsymbol{\phi}$ and $\boldsymbol{\theta}$.
- We will see: the maximum is obtained (theoretically) if the variational distribution is the true posterior, $q(\boldsymbol{z}\mid\boldsymbol{\theta}) = p(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\phi})$.
- In practice, we maximize ELBO over some tractable family of distributions $q(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\theta})$ to obtain an approximation of the intractable posterior.
- The neural architecture that computes this is the **variational autoencoder**.

## Slide 7: Tightness of ELBO

$$
\begin{aligned}
\operatorname{ELBO}[\boldsymbol{\theta}, \boldsymbol{\phi}]
&= \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log\!\left[\frac{p(\boldsymbol{x}, \boldsymbol{z}\mid\boldsymbol{\phi})}{q(\boldsymbol{z}\mid\boldsymbol{\theta})}\right] d\boldsymbol{z} \\
&= \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log\!\left[\frac{p(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\phi}) p(\boldsymbol{x}\mid\boldsymbol{\phi})}{q(\boldsymbol{z}\mid\boldsymbol{\theta})}\right] d\boldsymbol{z} \\
&= \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log p(\boldsymbol{x}\mid\boldsymbol{\phi})\, d\boldsymbol{z}
+ \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log\!\left[\frac{p(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\phi})}{q(\boldsymbol{z}\mid\boldsymbol{\theta})}\right] d\boldsymbol{z} \\
&= \log p(\boldsymbol{x}\mid\boldsymbol{\phi}) + \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log\!\left[\frac{p(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\phi})}{q(\boldsymbol{z}\mid\boldsymbol{\theta})}\right] d\boldsymbol{z} \\
&= \log p(\boldsymbol{x}\mid\boldsymbol{\phi}) - D_{\mathrm{KL}}\!\left[q(\boldsymbol{z}\mid\boldsymbol{\theta}) \,\Vert\, p(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\phi})\right].
\end{aligned}
$$

- ELBO is the log marginal likelihood minus $D_{\mathrm{KL}}\!\left[q(\boldsymbol{z}\mid\boldsymbol{\theta}) \,\Vert\, p(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\phi})\right]$.
- $D_{\mathrm{KL}}$ zero when $q(\boldsymbol{z}\mid\boldsymbol{\theta}) = p(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\phi})$ → ELBO $= \log p(\boldsymbol{x}\mid\boldsymbol{\phi})$.

## Slide 8: ELBO as reconstruction loss minus KL to prior

$$
\begin{aligned}
\operatorname{ELBO}[\boldsymbol{\theta}, \boldsymbol{\phi}]
&= \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log\!\left[\frac{p(\boldsymbol{x}, \boldsymbol{z}\mid\boldsymbol{\phi})}{q(\boldsymbol{z}\mid\boldsymbol{\theta})}\right] d\boldsymbol{z} \\
&= \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log\!\left[\frac{p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi}) p(\boldsymbol{z})}{q(\boldsymbol{z}\mid\boldsymbol{\theta})}\right] d\boldsymbol{z} \\
&= \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi})\, d\boldsymbol{z}
+ \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log\!\left[\frac{p(\boldsymbol{z})}{q(\boldsymbol{z}\mid\boldsymbol{\theta})}\right] d\boldsymbol{z} \\
&= \int q(\boldsymbol{z}\mid\boldsymbol{\theta}) \log p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi})\, d\boldsymbol{z}
- D_{\mathrm{KL}}\!\left[q(\boldsymbol{z}\mid\boldsymbol{\theta}),\, p(\boldsymbol{z})\right].
\end{aligned}
$$

- First term measures the average agreement $p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi})$ of the hidden variable and the data (**reconstruction loss**).
- Second one measures the degree to which the auxiliary distribution $q(\boldsymbol{z}, \boldsymbol{\theta})$ matches the prior.

## Slide 9: The variational approximation

- ELBO is tight when we choose $q(\boldsymbol{z}\mid\boldsymbol{\theta}) = p(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\phi})$.
- Intractable → variational approximation: choose simple parametric form for $q(\boldsymbol{z}\mid\boldsymbol{\theta})$, use it as an approximation to the true posterior.
- Choose a normal distribution with parameters $\boldsymbol{\mu}$ and $\boldsymbol{\Sigma} = \sigma^2 \boldsymbol{I}$.
- Optimization → find normal distribution closest to true posterior $p(\boldsymbol{z}\mid\boldsymbol{x})$. Corresponds to minimizing the KL divergence.
- True posterior $p(\boldsymbol{z}\mid\boldsymbol{x})$ depends on $\boldsymbol{x}$ → variational approximation should also depend on $\boldsymbol{x}$:

$$
q(\boldsymbol{z}\mid\boldsymbol{\theta}, \boldsymbol{x}) = \mathcal{N}(g_{\boldsymbol{\mu}}[\boldsymbol{x}\mid\boldsymbol{\theta}],\, g_{\sigma^2}[\boldsymbol{x}\mid\boldsymbol{\theta}]),
$$

where $g[\boldsymbol{x}, \boldsymbol{\theta}]$ is a neural network with parameters $\boldsymbol{\theta}$.

## Slide 10: The variational autoencoder

Recall:

$$
\operatorname{ELBO}[\boldsymbol{\theta}, \boldsymbol{\phi}] = \int q(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\theta}) \log p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi})\, d\boldsymbol{z} - D_{\mathrm{KL}}\!\left[q(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\theta}),\, p(\boldsymbol{z})\right].
$$

Involves an intractable integral, but it is an expectation → approximate with samples:

$$
\mathbb{E}_{q(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\theta})}\!\left[\log p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi})\right] \approx \frac{1}{N} \sum_{n=1}^{N} \log p(\boldsymbol{x}\mid\boldsymbol{z}_n^*, \boldsymbol{\phi})
$$

where $\boldsymbol{z}_n^*$ is the $n$-th sample from $q(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\theta})$. Limit: use a single sample:

$$
\operatorname{ELBO}[\boldsymbol{\theta}, \boldsymbol{\phi}] \approx \log p(\boldsymbol{x}\mid\boldsymbol{z}^*, \boldsymbol{\phi}) - D_{\mathrm{KL}}\!\left[q(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\theta}),\, p(\boldsymbol{z})\right].
$$

The second term is just the KL divergence between two Gaussians and is available in closed form.

## Slide 11: The reparameterization trick

Recall: want to sample from

$$
q(\boldsymbol{z}\mid\boldsymbol{\theta}, \boldsymbol{x}) = \mathcal{N}(g_{\boldsymbol{\mu}}[\boldsymbol{x}\mid\boldsymbol{\theta}],\, g_{\sigma^2}[\boldsymbol{x}\mid\boldsymbol{\theta}]).
$$

To let PyTorch / TensorFlow perform automatic differentiation via backpropagation, we must avoid the sampling step.

Simple solution: draw a sample $\boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{I})$ and use

$$
\boldsymbol{z}^* = g_{\boldsymbol{\mu}} + g_{\sigma^2}^{1/2} \, \boldsymbol{\xi}.
$$

Now "the gradient can flow through the network".

**Encoder network:**

*[Figure: feedforward encoder network. Input nodes $x_1, x_2$ on the left, fully connected to two hidden layers of blue nodes, then to two output mean nodes $\mu_1^z, \mu_2^z$ (green). Each $\mu_i^z$ is summed with an external noise input $\boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{I})$ (the reparameterization "+" gates) to produce latents $z_1, z_2$. The crucial property: the stochasticity sits outside the differentiable path, so gradients can flow from $z$ back through $\mu$ into the network weights.]*

## Slide 12: VAE

- Finally, minimize negative expectation of ELBO over $p(\boldsymbol{x})$:

$$
\min_{\boldsymbol{\phi}, \boldsymbol{\theta}} -\mathbb{E}_{p(\boldsymbol{x})} \mathbb{E}_{q(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\theta})}\!\left[\log p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi})\right] + \mathbb{E}_{p(\boldsymbol{x})} D_{\mathrm{KL}}\!\left[q(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\theta}),\, p(\boldsymbol{z})\right].
$$

- The first term is approximated as

$$
\mathbb{E}_{p(\boldsymbol{x})} \mathbb{E}_{q(\boldsymbol{z}\mid\boldsymbol{x}, \boldsymbol{\theta})}\!\left[\log p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi})\right] \approx \frac{1}{n} \sum_{i=1}^{n} \log p(\boldsymbol{x}_i\mid\boldsymbol{z}_i^*, \boldsymbol{\phi}).
$$

We assume $p(\boldsymbol{x}_i\mid\boldsymbol{z}_i^*, \boldsymbol{\phi}) = \mathcal{N}(f_{\boldsymbol{\phi}}(\boldsymbol{z}_i^*), \sigma^2)$, where $f$ is implemented via a neural net → **Decoder network**.

*[Figure: full VAE architecture with encoder (slide 11) on the left, mirrored by a decoder on the right. From latents $z_1, z_2$, a decoder MLP produces reconstructed means $\mu_1^x, \mu_2^x$ which are compared to the inputs $x_1, x_2$ via least-squares losses $L$ at each output. Visual emphasis on the symmetric "hourglass" shape: high-dim input → low-dim latent → high-dim reconstruction.]*

## Slide 13: Further variations (β-VAE)

- For maximizing ELBO, we jointly optimize over the parameters of encoder and decoder network.
- When adjusting the decoder, we also change the "true" posterior that we are going to approximate!
- So approximation quality should not be our only goal... need a "tuning knob" for steering the model into a desired direction.
- Solution: introduce parameter $\beta > 0$ that controls the relative importance of the two loss terms:

$$
\min_{\boldsymbol{\theta}, \boldsymbol{\phi}} \frac{1}{n} \sum_{i=1}^{n} D_{\mathrm{KL}}\!\left[q(\boldsymbol{z}\mid\boldsymbol{x}_i, \boldsymbol{\theta}),\, p(\boldsymbol{z})\right] - \beta \frac{1}{n} \sum_{i=1}^{n} \log p(\boldsymbol{x}_i\mid\boldsymbol{z}_i^*, \boldsymbol{\phi}).
$$

## Slide 14: Applications — MNIST example

*[Figure: two-panel MNIST VAE visualization. Left: a $14 \times 14$ grid of decoded digit images sweeping latent coordinates $(z_1, z_2)$ over $[-2.33, 2.33]$ on each axis; the grid shows continuous morphing from 7s in the top-left, through 9s and 3s, to 0s in the top-right and 6s along the right edge, with 1s along the bottom. Right: scatter plot of encoded MNIST test points in the $(z_1, z_2)$ latent plane, colored by digit class 0–9 (viridis colormap), showing class-conditional clusters but with substantial overlap. Takeaway: a 2-D Gaussian latent space already separates MNIST classes well enough to give recognizable, smoothly interpolating decodings.]*

Taken from Louis Tiago: *A Tutorial on Variational Autoencoders with a Concise Keras Implementation*.

## Slide 15: Applications — Medical example

*[Figure: panel A shows a glaucoma visual-field heatmap encoded by a VAE into latent features (Nasal step, Superior arcuate, Temporal wedge, ...) and decoded back to a reconstructed visual field. Panel B shows the convolutional encoder–decoder architecture with successive feature-map sizes (12×12×1 → 5×5×32 → 2×2×64 → 256×1 → L×1 → 256×1 → 3×3×32 → 6×6×64 → 12×12×32 → 12×12×1). Right side shows four scatter plots of the 2-D latent space colored by Disease, Age, MD (mean deviation), and PSD (pattern standard deviation) — latent dimensions track clinical severity.]*

Berchuck, Mukherjee & Medeiros, *Estimating Rates of Progression and Predicting Future Visual Fields in Glaucoma Using a Deep Variational Autoencoder*, Sci Rep 9, 18113 (2019). <https://doi.org/10.1038/s41598-019-54653-6>

## Slide 16: Multiple Views — Deep Information Bottleneck

- Consider paired samples from different views.
- What is the dependency structure between the views?
- Nonlinear model: dependency detected by **deep IB**.

*[Figure: rendered image of a translucent cylinder casting two distinct shaded shadows on adjacent surfaces — a square shadow on a blue wall, an oval shadow on a yellow wall. Illustrates the two-view setup: same underlying object, two paired observations.]*

## Slide 17: Two-view version — The deep information bottleneck

- So far we argued that since the true posterior $p(\boldsymbol{z}\mid\boldsymbol{x})$ depends on $\boldsymbol{x}$, the variational approximation should also depend on $\boldsymbol{x}$.
- Restricted setting: explain posterior **only by external variable** $\tilde{\boldsymbol{x}}$:

$$
\begin{aligned}
q &= q(\boldsymbol{z}\mid\boldsymbol{\theta}, \tilde{\boldsymbol{x}}). \\
\operatorname{ELBO}[\boldsymbol{\theta}, \boldsymbol{\phi}] &= \int q(\boldsymbol{z}\mid\tilde{\boldsymbol{x}}, \boldsymbol{\theta}) \log p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi})\, d\boldsymbol{z} - D_{\mathrm{KL}}\!\left[q(\boldsymbol{z}\mid\tilde{\boldsymbol{x}}, \boldsymbol{\theta}),\, p(\boldsymbol{z})\right] \\
&= \mathbb{E}_{q(\boldsymbol{z}\mid\tilde{\boldsymbol{x}}, \boldsymbol{\theta})} \log p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi}) - D_{\mathrm{KL}}\!\left[q(\boldsymbol{z}\mid\tilde{\boldsymbol{x}}, \boldsymbol{\theta}),\, p(\boldsymbol{z})\right].
\end{aligned}
$$

- Connection to IB:
  - Assume (or define) $q(\boldsymbol{z}\mid\tilde{\boldsymbol{x}}, \boldsymbol{\theta}) := p(\boldsymbol{z}\mid\tilde{\boldsymbol{x}}, \boldsymbol{\theta})$.
  - Take expectation w.r.t. joint data distribution $p(\tilde{\boldsymbol{x}}, \boldsymbol{x})$:

$$
\mathbb{E}_{p(\tilde{\boldsymbol{x}}, \boldsymbol{x})} \mathbb{E}_{p(\boldsymbol{z}\mid\tilde{\boldsymbol{x}}, \boldsymbol{\theta})} \log p(\boldsymbol{x}\mid\boldsymbol{z}, \boldsymbol{\phi}) - \mathbb{E}_{p(\tilde{\boldsymbol{x}})} D_{\mathrm{KL}}\!\left[p(\boldsymbol{z}\mid\tilde{\boldsymbol{x}}, \boldsymbol{\theta}),\, p(\boldsymbol{z})\right].
$$

  - First term $\leq \mathcal{I}_{\boldsymbol{\theta}, \boldsymbol{\phi}}(\boldsymbol{z}; \boldsymbol{x}) + \text{const}$. Second term $= \mathcal{I}_{\boldsymbol{\theta}}(\tilde{\boldsymbol{x}}; \boldsymbol{z})$.
- This defines the **deep information bottleneck** (with weight $\beta$):

$$
\min_{\boldsymbol{\phi}, \boldsymbol{\theta}} \mathcal{I}_{\boldsymbol{\theta}}(\tilde{\boldsymbol{x}}; \boldsymbol{z}) - \beta \mathcal{I}_{\boldsymbol{\theta}, \boldsymbol{\phi}}^{\text{low}}(\boldsymbol{z}; \boldsymbol{x}), \quad \text{where } \mathcal{I}^{\text{low}} \text{ is a lower bound of } \mathcal{I}.
$$

## Slide 18: Applications — Face images

*[Figure: deep archetypal analysis on the JAFFE face dataset. Left panel: a triangular tiling of grayscale face images filling a 2-D simplex, with three corner archetypes labeled — Archetype 1 HAPPINESS (green, bottom-left), Archetype 2 ANGER (red, right), Archetype 3 SURPRISE (blue, top). Three example faces from each corner are shown enlarged. Right panel (encoder–decoder architecture): input face image → Encoder NN → outputs $(\sigma^2, A, B)$, with $\boldsymbol{\mu} = A\boldsymbol{Z}^{\text{fixed}}$ (mean inside the simplex) and $\boldsymbol{Z}^{\text{pred}} = B\boldsymbol{\mu}$ (decoded archetypal coordinates). Sample latent code $t \sim \mathcal{N}(\boldsymbol{\mu}, \sigma^2)$ → Decoder NN → reconstructed face plus side-information (HAP, SAD, SUR scores).]*

Keller et al. 2020: *Learning Extremal Representations with Deep Archetypal Analysis*.

## Slide 19: Applications — Face images (cont'd)

*[Figure: same triangular face mosaic on the left as Slide 18. Right panel replaces the architecture diagram with a scatter plot of JAFFE samples in the inferred 2-D latent simplex. Three archetype corners (×) anchor the triangle. Sample classes are colored: happiness (green ▲), sadness (pink), surprise (cyan ◆), anger (red ●), disgust (purple ●). Surprise clusters at the top-left vertex, anger near the top-right, happiness at the bottom vertex, with sadness/disgust spread inside the simplex.]*

Keller et al. 2020: *Learning Extremal Representations with Deep Archetypal Analysis*.

## Slide 20: Applications — Deep Chemical Variational Autoencoders

*[Figure: two-panel chemical VAE. Panel (a): SMILES input ("c1ccccc1" — benzene) → Encoder NN → 2-D continuous molecular representation (latent space, colored regions per molecular family) → property-prediction MLP outputting $f(z)$, parallel to → Decoder NN → SMILES output. Panel (b): 3-D rendering of property surface $f(z)$ over the latent space, with arrows tracing a path of molecules (Mol 1 through Mol 6) climbing the property landscape. Bottom plane shows the most-probable decoding regions $\arg\max p(*\mid z)$. Takeaway: continuous latent space enables gradient-based optimization of molecular properties.]*

(Gomez-Bombarelli et al., *ACS Cent Sci*, 2018)

## Slide 21: Neural Encoder/Decoder Models for Machine Translation

*[Figure: word-alignment example for the French sentence "il m' a entarté" → English "he hit me with a pie". Lines connect source and target words: il→he (blue, monotone), m'→me (blue, crossing), a→(skipped), entarté→{hit, with, a, pie} (red, fan-out, labeled "no single-word equivalent in English"). To the right: a photograph of a person taking a cream pie to the face. Below: architecture sketch — Encoder RNN reads $x_1\!=\!\text{il}, x_2\!=\!\text{m'}, x_3\!=\!\text{a}, x_4\!=\!\text{entarté}$, producing a "Summary of input sequence" (final hidden state, highlighted box). Decoder RNN consumes "<START>" and the shifted target, producing the target sequence "he hit me with a pie <END>". Takeaway: many-to-many alignment via a fixed-size summary vector.]*

## Slide 22: Neural Machine Translation (NMT)

- The sequence-to-sequence model is an example of a **Conditional Language Model**:
  - **Language Model** because the decoder is predicting the next word of the target sentence $\boldsymbol{y} = \{y_1, y_2, \ldots, y_T\}$.
  - **Conditional** because its predictions are also conditioned on the source sentence $\boldsymbol{x}$.
- NMT directly calculates

$$
P(\boldsymbol{y}\mid\boldsymbol{x}) = P(y_1\mid\boldsymbol{x}) \cdot P(y_2\mid y_1, \boldsymbol{x}) \cdots P(y_T\mid y_{1:(T-1)}, \boldsymbol{x}).
$$

  One term is the probability of the next target word, given all target words so far and the input sequence.
- How to train an NMT system? Get a **big parallel corpus** containing input/target sequence pairs!
- Seq2seq is optimized as a **single system**. Backpropagation operates **end-to-end**.

## Slide 23: Sequence-to-sequence — Training

*[Figure: training-time seq2seq diagram. Encoder RNN consumes input $x_1\!=\!\text{il}, \ldots, x_4\!=\!\text{entarté}$ (blue boxes, left). Hidden state passes into Decoder RNN (green boxes, right) which is fed the *gold* target sequence shifted right ("<START>, he, hit, me, with, a, pie") and produces predictions $\hat{y}_1, \ldots, \hat{y}_7$. The gold target ("he, hit, me, with, a, pie, <END>") sits above each decoder step, with per-step losses $L_1, \ldots, L_7$ shown as red arrows comparing $\hat{y}_t$ to $y_t$. Total loss $L = \frac{1}{T}(L_1 + L_2 + \cdots + L_T)$. Takeaway: **teacher forcing** — at training the decoder always sees the correct previous token.]*

## Slide 24: Sequence-to-sequence — Test time behavior

*[Figure: same architecture as Slide 23, but at test time. Crucially, the decoder no longer receives gold tokens; instead each predicted $\hat{y}_t$ feeds back as the input to step $t+1$ (shown as magenta dashed arrows looping each prediction down into the next input slot). Caption: "Last decoder output used as next step's input". Takeaway: **autoregressive decoding** at inference — exposure bias risk because the decoder now sees its own (possibly wrong) outputs.]*

## Slide 25: Sequence-to-sequence — bottleneck problem

*[Figure: same encoder-decoder, but with the encoder's final hidden state ("Summary of input sequence") boxed in blue and labeled **"Needs to capture all information → bottleneck!"** with an arrow pointing into the decoder's first state. Decoder generates the target as before; per-step losses shown. Takeaway pull-quote at the bottom of the slide: **"Idea: allow the decoder to look directly at input, bypass bottleneck."**]*

## Slide 26: Sequence-to-sequence with attention

*[Figure: full attention diagram for the first decoder step. Encoder RNN (blue) produces hidden states $h_1, h_2, h_3, h_4$ over inputs $x_1\ldots x_4$. Decoder hidden state $s_1$ (green, on the right, fed by "<START>") acts as the **query**. Each $h_i$ acts as a **value**. Attention scores $a_i^t = s_t^\top h_i$ are computed by dot-product (red dots above each encoder column), labeled "Dot product similarity $a_4 = s_1^\top h_4$". A softmax converts scores to the **attention distribution** $\boldsymbol{\alpha} = \operatorname{softmax}(\boldsymbol{a})$ — drawn as a histogram of pink bars, with the bar over "il" tallest (annotated "Hidden state for 'il' received high attention"). Weighted sum $\boldsymbol{z} = \sum_i \alpha_i \boldsymbol{h}_i$ produces the **attention output** (red box at the top). The attention output is concatenated with the decoder hidden state to produce $\hat{y}_1 = $ "he" (with loss). Annotated callouts on the right of the slide spell out: "Query (= 1st decoder hidden state $s_1$) attends to values (= all encoder hidden states)", "softmax turns scores into probabilities", "Weighted sum of encoder hidden states $z = \sum_i \alpha_i h_i$", "Concatenate attention output and decoder hidden state to produce $\hat{y}_1$".]*

## Slide 27: Sequence-to-sequence with attention (cont'd)

*[Figure: same architecture as Slide 26, advanced one step. The decoder has now generated "he" and is producing $\hat{y}_2 = $ "hit". A new attention distribution is shown — this time the bar over "entarté" (last source word) is tallest, with secondary mass on "m'", showing the attention shifting as decoding progresses.]*

## Slide 28: Sequence-to-sequence with attention (cont'd)

*[Figure: same setup advanced to step $\hat{y}_6 = $ "pie". Decoder has now consumed "<START>, he, hit, me, with, a"; attention distribution again concentrates strongly on "entarté", consistent with the alignment fan-out shown on Slide 21.]*

## Slide 29: Sequence-to-sequence with attention — formal recipe

- We have encoder hidden states $\boldsymbol{h}_1, \ldots, \boldsymbol{h}_N \in \mathbb{R}^h$ (→ **values**).
- On timestep $t$, we have decoder hidden state $\boldsymbol{s}_t \in \mathbb{R}^h$ (→ **query**).
- We get the attention scores for this step (query/value similarities):

$$
\boldsymbol{a}^t = (\boldsymbol{s}_t^\top \boldsymbol{h}_1, \ldots, \boldsymbol{s}_t^\top \boldsymbol{h}_N) \in \mathbb{R}^N.
$$

- We take softmax to get the attention distribution $\boldsymbol{\alpha}^t = \operatorname{softmax}(\boldsymbol{a}^t) \in \mathbb{R}^N$.
- We use $\boldsymbol{\alpha}^t$ to take a weighted sum of the encoder hidden states to get the attention output $\boldsymbol{z}_t = \sum_{i=1}^{N} \alpha_i^t \boldsymbol{h}_i \in \mathbb{R}^h$.
- Finally we concatenate the attention output with the decoder hidden state $[\boldsymbol{z}_t; \boldsymbol{s}_t]$ and proceed as usual:
  - Use this to generate the probability of the next target word, given all target words so far and input sequence. Example: use an MLP with softmax output for generating $P(y_t\mid y_{1:(t-1)}, \boldsymbol{x})$.
  - Predict next word as $\hat{y}_t = \arg\max P(y_t\mid y_{1:(t-1)}, \boldsymbol{x})$.

## Slide 30: Attention is great

- Attention solves the bottleneck problem: it allows the decoder to look directly at the input sequence, **bypass bottleneck**.
- Attention helps with vanishing gradient problem: provides **shortcut to faraway states**.
- **Interpretability:** attention distribution provides (probabilistic) word alignments for free!
- We never explicitly trained an alignment system — **the network learned it by itself!**

*[Figure: same word-alignment fan-out diagram as Slide 21, recalled here to motivate the interpretability claim — the attention weights recover the human-recognizable many-to-many alignment between "il / m' / a / entarté" and "he / hit / me / with / a / pie" without any alignment supervision.]*

> **Attention is also the main building block of transformers:** we "transform" queries $\boldsymbol{s}_t$ to attention outputs $\boldsymbol{z}_t$, conditioned on inputs and previous queries.

To understand this better, we first generalize the idea.

## Slide 31: Attention — General setting

- We can better understand attention by comparing it to **kernel ridge regression (KRR)**.
- In KRR, we compare input ("query") $\boldsymbol{q} \in \mathbb{R}^d$ to each of the training examples $\boldsymbol{X} = (\boldsymbol{x}_1, \ldots, \boldsymbol{x}_n)$ using a **kernel function** $k(\boldsymbol{q}, \boldsymbol{x})$ to get a vector of **similarity scores** $\boldsymbol{a} = \boldsymbol{a}(\boldsymbol{q}, \boldsymbol{X})$.
- Transform these scores → "weights" $\boldsymbol{\alpha} = g(\boldsymbol{a})$.
- Retrieve a weighted combination of the target values $\boldsymbol{y}_i \in \mathbb{R}^{d_v}$ to compute the **predicted output**: $\boldsymbol{z} = \sum_{i=1}^{n} \alpha_i \boldsymbol{y}_i$.
- KRR example: one-dimensional targets, i.e. $d_v = 1$. Given kernel function $k(\boldsymbol{q}, \boldsymbol{x})$, compute query-data similarities $\boldsymbol{a} = \boldsymbol{k}(\boldsymbol{q}, \boldsymbol{X})$, transform to "weights" $\boldsymbol{\alpha} = g(\boldsymbol{a}) = A \boldsymbol{a}$, with

$$
A = A(\boldsymbol{X}) = (K(\boldsymbol{X}, \boldsymbol{X}) + \lambda \boldsymbol{I})^{-1}.
$$

  Then, the predicted regression output is $f(\boldsymbol{q}) = \sum_{i=1}^{n} \alpha_i(\boldsymbol{q}, \boldsymbol{X}) y_i$.

## Slide 32: Attention — KRR as input-output mapping

*[Figure: KRR drawn as a feedforward computation graph. Left: training inputs $\boldsymbol{X}$ (column of blue rectangles) and a query $\boldsymbol{q}$ (white rectangle below) feed into kernel-function nodes (pink circles), one per training example. Centre: kernel column passes through the matrix multiplication $(K + \lambda I)^{-1}$ (cyan box) to produce weights $\alpha_1, \ldots, \alpha_n$. Right: each $\alpha_i$ multiplies the corresponding target $y_i$ (light-blue rectangles), the products are summed ($+$ node) to produce the output $f(\boldsymbol{q})$. Takeaway: this is the same "score → softmax/transform → weighted sum of values" pattern that attention generalises.]*

Adapted from Figure 16.6 in K. Murphy: *Probabilistic Machine Learning, Advanced Topics*. MIT Press, 2023.

## Slide 33: A differentiable and parametric version

- Replace $\boldsymbol{X}$ with a **learned embedding**, to create a set of **keys**, $K = X W_k \in \mathbb{R}^{n \times d_k}$.
- Replace $Y$, to create a set of **values**, $V = Y W_v \in \mathbb{R}^{n \times d_v}$.
- Embed input to create a **query**, $\boldsymbol{q} = W_q \boldsymbol{x} \in \mathbb{R}^{d_k}$.
- Parameters to be learned: the three embedding matrices.
- Replace similarity scoring function with a **soft attention layer**: define the weighted output for query $\boldsymbol{q}$ to be

$$
\boldsymbol{z} := \operatorname{Attn}(\boldsymbol{q}, (\boldsymbol{k}_1, \boldsymbol{v}_1), \ldots, (\boldsymbol{k}_n, \boldsymbol{v}_n)) = \sum_{i=1}^{n} \alpha_i(\boldsymbol{q}, K) \boldsymbol{v}_i.
$$

  $\alpha_i(\boldsymbol{q}, K)$ is the $i$-th attention weight, satisfying $0 \leq \alpha_i \leq 1$ and $\sum_i \alpha_i = 1$.
- The $\alpha_i(\boldsymbol{q}, K)$ are computed from an **attention score** $a(\boldsymbol{q}, \boldsymbol{k}_i) \in \mathbb{R}$, that computes the similarity of query $\boldsymbol{q}$ to key $\boldsymbol{k}_i$.
- Example: (scaled) dot-product attention $a(\boldsymbol{q}, \boldsymbol{k}) = \boldsymbol{q}^\top \boldsymbol{k} / \sqrt{d_k}$.
- Given the scores, compute attention weights:

$$
\alpha_i(\boldsymbol{q}, \boldsymbol{k}_{1:n}) = \operatorname{softmax}_i([a(\boldsymbol{q}, \boldsymbol{k}_1), \ldots, a(\boldsymbol{q}, \boldsymbol{k}_n)]).
$$

## Slide 34: Attention — General setting

*[Figure: the same flow as the KRR diagram on Slide 32, redrawn with the names abstracted: "Keys" replace $X$, "Values" replace targets, the kernel circles are now generic "Attention scoring function" nodes labeled $a$, and the matrix inverse box is replaced by a softmax column producing "Attention weights". Takeaway: attention = differentiable, parametric KRR with learned embeddings.]*

Figure 16.6 in K. Murphy: *Probabilistic Machine Learning, Advanced Topics*. MIT Press, 2023. Attention layer. (a) Mapping a single query $\boldsymbol{q}$ to a single output, given a set of keys and values.

## Slide 35: Matrix calculation of self-attention — projections

*[Figure: three parallel matrix multiplications. Top: $X \times W^Q = Q$ (input matrix times query-projection matrix yields query matrix). Middle: $X \times W^K = K$. Bottom: $X \times W^V = V$. All three start from the same input embedding matrix $X$ (rows = tokens, columns = embedding dim), and produce three matrices of shape (#tokens × $d_k$ or × $d_v$). Takeaway: in self-attention, queries, keys, and values are **all** derived from the same input by three independent learned projections.]*

Matrix Calculation of Self-Attention. Taken from <https://jalammar.github.io/illustrated-transformer/>

## Slide 36: Attention — softmax form

*[Figure: matrix-form attention formula visualized. Boxes show the calculation $\operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V = Z$ with the softmax applied row-wise. Output $Z$ has the same shape as the queries (one row per token, $d_v$ columns).]*

$$
Z = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V.
$$

Matrix Calculation of Self-Attention. Taken from <https://jalammar.github.io/illustrated-transformer/>

## Slide 37: Attention and Self-Attention

*[Figure: three side-by-side panels.
**Left panel** — single-query attention: a query vector $\boldsymbol{q}$ produces three similarity scores against keys $K = (1, 2, 3)$, softmaxed into attention weights, multiplied with values $V$ to give a single output vector $\boldsymbol{o}$.
**Middle panel** — same computation rendered in compact "vector × matrix" form: keys/values are matrices, the result is still a single output.
**Right panel** — full self-attention: an input matrix $X$ is projected (red arrows) into queries, keys and values; the $Q K^\top$ matrix (3×3 of dot products with entries 11, 12, 13, 21, 22, 23, 31, 32, 33) is row-softmaxed into attention weights, then multiplied with $V$ to produce three outputs (one per input token). Takeaway: self-attention is "every token queries every other token, in parallel".]*

## Slide 38: Masked Attention

*[Figure: same self-attention layout as Slide 37 right panel, but the score matrix is now lower-triangular: positions $(2,1)$ and $(3,1), (3,2)$ are filled with $-\infty$ (in the figure: $-\infty$). After softmax these become $0$. Right side shows a simplified "(masked) Self-Attention" block. Takeaway: causal mask prevents leftward (future) information leakage during autoregressive generation.]*

> **Masked self-attention layer:** prevent vectors from looking at future vectors by setting similarity scores to $-\infty$.

## Slide 39: Multi-head Attention

*[Figure: side-by-side comparison.
**Left ("Scaled Dot-Product Attention")** — vertical pipeline: input $X$ → projection to $Q, K, V$ → MatMul ($Q K^\top$) → Scale ($/\sqrt{d_k}$) → Mask (optional) → SoftMax → MatMul (×$V$) → output.
**Right ("Multi-Head Attention")** — input $X$ is projected through $h$ separate $(W^Q, W^K, W^V)$ triples (one per head), each runs scaled dot-product attention in parallel, the $h$ outputs are concatenated then linearly projected to a final output. The right side is summarized as a single block "(masked) Multi-Head SelfAttention". Takeaway: multiple heads let the model attend to different relations simultaneously, then combine.]*

Adapted from Figure 16.7 in Murphy 2023. Left: (Masked) Scaled dot-product (self-)attention. Right: (Masked) Multi-head (self-)attention.

## Slide 40: Self-Attention in Language Models

> *The animal didn't cross the street because it was too tired*

*[Figure: visualization of one layer of multi-head self-attention with the pronoun "it_" selected as the query. Two vertical lists of tokens (the same sentence on both sides). Connecting lines, weighted by attention strength (orange shading), run from "it_" on the right to source tokens on the left. The strongest attention from "it_" goes to "The_ animal_" (and somewhat to "tired"). Takeaway: self-attention can resolve pronouns to their antecedents via context — a form of learned coreference.]*

**Warning:** when using multi-head self-attention, the results are often difficult to interpret...

<https://jalammar.github.io/illustrated-transformer/>

## Slide 41: "Transformer"-language models

- RNNs process one token at a time → representation of a word at location $t$ depends on hidden state $s_t$ (a summary of previous words).
- Alternative approach: use attention to compute representation directly as a function of all other words.
- This is the idea of an **encoder-only transformer**, used by LMs such as BERT (Bidirectional Encoder Representations from Transformers).

*[Figure: two-row contrast. Top: an RNN consuming "This is a sentence" left-to-right, with a single arrow out labeled "Translation? / Sentiment? / Next word? / Part-of-speech tags?". Bottom: a transformer consuming "This is another sentence" with bidirectional dotted arrows between every pair of tokens (the classic "fully connected over the sequence" picture from C. Joshi's "Transformers are Graph Neural Networks"). Takeaway: transformer = a complete graph over tokens, RNN = a chain.]*

Fig. 16.16 in K. Murphy: *Probabilistic Machine Learning, Advanced Topics*. MIT Press, 2023. Original image published in C. Joshi. *Transformers are Graph Neural Networks*. Tech. rep. 2020.

## Slide 42: "Transformer"-language models (cont'd)

- Alternative: **Decoder-only transformer**: each output $y_t$ only attends to all previously generated outputs, $y_{1:(t-1)}$.
- This can be implemented using **masked self-attention**, and is useful for **generative language models**, such as GPT.
- Combination: **Sequence-to-sequence models**, $p(y_{1:T_y}\mid x_{1:T_x})$.

*[Figure: same encoder-decoder transformer architecture diagram as Slide 2 (encoder block on the left with Self-Attention + Feed Forward, decoder block on the right with Self-Attention + Encoder-Decoder Attention + Feed Forward, arrow from encoder top into decoder middle).]*

## Slide 43: Transformer — Encoder

*[Figure: single transformer encoder block (Encoder #1). Two input tokens $x_1, x_2$ enter from the bottom; positional encoding is added at $\oplus$ gates. The combined inputs feed into a Self-Attention layer; its output is added back to the inputs (residual) and passed through "Add & Normalize". The normalized output then goes through two parallel position-wise Feed Forward layers (one per token), again with a residual connection and "Add & Normalize". Takeaway: an encoder block = (Self-Attention + residual + LayerNorm) followed by (FFN + residual + LayerNorm).]*

<https://jalammar.github.io/illustrated-transformer/>

## Slide 44: Scale issues, normalization and feed-forward layer

- MHSA often produces features at **different scales or magnitudes**:
  - attention weights can be very different (i.e. sharp or distributed).
  - combining multiple attention heads makes this even more problematic.
- **Solution 1: add a normalization layer.**
- **Solution 2: add a word-wise feed-forward MLP** that updates the representation of the $i$-th word:

$$
\boldsymbol{h}_i \leftarrow \operatorname{Norm}(\operatorname{FeedFwd}(\operatorname{Norm}(\boldsymbol{h}_i))).
$$

  It seems that re-scaling the feature vectors independently of each other helps to overcome remaining scaling issues...
- Important role of the **residual connections:** allow the positional information to propagate to higher layers.

## Slide 45: Transformer — Encoder (detailed)

*[Figure: zoomed-in encoder block detailing the residual + LayerNorm path. Inputs $x_1, x_2$ (with positional encoding) feed into Self-Attention producing $z_1, z_2$. The residual sum $X + Z$ is shown explicitly inside a "LayerNorm($X + Z$)" box, giving the post-normalization features. These then go through Feed Forward → another Add & Normalize. Takeaway: same architecture as Slide 43, but the residual addition $X + Z$ inside LayerNorm is drawn out explicitly.]*

Figure 16.2 in the supplement of K. Murphy: *Probabilistic Machine Learning, Advanced Topics*. MIT Press, 2023. The encoder block of a transformer for two input tokens. <https://jalammar.github.io/illustrated-transformer/>

## Slide 46: Transformer — Positional Encoding

- Processing of the feature vectors for computing query, key and value occurs **in parallel**.
- The order information between the words **is not known** anywhere inside the attention block.
- But without it, building **contextually rich embeddings** might be impossible! Example:
  1. The man drove the woman to the store.
  2. The woman drove the man to the store.
- The order information has to be modeled → **positional encodings**.

## Slide 47: Transformer — Positional Encoding (architectural placement)

*[Figure: stacked encoder/decoder layers (Encoder #0, Encoder #1; Decoder #0, Decoder #1) on top. Below the encoder stack: each input token "Je / suis / étudiant" is first mapped to an embedding $x_1, x_2, x_3$, then a positional encoding $t_1, t_2, t_3$ is added element-wise to produce "embedding with time signal". Takeaway: positional encoding is added once at the input to the bottom encoder layer, after which it propagates through the stack via residual connections.]*

<https://jalammar.github.io/illustrated-transformer/>

## Slide 48: Transformer — Positional Encoding (sinusoidal formula)

$$
\boldsymbol{p}_t = \begin{pmatrix}
\sin(\omega_1 \cdot t) \\
\cos(\omega_1 \cdot t) \\
\sin(\omega_2 \cdot t) \\
\cos(\omega_2 \cdot t) \\
\vdots \\
\sin(\omega_{d/2} \cdot t) \\
\cos(\omega_{d/2} \cdot t)
\end{pmatrix}_{d \times 1}
$$

**Intuition: binary representation.** Different bit positions flip at different frequencies — sinusoidal encoding generalizes this idea to a continuous representation:

| $n$ | bits | $n$  | bits |
|----:|:-----|-----:|:-----|
|   0 | 0000 |    8 | 1000 |
|   1 | 0001 |    9 | 1001 |
|   2 | 0010 |   10 | 1010 |
|   3 | 0011 |   11 | 1011 |
|   4 | 0100 |   12 | 1100 |
|   5 | 0101 |   13 | 1101 |
|   6 | 0110 |   14 | 1110 |
|   7 | 0111 |   15 | 1111 |

The lowest bit toggles every step (highest frequency), the next every two, and so on — analogous to the $\omega_k$ frequencies in the sinusoidal encoding.

## Slide 49: Transformer — Positional Encoding (heatmap)

*[Figure: heatmap of the sinusoidal positional encoding matrix. Rows index position $t$ (0 to ~20), columns index embedding dimension (0 to ~512). The left half of the columns shows interleaved sine/cosine waves with rapidly increasing wavelength as one moves right (high-frequency stripes on the left, slow gradients on the right). The right half mirrors the structure. Yellow ≈ +1, dark blue ≈ −1. Takeaway: each position gets a unique multi-frequency "fingerprint" that the network can use to recover order.]*

<https://jalammar.github.io/illustrated-transformer/>

## Slide 50: "Transformer"-language models (cont'd)

*Slide 50 reproduces Slide 42 verbatim.* See **Slide 42** for the bullets and figure (decoder-only transformers, masked self-attention, sequence-to-sequence as the encoder + decoder combination).

## Slide 51: Seq2Seq with Transformers

*[Figure: full transformer seq2seq stack. Left tower (Encoder #1 on top of Encoder #2): each layer = Self-Attention → Add & Normalize → two parallel Feed Forward → Add & Normalize, with positional encoding added at the bottom inputs ($x_1, x_2 = $ "Thinking", "Machines"). Right tower (Decoder #1 below Decoder #2): each layer = Self-Attention → Add & Normalize → **Encoder-Decoder Attention** → Add & Normalize → Feed Forward → Add & Normalize. The top of the encoder stack feeds into the encoder-decoder attention of every decoder layer (dotted arrows). Decoder top → Linear → Softmax → output token distribution. Takeaway: stacking is straightforward; the decoder's cross-attention is what couples the two stacks.]*

<https://jalammar.github.io/illustrated-transformer/>

## Slide 52: Reasoning in LLMs

Reasoning: produce intermediate steps before providing final answer → **chain-of-thought (CoT) reasoning**.

*[Figure: cartoon of user → LLM dialog. User prompt: "Alice has 3 apples and Bob has 5 apples. Alice gives 1 apple to Bob. How many apples do they have together?" LLM response shown as three labeled "Reasoning steps (chain of thought)" — Step 1: identify initial counts (Alice=3, Bob=5); Step 2: update counts after transfer (Alice=2, Bob=6); Step 3: calculate total $2 + 6 = 8$ — followed by "Answer: 8 apples". Takeaway: making intermediate steps explicit changes the answer distribution from "guess one token" to "compute under a longer reasoning trace".]*

<https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training>

## Slide 53: Reasoning in LLMs (plain vs. CoT response)

- Modern LLMs can answer (simple) questions...
- LLMs branded as **reasoning models** additionally include a "thinking" (?) process as part of their response.

> *If a train is moving at 60 mph and travels for 3 hours, how far does it go?*

*[Figure: side-by-side comparison of two answers to the train question. **Left ("Plain response"):** a single sentence — "The train travels 180 miles." **Right ("Response with intermediate reasoning steps"):** a multi-step explanation — formula "Distance = Speed × Time", substitution "Distance = 60 mph × 3 hours = 180 miles", final sentence "So, the train travels 180 miles." Takeaway: both arrive at the same answer; reasoning models pay tokens for transparency and (often) for accuracy on harder problems.]*

## Slide 54: Reinforcement learning with human feedback (RLHF)

- RL training methods → improve reasoning models with **reinforcement learning with human feedback (RLHF)**.
- Typical multi-step training procedure:
  - Pre-training → foundation model.
  - Supervised fine-tuning (SFT), to a specific domain, "post-training".
  - More specialization: **RLHF-based alignment → align LLM with human preferences.**
  - Example: if an LLM generates multiple answers for one prompt, RLHF may be used to generate answers in a way "that you prefer".
  - Also used for safety-tuning: avoid sharing sensitive information, etc.

## Slide 55: RLHF Step 1 — Supervised fine-tuning

RLHF Step 1: supervised fine-tuning → base model → additional RLHF fine-tuning.

*[Figure: workflow diagram. Sample prompt ("Explain the moon landing to a 6-year-old") → human writes a response ("Some people went to the moon...") — both steps annotated "Time & labor intensive" — → these (prompt, response) pairs are used for **Supervised fine-tuning of pre-trained LLM**, producing the SFT model. Takeaway: Step 1 is classic supervised learning; the cost is human demonstration data.]*

Annotated figure from InstructGPT paper, <https://arxiv.org/abs/2203.02155>

## Slide 56: RLHF Step 2 — SFT-model → reward model

SFT-model → **reward model**.

*[Figure: workflow diagram. Sample prompt ("Explain the moon landing...") → SFT model generates **multiple** candidate responses (A, B, C, D) → human ranker produces a ranking (here D > C > A = B) — annotated "Time & labor intensive" — → train reward model (another LLM) to score responses consistently with the human rankings. Takeaway: Step 2 collects *preference comparisons*, not full demonstrations, which is cheaper per sample than Step 1.]*

Annotated figure from InstructGPT paper, <https://arxiv.org/abs/2203.02155>

## Slide 57: RLHF Step 3 — PPO update

RM → update SFT model with **proximal policy optimization (PPO):** no need for labor-intensive human ranking.

RM itself comes from the SFT-model: "next-token" output layer substituted with a regression layer.

*[Figure: workflow diagram. Sample prompt ("Write a story about frogs") → fine-tuned LLM (from Step 1, now the *policy*) generates an output ("Once upon a time...") → reward LLM (from Step 2) computes reward $r_k$ → PPO algorithm updates the policy to increase expected reward, with a KL penalty against the SFT model to prevent drift. Loop continues without further human ranking. Takeaway: once the RM is trained, RLHF can scale to many prompts automatically.]*

Annotated figure from InstructGPT paper, <https://arxiv.org/abs/2203.02155>

## Slide 58: Are large language models intelligent? Size may matter...

| Model | Year | Architecture | Parameters | Training data |
|---|---|---|---|---|
| GPT-1 | 2017 | 12-level, 12-headed transformer decoder | $1.2 \times 10^8$ | 4.5 GB of text from 7 000 unpublished books of various genres |
| GPT-2 | 2019 | like GPT-1, modified normalization | $1.5 \times 10^9$ | 40 GB of text, 8 million documents, from 45 million webpages upvoted on Reddit |
| GPT-3 | 2020 | technical modifications allow speed-up | $1.75 \times 10^{11}$ | 570 GB of text, English Wikipedia, two large book corpora |
| GPT-4 | 2023 |  | $1.7 \times 10^{12}$ | ??? |
| GPT-5 | 2025 | ??? | ??? | ??? |

For comparison: our brain has roughly $10^{14}$ synapses.

## Slide 59: Are large language models intelligent? — Turing Test

**A. Turing, 1950:** *"In 2000, a machine might have a 30% chance of fooling a lay person for 5 minutes."*

**The Imitation Game:**

*[Figure: schematic of the imitation game. Three rooms separated by a partition: room A contains a computer, room B a person, room C an interrogator who exchanges written messages with both A and B without knowing which is which, trying to identify the human. Beside the schematic, a chair-portrait of Alan Turing.]*

By Juan Alberto Sanchez Margallo, CC BY 2.5, <https://commons.wikimedia.org/w/index.php?curid=57298943>

## Slide 60: Turing Test — recent commentary

*[Figure: screenshot of a Nature news feature, 25 July 2023, headline **"ChatGPT broke the Turing test — the race is on for new ways to assess AI"**, deck: *Large language models mimic human chatter, but scientists disagree on their ability to reason.* By Celeste Biever.]*

## Slide 61: Are large language models intelligent?

- All LLMs are **statistical models**: they learn **word probabilities** based on many(!) examples.
- It is unclear if the content is really "understood" (but the exact meaning of "understanding" is also difficult to define...).
- Famous example from the GPT-2 era: text about unicorns ended up as a fantasy story about **unicorns with four horns**.
- It remains unclear if "true" Artificial Intelligence can be achieved through training on larger and larger datasets.

## Slide 62: Are language models intelligent? — The Reversal Curse

*[Figure: screenshot of a scinexx.de German-language article titled "KI: Es hapert beim Umkehrschluss — Wie GPT und andere künstliche Intelligenzen bei der Generalisierung scheitern".]*

**Berglund et al. 2023:** *The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A".*

> *"We evaluate ChatGPT (GPT-3.5 and GPT-4) on questions about real-world celebrities, such as **Who is Tom Cruise's mother?** and the reverse **Who is Mary Lee Pfeiffer's son?** GPT-4 correctly answers questions like the former 79% of the time, compared to 33% for the latter."*

## Slide 63: Failure case — GPT-5 plays "rotated tic-tac-toe" (intro)

*[Figure: screenshot of a Mind Matters article (by Gary Smith), headline "ChatGPT-5 tries out 'rotated' tic-tac-toe. You be the judge..." Deck: *They say that dogs tend to resemble their owners. Chat GPT very much resembles Sam Altman — always confident, often wrong.* The article opens by quoting Sam Altman's November-2024 prediction of AGI by 2025. A photograph of a wooden tic-tac-toe board frames the page.]*

## Slide 64: Rotated tic-tac-toe — opening exchange

*Excerpt of the Smith ↔ GPT-5.0 transcript (paraphrased on the slide):*

- **Gary:** "I've invented a new game I call rotated tic-tac-toe."
- **GPT-5.0:** "That sounds intriguing! How does *rotated tic-tac-toe* work — do you mean the board rotates during play, or is it rotated once before starting, or maybe after each move?"
- **Gary:** "It is rotated once, 90 degrees to the right before the game starts."
- **GPT-5.0:** "That raises some neat questions:"
  - **Visual perception:** Players are so used to the "upright" tic-tac-toe board that a rotation might subtly change how they scan for threats and opportunities.
  - **Symmetry:** Mathematically, rotating the board 90° doesn't change the set of possible wins — it's still the same game in terms of outcomes. But psychologically, it could feel different.

*[Figure: photograph of a chalk-drawn tic-tac-toe grid on a blackboard, included alongside the transcript.]*

## Slide 65: Rotated tic-tac-toe — GPT's ranking and "reasoning"

So, yes — while mathematically the same, **the rotation makes it harder for humans to play well**, because it disrupts ingrained pattern recognition and increases the mental effort needed to spot threats and opportunities.

- **Gary:** "Please rank whether a 90° right rotation, 90° left rotation, or 180° rotation would be most confusing for human players?"
- **GPT-5.0:** **Most confusing:** 90° right → 90° left → 180° (least confusing).
- **Gary:** "How did you come up with that ranking?"
- **GPT-5.0:** "Good question — here's my reasoning process step by step:"

**1. Start from what rotation does mathematically**

- A **180° rotation** preserves the *row vs. column structure*: rows stay rows, columns stay columns.
- A **90° rotation (either way)** swaps rows with columns, which forces the brain to reinterpret "horizontal wins" as "vertical wins" and vice versa. That's inherently harder.

**2. Bring in psychology of visual habits**

- Humans learn tic-tac-toe patterns mostly upright. We're used to scanning **horizontally** (left → right) for rows and vertically (top → bottom) for columns.
- A 90° rotation disrupts that: what *was* a horizontal three-in-a-row is now vertical, and vice versa.
- A 180° rotation doesn't break that scanning habit — rows are still horizontal, columns are still vertical — just flipped. That's easier to adjust to.

## Slide 66: Rotated tic-tac-toe — the punchline

- **90° right:** most confusing — swaps rows/columns *and* shifts them into an orientation less natural for left-to-right scanners.

GPT-5.0 then offers: "👉 Would you like me to actually draw rotated tic-tac-toe boards with position labels (like 'original top-left → now bottom-left') so you can see how each transformation messes with recognition?"

- **Gary:** Sure.

*[Figure: GPT's actual rendered output — a single composite image titled "ROTATED TIC-TAC-TOE" containing three 3×3 grids labeled "90° RIGHT", "90° LEFT", and "180°". The cells are labeled with strings like TOP-RIGHT, CENTER, BOTTOM RIGHT, BOTTOM-LEFT, TOP-LEFT, TOP-LEF (truncated/garbled), ROTLEF (a nonsense token), etc. The labels are inconsistent — multiple cells share the same label, several are misspelled or truncated, and the geometry of the rotations does not match the labels. Takeaway (left to the audience as "you be the judge"): a confidently rendered table that doesn't actually encode the rotation it claims to.]*

## Slide 67: Visual reasoning failure — analog clocks

*[Figure: screenshot of a *the decoder* article, 14 September 2025, headline (German) **"Römische Ziffern und Sekundenzeiger bringen selbst beste KI-Systeme an ihre Grenzen"** ("Roman numerals and second hands push even the best AI systems to their limits"). Hero image: stylised analog clock face with Roman numerals, distorted with a glitchy red/cyan effect, against a binary-digit background.]*

## Slide 68: ClockBench — humans 89.1%, top LLM 13.3%

**ClockBench: Visual Time Benchmark Where Humans Beat the Clock, LLMs Don't.** Alek Safar (Oleg Chichigin), Sep. 2, 2025.

> **Abstract.** Introducing ClockBench, an open-ended visual benchmark focused on telling the time with analog clocks. ClockBench includes 180 clocks, 720 total questions, and demonstrates the limitations of current frontier LLMs. Untrained humans reach 89.1% average accuracy in valid time recognition, whereas the top model out of 11 tested LLMs only reaches 13.3%, making this visual reasoning test harder for models than knowledge-intensive benchmarks such as Humanity's Last Exam.

> *"We have seen SOTA models showing **strong reasoning skills, mathematical ability, and visual understanding** on multiple benchmarks, but they do not seem to fully translate into **reading analog clocks** for now. One hypothesis might be that reading analog clocks sets a **high bar for doing reasoning within the visual space**."*

## Slide 69: ClockBench — examples and leaderboard

*[Figure: top half — eight example clock faces from ClockBench, illustrating the visual diversity (subdial chronograph, Roman-numeral face with day-of-week complication, double-numeral training clock, second-hand-only minimalist face, neon-rainbow face, all-black face with thin white hands, mirrored/reversed face, etc.). Bottom half — horizontal bar chart titled "ClockBench AI Benchmark":]*

| Model | Valid-time accuracy |
|---|---:|
| Human Baseline | 89.1% |
| Gemini 2.5 Pro | 13.3% |
| Gemini 2.5 Flash | 10.5% |
| GPT-5 High | 8.4% |
| GPT-5 Mini | 5.6% |
| Claude Opus 4.1 | 5.6% |
| Qwen 2.5-VL-72B | 4.9% |
| Claude Sonnet 4 | 4.2% |
| Mistral Medium 3.1 | 2.8% |
| GPT-4o | 2.1% |
| GPT-5 Nano | 2.1% |
| Grok 4 | 0.7% |

## Slide 70: AI in the workplace — *Workslop*

*[Figure: screenshot of a Harvard Business Review article (22 Sep 2025, updated 25 Sep 2025), title **"AI-Generated 'Workslop' Is Destroying Productivity"**, by Niederhoffer, Kellerman, Lee, Liebscher, Rapuano, and Hancock. Hero image: black-and-white photograph of a melting incandescent lightbulb collapsing into a puddle.]*

## Slide 71: Workslop — the "so much activity, so little return" quote

> *"Consider, for instance, that the number of companies with fully AI-led processes **nearly doubled last year**, while AI use has likewise doubled at work since 2023. Yet a recent report from the **MIT Media Lab** found that **95% of organizations see no measurable return** on their investment in these technologies. **So much activity, so much enthusiasm, so little return.**"*

## Slide 72: Are LLMs intelligent? They are good at exams!

*[Figure: screenshot of an *npj Digital Medicine* open-access article (13 September 2024, Article 7:247), title **"Results and implications for generative AI in a large introductory biomedical and health informatics course"**, by William Hersh & Kate Fultz Hollis. Visible abstract excerpt: state-of-the-art LLM systems were prompted to answer multiple-choice and final-exam questions in a large online introductory course in biomedical and health informatics; scores were compared to 139 students (30 graduate, 85 continuing-education, 24 medical). All tested LLMs scored between the 50th and 75th percentiles of students for both MCQ and final-exam questions. Takeaway: LLMs are competitive with mid-pack students on this exam — performance that "raises questions about student assessment in" such courses.]*
