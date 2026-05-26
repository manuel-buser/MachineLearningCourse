---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 5 — Neural Networks
slides: 81
topics:
  - Linear classifier as expert combination, additive models, multilayer perceptrons
  - Biological neurons and idealized artificial-neuron model
  - Activation functions (tanh, ReLU, softplus)
  - Convolutional neural networks (LeNet, conv layers, pooling, residual, dropout)
  - Backpropagation (output and hidden sensitivities, stochastic/online variant)
  - Expressive power (Kolmogorov–Arnold, Weierstrass, ridge functions, universal approximation)
  - ReLU universal approximation and linear-region counting (Zaslavsky, Montufar)
  - Recurrent neural networks (unfolding, BPTT, teacher forcing, seq2seq)
  - LSTM cells (forget, input, output gates) and Bidirectional LSTM
  - Word embeddings and neural language models (perplexity)
  - Tree regularization for interpretable deep models (Sepsis, EuResist case studies)
references:
  - "LeCun et al., 1998 — LeNet"
  - "K. Murphy: Probabilistic Machine Learning, Advanced Topics. MIT Press, 2023 (Figs 16.3–16.5)"
  - "S. Haykin: Neural Networks and Learning Machines. Pearson, 2009"
  - "Duda, Hart & Stork: Pattern Classification. Wiley, 2001 (Figs 6.3–6.5)"
  - "Goodfellow, Bengio, Courville: Deep Learning. MIT Press, 2017 (Fig 10.12)"
  - "Kolmogorov 1961; Arnold 1957; Lorentz 1962 — superposition theorem"
  - "Cybenko 1989; Hornik 1991; Pinkus 1999 — universal approximation by ridge functions"
  - "Shekhtman 1982; Lebesgue 1898 — polygonal-line approximation"
  - "Zaslavsky 1975 — hyperplane arrangements"
  - "Montufar et al., 2014 — number of linear regions of deep ReLU nets"
  - "Cho et al., 2014 — encoder–decoder seq2seq"
  - "M. Wu, M. C. Hughes, S. Parbhoo, M. Zazzi, V. Roth, F. Doshi-Velez, AAAI 2018 — tree regularization"
  - "Selvaraju et al. 2017; Olah et al. 2017; Ribeiro et al. 2017 — interpretability methods"
  - "Johnson et al. 2016 — Sepsis ICU dataset"
  - "Zazzi et al. 2012 — EuResist HIV cohort"
  - "Langford et al. 2007; Socas et al. 2011 — HIV viral-load dynamics"
  - <https://commons.wikimedia.org/w/index.php?curid=8882110>
  - <https://www.cs.cmu.edu/~dst/WordEmbeddingDemo/tutorial.html>
  - <https://engineering.fb.com/2016/10/25/ml-applications/building-an-efficient-neural-language-model-over-a-billion-words/>
---

## Slide 1: Title

Machine Learning — Volker Roth, Department of Mathematics & Computer Science, University of Basel.

## Slide 2: Chapter 5 — Neural Networks

Chapter cover slide.

*[Figure: LeNet-5 architecture from LeCun et al., 1998. INPUT 32×32 → C1 (6@28×28 conv feature maps) → S2 (6@14×14 subsampling) → C3 (16@10×10 conv) → S4 (16@5×5 subsampling) → C5 (120) → F6 (84) → OUTPUT (10) with Gaussian connections. Used as the visual leitmotif for the convnet section.]*

## Slide 3: Linear classifier

The simple **linear classifier**

$$\hat{c} = \operatorname{sign}(\boldsymbol{w}^\top \boldsymbol{x}) = \operatorname{sign}(w_1 x_1 + \cdots + w_d x_d)$$

can be read as a way of **combining expert opinion**: each input $x_i$ is an "expert" that casts a weighted vote $w_i x_i$, and the sign of the combined vote is the majority rule.

*[Figure: graph view of the classifier. Bottom: $d$ input nodes $x_1,\dots,x_d$ ("experts"). Edges weighted by $w_i$ feed a single output node that emits $\hat{c} = \operatorname{sign}(\boldsymbol{w}^\top\boldsymbol{x})$ — labelled "majority rule" / "combined votes".]*

## Slide 4: Additive models cont'd

View additive models graphically in terms of **units** and **weights**. Output is $f(\boldsymbol{w}^\top \boldsymbol{y})$ with intermediate representations $y_j = g_j(\boldsymbol{x})$.

> **In neural networks the basis functions themselves have adjustable parameters.**

*[Figure: 3-layer graph. Bottom: inputs $x_1, x_2$. Middle: hidden units $y_j = g_j(\boldsymbol{x})$ each receiving from all inputs. Top: output unit emits $f(\boldsymbol{w}^\top \boldsymbol{y})$ with weighted edges $w_j y_j$ from the hidden layer; a bias node "1" feeds the output.]*

## Slide 5: From Additive Models to Multilayer Networks

Separate units (artificial **neurons**) compute $f(\text{net activation})$, where the **net activation** is the weighted sum of inputs:

$$\operatorname{net}_j = \boldsymbol{w}_j^\top \boldsymbol{x}.$$

*[Figure: Three-layer feedforward MLP. Input layer ($x_1, x_2$, with red diagonal lines suggesting linear units), hidden layer of sigmoidal units $y_j = f(\boldsymbol{w}_j^\top \boldsymbol{x})$, output unit $f(\boldsymbol{w}^\top \boldsymbol{y})$ drawn as a step function. Bias node feeds hidden and output units.]*

## Slide 6: Biological neural networks

- Neurons (nerve cells): core components of brain and spinal cord. Information processing via **electrical and chemical signals**.
- Connected neurons form **neural networks**.
- A neuron has a cell body (**soma**), **dendrites**, and an **axon**.
- **Dendrites** are thin structures arising from the soma, branching multiple times to form a **dendritic tree**.
- **The dendritic tree collects input from other neurons.**

*[Figure: anatomical diagram of a neuron labeling cell body, nucleus, axon hillock, axon, Golgi apparatus, endoplasmic reticulum, mitochondrion, dendrite, dendritic branches, telodendria, synaptic terminals. Author: BruceBlaus, Wikipedia.]*

## Slide 7: A typical cortical neuron

- **Axon:** cellular extension that contacts dendritic trees at **synapses**.
- A **spike of activity** in the axon $\to$ charge injected into the **post-synaptic neuron** $\to$ chemical **transmitter molecules** released $\to$ they **bind to receptor molecules** $\to$ in/outflow of ions.
- The effect of inputs is controlled by a **synaptic weight**.
- **Synaptic weights adapt $\to$ the whole network learns.**

*[Figure: same neuron diagram as Slide 6 — same labels and source.]*

## Slide 8: Neuron and synapse (illustration)

*[Figure: full-page anatomical illustration of two neurons with electrical impulses traveling along the axon and a zoomed-in synapse showing neurotransmitter molecules being released from the presynaptic terminal and binding to receptors on the postsynaptic membrane. Source: U.S. National Institute on Aging (Alzheimer's Disease — Unraveling the Mystery), public domain via Wikimedia, <https://commons.wikimedia.org/w/index.php?curid=8882110>.]*

## Slide 9: Idealized Model of a Neuron

*[Figure: schematic of artificial neuron $k$. Inputs $x_1, x_2, \dots, x_m$ each multiplied by **synaptic weights** $w_{k1}, w_{k2}, \dots, w_{km}$, summed at the **summing junction** $\Sigma$ together with a **bias** $b_k$ to produce the net activation $v_k$. $v_k$ then passes through the **activation function** $\varphi(\cdot)$ giving output $y_k$. From S. Haykin: Neural Networks and Learning Machines, Pearson, 2009.]*

## Slide 10: Hyperbolic tangent / Rectified / Softplus Neurons

- "Classical" activations are **smooth and bounded**, such as $\tanh$.
- In modern networks **unbounded** activations are more common, e.g.
  - **rectifier** ("plus"): $f(x) = x^+ = \max(0, x)$
  - **softplus**: $f(x) = \log(1 + \exp(x))$.

*[Figure: three activations on $x \in [-3, 3]$. Green: bounded sigmoid/tanh-like curve saturating near 1. Blue: ReLU, flat 0 for $x \leq 0$, linear with slope 1 for $x > 0$. Red: softplus, smooth approximation of ReLU, sitting just above the blue curve. Takeaway: softplus is a smooth surrogate for ReLU; both are unbounded above.]*

## Slide 11: Simple NN for recognizing handwritten shapes

Consider a neural network with **two layers** of neurons.

- Each pixel can vote for **several different shapes**.
- The shape that gets the **most votes** wins.

*[Figure: two panels. Left — the linear-classifier "expert voting" graph from Slide 3 (binary case). Right — the multiclass extension: 10 output nodes labelled 0–9, each receiving weighted votes from a single highlighted pixel in the input image grid.]*

## Slide 12: Why the simple NN is insufficient

- The simple two-layer network is essentially equivalent to having a **rigid template** for each shape.
- Hand-written digits vary in many complicated ways $\to$ simple template matches of whole shapes are not sufficient.
- To capture all variations we need to **learn the features** $\to$ **add more layers**.
- One possible way: learn different (linear) filters $\to$ **convolutional neural nets (CNNs)**.

*[Figure: a row of 10 fuzzy "average digit" templates 0–9 visualised as orange-red blurred pixel maps; a separate handwritten "9" at the bottom is connected to all templates by arrows, suggesting that the rigid templates (with the "5" template being closest to the "9" by accident, indicated by dashed lines) cannot reliably distinguish handwriting variations.]*

## Slide 13: Convolutions

Source: <https://deeplearning.stanford.edu/wiki/index.php/Feature_extraction_using_convolution>

*[Figure: animated convolution illustration referenced from the Stanford UFLDL wiki — a small filter (kernel) sliding over an image and computing dot products at each position to produce a convolved feature map.]*

## Slide 14: Convolutional Layers

*[Figure: K. Murphy, Fig 16.3 (PML Advanced Topics, MIT Press 2023). A 2D convolutional layer with **3 input channels** and **2 output channels**. Input volume $6\times 6\times 3$; two filters each $3\times 3\times 3$; **stride 1**, **padding 0**; each filter produces a $4\times 4$ output map; stacking the two maps gives the $4\times 4\times 2$ output volume.]*

## Slide 15: Pooling the outputs of replicated feature detectors

- **Averaging neighboring detectors** $\to$ some amount of **translational invariance**.
- **Reduces the number of inputs** to the next layer.
- Taking the **maximum** works slightly better in practice.

*[Figure: a large convolved feature map (left) is partitioned into $2\times 2$ non-overlapping pooling windows; the highlighted window contributes a single value (e.g. the max or mean) to the smaller pooled feature map (right). Source: Stanford UFLDL wiki.]*

## Slide 16: LeNet

**Yann LeCun** and collaborators developed a high-performing handwritten-digit recognizer using **backpropagation** in a feedforward net with:

- many hidden layers,
- many maps of replicated units in each layer,
- pooling of the outputs of nearby replicated units.

On the **US Postal Service** handwritten-digit benchmark the error rate was only **4 %** (human error $\approx 2$–$3\%$).

*[Figure: same LeNet-5 schematic as Slide 2 — INPUT 32×32 → C1 6@28×28 → S2 6@14×14 → C3 16@10×10 → S4 16@5×5 → C5 120 → F6 84 → OUTPUT 10. Original image published in LeCun et al., 1998.]*

## Slide 17: Other common layers

*[Figure (top, Murphy Fig 16.4): **residual connection**. Input $X$ branches: one path goes through a Conv → Nonlin block, the other is an identity skip; the two are summed (orange "+") to produce $Y$. Takeaway: residual blocks let signal/gradient bypass nonlinearities, easing training of deep nets.]*

*[Figure (bottom, Murphy Fig 16.5): **dropout** illustration. (a) standard fully-connected net with 2 hidden layers, all units active. (b) a "thinned" subnetwork at training time after applying dropout with $p = 0.5$ — units marked with $\otimes$ are dropped, removing all incident edges. Takeaway: at each step a different random subnetwork is trained, acting as ensemble averaging.]*

## Slide 18: Network learning — Backpropagation (architecture)

*[Figure: Duda, Hart & Stork (Pattern Classification, Wiley 2001), Fig 6.4. A $d$–$n_H$–$c$ fully connected three-layer network. Bottom: input layer with $d$ units $x_i$. Middle: hidden layer with $n_H$ units $y_j$ (sigmoidal). Top: output layer with $c$ units $z_k$ (sigmoidal) compared against targets $t_k$. Hidden-to-output weights labelled $w_{kj}$; input-to-hidden weights labelled $w_{ji}$. The figure fixes the notation for the rest of the section.]*

## Slide 19: Backpropagation — Hidden-to-output units

Mean squared training error:

$$J(\boldsymbol{w}) = \frac{1}{2n} \sum_{l=1}^{n} \|\boldsymbol{t}_l - \boldsymbol{z}_l(\boldsymbol{w})\|^2.$$

All derivatives are sums over the $n$ training samples; we focus on **one term only**.

Gradient descent: $\boldsymbol{w} \leftarrow \boldsymbol{w} + \Delta\boldsymbol{w}$, $\Delta\boldsymbol{w} = -\eta \frac{\partial J}{\partial \boldsymbol{w}}$.

**Hidden-to-output units:**

$$\frac{\partial J}{\partial w_{kj}} = \frac{\partial J}{\partial \operatorname{net}_k}\frac{\partial \operatorname{net}_k}{\partial w_{kj}} =: \delta_k \frac{\partial \operatorname{net}_k}{\partial w_{kj}} = \delta_k \frac{\partial \boldsymbol{w}_k^\top \boldsymbol{y}}{\partial w_{kj}} = \delta_k\, y_j.$$

The **sensitivity** $\delta_k = \partial J / \partial \operatorname{net}_k$ describes how the overall error changes with the unit's net activation $\operatorname{net}_k = \boldsymbol{w}_k^\top \boldsymbol{y}$:

$$\delta_k = \frac{\partial J}{\partial z_k}\frac{\partial z_k}{\partial \operatorname{net}_k} = -(t_k - z_k)\, f'(\operatorname{net}_k).$$

In summary:

$$\Delta w_{kj} = -\eta \frac{\partial J}{\partial w_{kj}} = -\eta\, \delta_k\, y_j = \eta\,(t_k - z_k)\, f'(\operatorname{net}_k)\, y_j.$$

## Slide 20: Backpropagation — Input-to-hidden units

Output of hidden units:

$$y_j = f(\operatorname{net}_j) = f(\boldsymbol{w}_j^\top \boldsymbol{x}), \quad j = 1, \dots, n_H.$$

Derivative of loss w.r.t. weights at hidden units:

$$\frac{\partial J}{\partial w_{ji}} = \frac{\partial J}{\partial \operatorname{net}_j}\frac{\partial \operatorname{net}_j}{\partial w_{ji}} =: \delta_j \frac{\partial \operatorname{net}_j}{\partial w_{ji}} = \delta_j\, x_i.$$

**Sensitivity at hidden unit:**

$$
\begin{aligned}
\delta_j &= \frac{\partial J}{\partial \operatorname{net}_j} = \frac{\partial J}{\partial y_j}\frac{\partial y_j}{\partial \operatorname{net}_j} = \left[\sum_{k=1}^{c}\frac{\partial J}{\partial \operatorname{net}_k}\frac{\partial \operatorname{net}_k}{\partial y_j}\right] f'(\operatorname{net}_j) \\
&= \left[\sum_{k=1}^{c} \delta_k\, w_{kj}\right] f'(\operatorname{net}_j).
\end{aligned}
$$

> **Interpretation:** the sensitivity at a hidden unit is proportional to the weighted sum of sensitivities at output units $\to$ output sensitivities are **propagated back** to the hidden units.

Thus

$$\Delta w_{ji} = -\eta \frac{\partial J}{\partial w_{ji}} = -\eta\, \delta_j\, x_i = -\eta\left[\sum_{k=1}^{c}\delta_k\, w_{kj}\right] f'(\operatorname{net}_j)\, x_i.$$

## Slide 21: Backpropagation — Sensitivity at hidden units (picture)

Sensitivity at a hidden unit is proportional to the weighted sum of sensitivities at output units $\to$ **output sensitivities are propagated back to the hidden units.**

*[Figure: Duda, Hart & Stork Fig 6.5. Three layers drawn vertically. Top: output units $\omega_1,\dots,\omega_c$ each carrying a sensitivity $\delta_1,\dots,\delta_c$. Middle: a single hidden unit $\delta_j$ receives backward-flowing arrows from every output unit, weighted by $w_{kj}$. Bottom: input layer with greyed-out input-to-hidden weights $w_{ij}$ (not used at this stage). The diagram visualises $\delta_j = f'(\operatorname{net}_j)\sum_k w_{kj}\delta_k$.]*

## Slide 22: Stochastic Backpropagation

The previous (batch) algorithm sums gradient updates $\Delta\boldsymbol{w}$ implicitly over all $n$ samples. There is also a sequential ("online") variant:

```
Initialize w, m ← 1.
Do
    x^m ← randomly chosen pattern
    w_kj ← w_kj − η δ_k^m y_j^m
    w_ji ← w_ji − η δ_j^m x_i^m
    m ← m + 1
until ‖∇J(w)‖ < ε.
```

Many (!) variants of this basic algorithm have been proposed.

> **Mini-batches are usually better than this "online" version.**

## Slide 23: Expressive Power of Networks (decision regions)

*[Figure: Duda, Hart & Stork Fig 6.3. Two stacked panels. **Top — two-layer net** ($x_1, x_2$ → single output): produces a single linear decision boundary cutting the input plane into half-spaces $\mathcal{R}_1, \mathcal{R}_2$. **Bottom — three-layer net** (with a hidden layer of multiple units): produces an arbitrarily-shaped, non-convex decision region — including a disconnected island where $\mathcal{R}_1$ encloses a pocket of $\mathcal{R}_2$ inside another $\mathcal{R}_2$ region. Takeaway: with enough hidden units, three-layer networks can implement decision regions that need not be convex or simply connected.]*

## Slide 24: Expressive Power of Networks — Kolmogorov–Arnold

- **Question:** can every decision be implemented by a **three-layer network**?
- **Answer:** Basically yes — if the input–output relation is continuous and there are **sufficiently many hidden units**.

**Theorem (Kolmogorov 1961, Arnold 1957, Lorentz 1962).** Every continuous function $f(\boldsymbol{x})$ on the hypercube $I^d$ ($I = [0,1]$, $d \geq 2$) can be represented in the form

$$f(\boldsymbol{x}) = \sum_{j=1}^{2d+1} \Phi_j\!\left(\sum_{i=1}^{d} \psi_{ji}(x_i)\right),$$

for properly chosen functions $\Phi_j, \psi_{ji}$.

Note that we can always rescale the input region to lie in a hypercube.

## Slide 25: Expressive Power — relation to three-layer net

**Relation to three-layer network:**

- Each of $2d+1$ hidden units takes as input a sum of $d$ nonlinear functions, one for each input feature $x_i$.
- Each hidden unit emits a nonlinear function $\Phi_j$ of its total input.
- The output unit emits the sum of all contributions of the hidden units.

**Problem:** the theorem guarantees only existence $\to$ might be hard to find these functions.

**Are there "simple" function families for $\Phi_j, \psi_{ji}$?**

Let's review some classical function approximation results...

*[Figure: graphical realisation of the Kolmogorov decomposition. Inputs $x_1, x_2$ each feed the $2d+1 = 5$ hidden units $\Phi_1,\dots,\Phi_5$ via the inner sums $\sum_i \psi_{ji}(x_i)$; all five hidden outputs are summed at $\Sigma$.]*

## Slide 26: Polynomial Function Approximation

**Theorem (Weierstrass Approximation Theorem).** Suppose $f$ is a continuous real-valued function on $[a,b]$, i.e. $f \in C([a,b])$. For every $\varepsilon > 0$ there exists a polynomial $p$ such that $\|f - p\|_{\infty,[a,b]} < \varepsilon$.

In other words: any continuous real-valued function on $[a,b]$ can be **uniformly approximated by a polynomial**.

> **Polynomial functions are dense in $C([a, b])$.**

## Slide 27: Ridge functions

- **Ridge function (1-d):** $f(x) = \varphi(w x + b)$, with $\varphi : \mathbb{R} \to \mathbb{R}$, $w, b \in \mathbb{R}$.
- **General form:** $f(\boldsymbol{x}) = \varphi(\boldsymbol{w}^\top \boldsymbol{x} + b)$, with $\varphi : \mathbb{R} \to \mathbb{R}$, $\boldsymbol{w} \in \mathbb{R}^d$, $b \in \mathbb{R}$.
- Assume $\varphi(\cdot)$ is differentiable at $z = \boldsymbol{w}^\top \boldsymbol{x} + b$. Then
  $$\nabla_{\boldsymbol{x}} f(\boldsymbol{x}) = \varphi'(z) \nabla_{\boldsymbol{x}}(\boldsymbol{w}^\top \boldsymbol{x} + b) = \varphi'(z)\, \boldsymbol{w}.$$
- Gradient descent is simple: direction defined by the linear part.

**Relation to function approximation:**

- (i) Polynomials can be represented arbitrarily well by combinations of ridge functions $\to$ **ridge functions are dense in $C([0,1])$**.
- (ii) **"Dimension lifting" argument** (Hornik 1991, Pinkus 1999): density on the unit interval also implies **density on the hypercube**.

*[Figure: graph view of a ridge-function network. Inputs $x_1, x_2$ feed multiple hidden units, each a sigmoidal $\varphi(\boldsymbol{w}_i^\top \boldsymbol{x})$; the highlighted top unit outputs $\varphi(\boldsymbol{w}_1^\top \boldsymbol{x})$. All hidden outputs are linearly combined to a single output node.]*

## Slide 28: Universal approximations by ridge functions

**Theorem (Cybenko 1989, Hornik 1991, Pinkus 1999).** Let $\varphi(\cdot)$ be a non-constant, bounded, monotonically-increasing continuous function. Let $I^d$ denote the unit hypercube $[0,1]^d$, and $C(I^d)$ the space of continuous functions on $I^d$. Then for any $\varepsilon > 0$ and any $f \in C(I^d)$, there exist an integer $N$, real constants $v_i, b_i \in \mathbb{R}$ and real vectors $\boldsymbol{w}_i \in \mathbb{R}^d$, $i = 1, \dots, N$, such that

$$F(\boldsymbol{x}) = \sum_{i=1}^{N} v_i\, \varphi(\boldsymbol{w}_i^\top \boldsymbol{x} + b_i)$$

is an approximate realization of $f$, i.e. $\|F - f\|_{\infty, I^d} < \varepsilon$.

> **Functions of the form $F(\boldsymbol{x})$ are dense in $C(I^d)$.** This still holds when replacing $I^d$ with any compact subset of $\mathbb{R}^d$.

## Slide 29: Artificial Neural Networks — Rectifiers

- Classic activation functions are indeed **bounded** and **monotonically-increasing continuous**, like $\tanh$.
- In practice, however, it is often better to use "simpler" activations.
- **Rectifier:** activation function defined as
  $$f(x) = x^+ = \max(0, x),$$
  where $x$ is the input to a neuron. Analogous to **half-wave rectification in electrical engineering**.
- A unit employing the rectifier is called a **rectified linear unit (ReLU)**.
- What about approximation guarantees? Basically the same guarantees, but at the price of **wider layers**.

## Slide 30: Universal Approximation by ReLU networks

- Any $f \in C[0, 1]$ can be uniformly approximated to arbitrary precision by a **polygonal line** (cf. Shekhtman, 1982).
- **Lebesgue (1898):** a polygonal line on $[0, 1]$ with $m$ pieces can be written
  $$g(x) = a x + b + \sum_{i=1}^{m-1} c_i (x - x_i)_+,$$
  with knots $0 = x_0 < x_1 < \cdots < x_{m-1} < x_m = 1$ and $m + 1$ parameters $a, b, c_i \in \mathbb{R}$.
- We might call this a **ReLU function approximation in 1-d**. A dimension-lifting argument similar to above leads to:

**Theorem.** Networks with one (wide enough) hidden layer of ReLU are universal approximators for continuous functions.

## Slide 31: Universal Approximation by ReLU — illustration

*[Figure: 1-d ReLU approximation on $[0, 1]$. The **green line** is the affine baseline $a + bx$. The **red lines** are the individual hinge functions $c_i(x - x_i)_+$, each "kicking in" at its knot $x_i$ (vertical blue guide lines mark the knot positions). The **black piecewise-linear curve** is their sum $g(x)$ — a polygonal line that bends at each knot and approximates the target function arbitrarily well as $m$ grows.]*

## Slide 32: Why should we use more hidden layers?

- **Idea:** characterize the expressive power by counting into how many cells we can partition $\mathbb{R}^d$ with combinations of rectifying units.
- A rectifier is a piecewise-linear function. It partitions $\mathbb{R}^d$ into two open half-spaces (and a border face):
  $$
  \begin{aligned}
  H^+ &= \{\boldsymbol{x} : \boldsymbol{w}^\top \boldsymbol{x} + b > 0\} \subset \mathbb{R}^d,\\
  H^- &= \{\boldsymbol{x} : \boldsymbol{w}^\top \boldsymbol{x} + b < 0\} \subset \mathbb{R}^d.
  \end{aligned}
  $$
- **Question:** by linearly combining $m$ rectified units, into how many cells is $\mathbb{R}^d$ maximally partitioned?
- **Explicit formula (Zaslavsky 1975):** an arrangement of $m$ hyperplanes in $\mathbb{R}^n$ has at most $\sum_{i=0}^{n}\binom{m}{i}$ regions.

*[Figure: small generic deep MLP — 2 input units, 4 hidden columns of 5 units each (fully connected between adjacent columns), 2 output units — used as a visual cue for "deep" architectures.]*

## Slide 33: Linear Combinations of Rectified Units and Deep Learning

Applied to ReLU networks (Montufar et al., 2014):

**Theorem.** A rectifier neural network with $d$ input units and $L$ hidden layers of width $m \geq d$ can compute functions that have $\Omega\!\left(\left(\tfrac{m}{d}\right)^{(L-1)d} m^d\right)$ linear regions.

**Important insights:**

- The number of linear regions of deep models grows **exponentially in $L$** and **polynomially in $m$**.
- This growth is much faster than that of **shallow networks** with the same number $mL$ of hidden units in a single wide layer.

## Slide 34: Implementing Deep Network Models

Modern libraries like **TensorFlow/Keras** or **PyTorch** make implementation simple:

- Libraries provide primitives for defining functions and **automatically** computing their derivatives.
- Only the forward model needs to be specified; gradients for backprop are computed automatically.
- GPU support.
- See PyTorch examples in the exercise class.

## Slide 35: Recurrent Neural Networks

- **Computational graph** $\to$ formalizes the structure of a set of computations, e.g. mapping inputs and parameters to outputs and loss.
- Classical form of a **dynamical system**:
  $$\boldsymbol{s}^{(t)} = f(\boldsymbol{s}^{(t-1)}; \boldsymbol{\theta}),$$
  where $\boldsymbol{s}^{(t)}$ is the **state** of the system.
- For a finite number of time steps $\tau$ the graph can be **unfolded** by applying the definition $\tau - 1$ times, e.g. $\boldsymbol{s}^{(3)} = f(f(\boldsymbol{s}^{(1)}))$.
- Often, a dynamical system is driven by an **external signal**:
  $$\boldsymbol{s}^{(t)} = f(\boldsymbol{s}^{(t-1)}, \boldsymbol{x}^{(t)}; \boldsymbol{\theta}).$$

*[Figure: chain of state nodes $\dots \to s^{(t-1)} \to s^{(t)} \to s^{(t+1)} \to \dots$ each connected by an arrow labelled $f$ — the unfolded dynamical-system graph.]*

## Slide 36: Unfolding Computational Graphs

State is the **hidden units** of the network:

$$\boldsymbol{h}^{(t)} = f(\boldsymbol{h}^{(t-1)}, \boldsymbol{x}^{(t)}; \boldsymbol{\theta}).$$

*[Figure: side-by-side. **Left (circuit diagram):** a single hidden unit $h$ with a self-loop through a black square (one-step delay), with input $x$ feeding $h$ via $f$. **Right (unfolded graph):** the loop expanded into a horizontal chain $h^{(t-1)} \to h^{(t)} \to h^{(t+1)} \to \dots$, with $x^{(t-1)}, x^{(t)}, x^{(t+1)}$ feeding the corresponding hidden states. RNN with no outputs — information about $x$ is folded into $h$ and passed forward through time.]*

## Slide 37: Unfolding Computational Graphs (single output)

The network typically learns to use the fixed-length state $\boldsymbol{h}^{(t)}$ as a **lossy summary of the task-relevant aspects of $\boldsymbol{x}^{(1:t)}$**.

*[Figure: time-unfolded RNN with a **single output at the end of the sequence**. Input chain $x^{(t-1)}, x^{(t)}, x^{(t+1)}, \dots, x^{(\tau)}$ each feed via input weights $U$ into the hidden chain $h^{(t-1)} \to h^{(t)} \to \dots \to h^{(\tau)}$ (recurrent weights $W$). Only the final hidden state $h^{(\tau)}$ projects via $V$ to an output $o^{(\tau)}$, compared to target $y^{(\tau)}$ via loss $L^{(\tau)}$.]*

## Slide 38: Unfolding Computational Graphs — advantages

We can represent the unfolded recurrence after $t$ steps with a function $g^{(t)}$ that takes the whole past sequence as input:

$$\boldsymbol{h}^{(t)} = g^{(t)}(\boldsymbol{x}^{(t)}, \boldsymbol{x}^{(t-1)}, \dots, \boldsymbol{x}^{(1)}) = f(\boldsymbol{h}^{(t-1)}, \boldsymbol{x}^{(t)}; \boldsymbol{\theta}).$$

**Recurrent structure** $\to$ we can factorize $g^{(t)}$ into **repeated application of $f$**.

The unfolding process has two advantages:

1. The learned model is specified in terms of a transition from one state to another state $\to$ **always the same size**.
2. We can use the **same transition function $f$ at every time step**.

Possible to learn a single model $f$ that operates on **all time steps and all sequence lengths**. A single shared model allows generalization to sequence lengths that **did not appear in the training set**, and requires fewer training examples.

## Slide 39: Recurrent Neural Networks (general output-at-every-step)

This general RNN maps an input sequence $\boldsymbol{x}$ to the output sequence $\boldsymbol{o}$.

> **Universality:** any function computable by a Turing machine can be computed by such a network of finite size.

*[Figure: side-by-side circuit / unfolded RNN. **Left:** compact circuit with input $x \to U \to h \to V \to o \to L \to y$, with self-loop $W$ on $h$. **Right:** unfolded chain producing one output and one loss per time step ($o^{(t-1)}, o^{(t)}, o^{(t+1)}$, each feeding $L^{(t)}$ compared to $y^{(t)}$). $U$ = input-to-hidden, $W$ = hidden-to-hidden, $V$ = hidden-to-output.]*

## Slide 40: Recurrent Neural Networks — forward propagation

Hyperbolic-tangent activation $\to$ forward propagation:

$$
\begin{aligned}
\boldsymbol{a}^{(t)} &= \boldsymbol{b} + W \boldsymbol{h}^{(t-1)} + U \boldsymbol{x}^{(t)},\\
\boldsymbol{h}^{(t)} &= \tanh(\boldsymbol{a}^{(t)}),\\
\boldsymbol{o}^{(t)} &= \boldsymbol{c} + V \boldsymbol{h}^{(t)},\\
\hat{\boldsymbol{y}}^{(t)} &= \operatorname{softmax}(\boldsymbol{o}^{(t)}).
\end{aligned}
$$

- Here the RNN maps the input sequence to an output sequence of the same length. **Total loss = sum of the losses over all times $t_i$**.
- Computing the gradient is expensive: a **forward propagation pass** through the unrolled graph, followed by a **backward propagation pass**.
- It is called **back-propagation through time (BPTT)**.
- Runtime is $O(\tau)$ and **cannot be reduced by parallelization** because the forward propagation graph is inherently sequential.

## Slide 41: Simpler RNNs (output-to-hidden recurrence)

*[Figure: left, a compact RNN with recurrence only via the output (self-loop $W$ around $o$, not $h$); right, its unfolded version showing that $o^{(t-1)}$ feeds into $h^{(t)}$ via $W$ rather than $h^{(t-1)} \to h^{(t)}$ directly. The RNN is trained to put a specific output value into $\boldsymbol{o}$, and $\boldsymbol{o}$ is the only information it is allowed to send to the future.]*

## Slide 42: Networks with Output Recurrence

- Recurrent connections only from the output at time $t$ to the hidden units at time $t+1$ $\to$ **simpler, but less powerful**.
- **Lacks hidden-to-hidden recurrence** $\to$ requires that output units capture all relevant information about the past.
- Advantage: for any loss function based on comparing $\boldsymbol{o}^{(t)}$ to the target $\boldsymbol{y}^{(t)}$, all the **time steps are decoupled**.
- **Training can be parallelized:** the gradient for each step $t$ can be computed in isolation; no need to compute the output for the previous time step first, because the training set provides the **ideal value of that output** $\to$ **Teacher forcing**.

## Slide 43: Teacher Forcing

*[Figure: side-by-side. **Left (train time):** at step $t$, the *correct* target $y^{(t-1)}$ is fed as input into $h^{(t)}$ (via $W$); $h^{(t)}$ produces $o^{(t)}$ which is compared to $y^{(t)}$ via $L^{(t)}$. **Right (test time):** the true output is unknown, so the model's own previous output $o^{(t)}$ is fed forward into $h^{(t+1)}$ via $W$ as a surrogate. Takeaway: training is fast and parallel; deployment introduces a train-test mismatch ("exposure bias") because cumulative prediction errors are not seen at training time.]*

## Slide 44: Sequence-to-sequence architectures

- So far the RNN maps an input to an output sequence of the **same length**.
- **What if these lengths differ?** $\to$ speech recognition, machine translation, etc.
- The input to the RNN is called the **context**. We want to produce a representation of this context, $C$: a vector summarizing the input sequence $X = (\boldsymbol{x}^{(1)}, \dots, \boldsymbol{x}^{(n_x)})$.
- Approach proposed in [Cho et al., 2014]:
  1. **Encoder** processes the input sequence and emits the context $C$, as a (simple) function of its final hidden state.
  2. **Decoder** generates the output sequence $Y = (\boldsymbol{y}^{(1)}, \dots, \boldsymbol{y}^{(n_y)})$.
- The two RNNs are **trained jointly** to maximize the average of $\log P(Y \mid X)$ over all the pairs of $x$ and $y$ sequences in the training set.
- The **last state $h_{n_x}$ of the encoder RNN** is used as the representation $C$.

## Slide 45: Sequence-to-sequence architectures (diagram)

*[Figure: Goodfellow, Bengio, Courville (Deep Learning, MIT Press 2017), Fig 10.12. Two boxes stacked vertically. **Encoder (top):** chain of hidden states reading inputs $\boldsymbol{x}^{(1)}, \boldsymbol{x}^{(2)}, \dots, \boldsymbol{x}^{(n_x)}$, ending in a final hidden state that emits the context $C$. **Decoder (bottom):** chain of hidden states all conditioned on $C$ (arrows from $C$ into every decoder step) producing $\boldsymbol{y}^{(1)}, \boldsymbol{y}^{(2)}, \dots, \boldsymbol{y}^{(n_y)}$, with each emitted symbol fed into the next step.]*

## Slide 46: Sequence-to-sequence — Machine translation

*[Figure: French-to-English translation example for "il m' a entarté" → "he hit me with a pie". Top-left: word alignment showing French "il" aligns with English "he", "m'" with "me", and "entarté" (verb meaning "to hit with a pie") fan-aligns to multiple English words "hit / with / a / pie" — annotated **"no single-word equivalent in English"**. Bottom: the encoder RNN (light blue) ingests "il m' a entarté"; its final hidden state is the **summary of the input sequence**; the decoder RNN (green) is conditioned on this summary and on the right-shifted target sequence ("\<START\> he hit me with a pie") to produce "he hit me with a pie \<END\>". Top-right: a small photo of someone being hit in the face with a pie, illustrating the verb. Takeaway: seq2seq compresses the source sentence into a single vector, and the decoder unrolls the target language from it.]*

## Slide 47: Long short-term memory (LSTM) cells

- **Theory:** RNNs can keep track of **arbitrary long-term dependencies**.
- **Practical problem:** computations in finite-precision $\to$ **gradients can vanish or explode**.
- RNNs using **LSTM units** partially solve this: LSTM units allow gradients to also **flow unchanged**. Exploding gradients may still occur $\to$ use **gradient clipping**.
- Common architectures composed of a cell and three **regulators / gates**: input, output and forget gate.
- **Variations:** gated recurrent units (GRUs) do not have an output gate.
- **Input gate** controls to which extent a new value flows into the cell.
- **Forget gate** controls to which extent a value remains in the cell.
- **Output gate** controls to which extent the current value is used to compute the output activation.

## Slide 48: Recall — RNNs

$$\boldsymbol{h}^{(t)} = \tanh(W [\boldsymbol{h}^{(t-1)}, \boldsymbol{x}^{(t)}] + \boldsymbol{b}).$$

**RNN cell** takes the current input $\boldsymbol{x}^{(t)}$ and outputs the hidden state $\boldsymbol{h}^{(t)}$ $\to$ pass to the next RNN cell.

*[Figure: classic plain-RNN "Olah-style" diagram. Each cell box contains a single yellow $\tanh$ NN layer; the previous hidden state $h^{(t-1)}$ and current input $x^{(t)}$ are concatenated and pushed through it; the result is the new $h^{(t)}$, copied both upward (output) and rightward (to next cell). Legend: yellow box = neural network layer, arrow = vector transfer, "Y"-merge = concatenate, fork = copy.]*

## Slide 49: Long short-term memory (LSTM) cells (full picture)

> **Cell states allow flow of unchanged information $\to$ helps preserving context, learning long-term dependencies.**

*[Figure: Olah-style LSTM cell. A horizontal "cell-state highway" $c^{(t-1)} \to c^{(t)}$ runs across the top, modified only by a pointwise multiplication (forget) and a pointwise addition (input). Below: four NN layers (three sigmoidal $\sigma$ and one $\tanh$) take the concatenation of $h^{(t-1)}$ and $x^{(t)}$ and produce the gate activations and candidate cell content $\tilde{c}^{(t)}$. The output $h^{(t)}$ is produced by passing $c^{(t)}$ through $\tanh$ and gating it by the output sigmoid.]*

## Slide 50: LSTM cells — Forget gate

$$\boldsymbol{f}^{(t)} = \sigma\!\left(W^f [\boldsymbol{h}^{(t-1)}, \boldsymbol{x}^{(t)}] + \boldsymbol{b}^f\right).$$

**Forget gate** alters the cell state based on the current input $\boldsymbol{x}^{(t)}$ and the output $\boldsymbol{h}^{(t-1)}$ from the previous cell.

*[Figure: same LSTM cell with the **forget-gate path highlighted in red**: $h^{(t-1)}, x^{(t)}$ enter the leftmost $\sigma$ NN layer to produce $\boldsymbol{f}^{(t)}$, which gates the incoming cell state via the leftmost pointwise multiplication on the cell-state highway.]*

## Slide 51: LSTM cells — Input gate

$$
\begin{aligned}
\boldsymbol{i}^{(t)} &= \sigma\!\left(W^i [\boldsymbol{h}^{(t-1)}, \boldsymbol{x}^{(t)}] + \boldsymbol{b}^i\right),\\
\tilde{\boldsymbol{c}}^{(t)} &= \tanh\!\left(W^c [\boldsymbol{h}^{(t-1)}, \boldsymbol{x}^{(t)}] + \boldsymbol{b}^c\right).
\end{aligned}
$$

**Input gate** decides and computes values to be updated in the cell state.

*[Figure: LSTM cell with the **input-gate path highlighted in red**: a $\sigma$ layer produces $\boldsymbol{i}^{(t)}$ and a $\tanh$ layer produces the candidate $\tilde{\boldsymbol{c}}^{(t)}$; their pointwise product is the additive update to the cell state.]*

## Slide 52: LSTM cells — Input gate (cont'd)

$$\boldsymbol{c}^{(t)} = \boldsymbol{f}^{(t)} \circ \boldsymbol{c}^{(t-1)} + \boldsymbol{i}^{(t)} \circ \tilde{\boldsymbol{c}}^{(t)}.$$

**Forget and input gate together** update the old cell state.

*[Figure: LSTM cell with the **entire cell-state update path highlighted in red**: the previous cell state is multiplied by $\boldsymbol{f}^{(t)}$ and added to $\boldsymbol{i}^{(t)} \circ \tilde{\boldsymbol{c}}^{(t)}$ to form $\boldsymbol{c}^{(t)}$.]*

## Slide 53: LSTM cells — Output gate

$$
\begin{aligned}
\boldsymbol{o}^{(t)} &= \sigma\!\left(W^o [\boldsymbol{h}^{(t-1)}, \boldsymbol{x}^{(t)}] + \boldsymbol{b}^o\right),\\
\boldsymbol{h}^{(t)} &= \tanh(\boldsymbol{c}^{(t)}) \circ \boldsymbol{o}^{(t)}.
\end{aligned}
$$

**Output gate** computes output from cell state to be sent to the next cell.

*[Figure: LSTM cell with the **output path highlighted in red**: $\boldsymbol{c}^{(t)}$ is squashed by $\tanh$ and gated by $\boldsymbol{o}^{(t)}$ (rightmost $\sigma$ layer) to give $\boldsymbol{h}^{(t)}$, which is copied both upward and rightward to the next cell.]*

## Slide 54: LSTM example — movie review

Inputs: words in a movie review.

*[Figure: a 3-step LSTM reading the tokens "best", "movie", "ever". Each token is mapped via an `Embed` block to a dense vector that feeds an `LSTM` cell; the three cells are chained left-to-right; the **final** hidden state is fed into a sigmoid output unit predicting the label "positive". Takeaway: the simplest sentiment-classification setup uses only the last hidden state as a sequence summary.]*

## Slide 55: LSTM example — refined model

*[Figure: same 3-step LSTM ("best / movie / ever"), but **all** hidden states (not just the last) are concatenated into a long red vector that feeds the sigmoid output. Takeaway: pooling over all time steps gives the classifier richer sequence information than relying on the final state alone.]*

## Slide 56: Left vs. right context

*[Figure: 5-step LSTM reading "the / movie / was / terribly / exciting" with all hidden states pooled to a sigmoid sentiment output. The cell at the word **"terribly"** is highlighted in cyan: at that position the forward LSTM has only seen "the movie was terribly" — a left context that, on its own, suggests negative sentiment — and lacks the right-context word "exciting" that flips the meaning. Takeaway: a unidirectional LSTM cannot resolve ambiguities that depend on later words.]*

## Slide 57: Bidirectional LSTM

*[Figure: 5-step bidirectional LSTM over "the / movie / was / terribly / exciting". A **forward LSTM** chain runs left-to-right (red arrows) and a **backward LSTM** chain runs right-to-left (blue arrows); at each position the forward and backward hidden states are concatenated into a cyan vector that contains both **left and right context**. Takeaway: BiLSTM resolves the "terribly exciting" ambiguity because each position's representation is informed by the entire sentence.]*

## Slide 58: Word embeddings

*[Figure: skip-gram-style autoencoder schematic. Top: the sentence "The quick brown fox jumps over the lazy dog" with **"fox"** highlighted as the focus word and "quick brown / jumps over" highlighted as its context window. Below: a bottleneck diagram — a one-hot encoded word $x$ is **encoded** into a low-dimensional latent vector $z$, then **decoded** back to predict the context words $y$ ("quick", "brown", "jumps", "over"). Takeaway: the latent space provides a **multidimensional, distributed representation of words**.]*

## Slide 59: Word embeddings (geometry)

*[Figure: 3-D scatter of zero-mean unit word vectors on a sphere. Axes labeled **Royalty**, **Gender**, **Age**. Words plotted: child, infant, boy, girl, man, woman, grandfather, king, queen, monarch, prince, princess. Visible regularities: gender separates man/woman, boy/girl, prince/princess; age separates child/man/grandfather; royalty separates king/queen/prince/princess from man/woman/boy/girl. Takeaway: linear directions in embedding space encode interpretable semantic dimensions. Source: <https://www.cs.cmu.edu/~dst/WordEmbeddingDemo/tutorial.html>.]*

## Slide 60: (Simple) neural Language Models

Example sentence: "As the proctor started the clock, **the students opened their** ......"

The first part is **ignored**; only a **fixed window** "the students opened their" feeds the network.

- **Input layer:** the four context words $x^{(1)}, x^{(2)}, x^{(3)}, x^{(4)}$.
- **Word embeddings:** context-specific representation of words (matrix $W$).
- **Hidden layer:** enables flexible (nonlinear) mappings (matrix $U$).
- **Output layer:** probability distribution over the next word (e.g. *books*, *laptops*, *exams*).

*[Figure: feedforward LM. Four one-hot input words → four embedding blocks → a hidden layer (red dots) → softmax output histogram peaking at "books", "laptops", "exams" along the vocabulary axis from "a" to "zoo".]*

## Slide 61: (Simple) neural Language Models — limitations

**Improvements over $n$-gram:**

- No sparsity problem.
- Don't need to store all $n$-grams.

**Remaining problems:**

- Fixed window is too small.
- Enlarging the window enlarges $W$.
- Window never large enough.
- $\boldsymbol{x}^{(1)}$ and $\boldsymbol{x}^{(2)}$ are multiplied by **completely different weights** in $W$ $\to$ no symmetry in how the inputs are processed.

> **We need an architecture that can process any-length input.**

## Slide 62: Recurrent neural language models

Example: "...started the clock, the students opened their ......" — **arbitrary window**.

- **Input layer:** any number of word tokens $x^{(1)}, x^{(2)}, \dots$.
- **Word embeddings $\boldsymbol{e}^{(t)} = E\boldsymbol{x}^{(t)}$** (shared embedding matrix $E$).
- **Hidden layer:** $\boldsymbol{h}^{(t)} = \sigma(W_h \boldsymbol{h}^{(t-1)} + W_e \boldsymbol{e}^{(t)})$ (shared weights $W_h, W_e$ across time).
- **Output layer:** softmax over the vocabulary giving $P(x^{(t+1)} \mid x^{(t)}, \dots, x^{(1)})$.

*[Figure: unrolled RNN-LM reading ", the students opened their" and producing a distribution over the next word peaking at "books", "laptops", "exams". $E$ embeds tokens, $W_e$ projects embeddings into the hidden state, $W_h$ is the recurrent weight, $U$ produces logits.]*

## Slide 63: RNN advantages and disadvantages

**RNN Advantages:**

- Can process any-length input.
- Computation for step $t$ can (in theory) use information from many steps back.
- Model size doesn't increase for longer input.
- Same weights applied at every time step $\to$ symmetry in how inputs are processed.

**RNN Disadvantages:**

- Recurrent computation is slow (backprop through time).
- **Vanishing gradient problem:** in practice, difficult to access information from many steps back. Partial solution: use LSTMs.
- Difficult to store all relevant context information in the last hidden state.

> **Potential improvements:** include attention mechanism, replace recurrent structure by a "parallel" approach $\to$ **transformers** (see last chapter).

## Slide 64: Recurrent neural language models — Training

Get a **big corpus of text** (= a long sequence of words $\{\boldsymbol{x}^{(1)}, \dots, \boldsymbol{x}^{(T)}\}$). For every step $t$: predict the next word and compare with the actual next word via a **loss function**. The averaged loss is minimized during training.

*[Figure: unrolled RNN reading "the / students / opened / their / exams / ." and predicting at every step the next word ("students" then "opened" then "their" then "exams" then "." then "Then" ...). Each step has its own per-step loss $l^{(t)}$ comparing prediction to ground truth; total loss is the time-average. The chain continues into a faded "Then , ..." section showing that training proceeds through the entire corpus.]*

## Slide 65: Recurrent neural language models — Generating new text

*[Figure: same architecture run in **generation mode**. Starting from a `<START>` token plus the seed word "every", at each step the model samples (or argmaxes) a word from its output distribution and **feeds that sampled word back** as the next step's input (blue arrows). The generated sequence reads "every / generated / word / is / next / step's / input" — i.e. the model is sampling its own continuation autoregressively.]*

## Slide 66: Recurrent neural language models — examples

*[Figure: two side-by-side photos illustrating data sources for two RNN-LM demos. **Left:** official portrait of Barack Obama → an RNN trained on Obama speeches (<https://medium.com/@samim/obama-rnn-machine-generated-political-speeches-c8abd18a2ea0>). **Right:** Platform 9¾ at King's Cross with the Harry Potter logo → an RNN trained on Harry Potter (<https://medium.com/deep-writing/harry-potter-written-by-artificial-intelligence-8a9431803da6>). Decorative — illustrates corpora used in popular RNN-LM demos.]*

## Slide 67: Evaluating Language Models

The standard evaluation metric for language models is **perplexity**:

$$\operatorname{perplexity} = \underbrace{\prod_{t=1}^{T}\left(\frac{1}{P_{\text{LM}}(\boldsymbol{x}^{(t+1)} \mid \boldsymbol{x}^{(t)}, \dots, \boldsymbol{x}^{(1)})}\right)}_{\text{Inverse probability of corpus, according to LM}}^{\overbrace{1/T}^{\text{Normalized by \#(words)}}}.$$

> **Lower perplexity is better.**

RNNs have greatly improved perplexity:

| Model | Perplexity |
|---|---|
| Interpolated Kneser–Ney 5-gram (Chelba et al., 2013) | 67.6 |
| RNN-1024 + MaxEnt 9-gram (Chelba et al., 2013) | 51.3 |
| RNN-2048 + BlackOut sampling (Ji et al., 2015) | 68.3 |
| Sparse Non-negative Matrix factorization (Shazeer et al., 2015) | 52.9 |
| LSTM-2048 (Jozefowicz et al., 2016) | 43.7 |
| 2-layer LSTM-8192 (Jozefowicz et al., 2016) | 30 |

Source: <https://engineering.fb.com/2016/10/25/ml-applications/building-an-efficient-neural-language-model-over-a-billion-words/>

## Slide 68: Interpretability in deep learning models

Deep neural networks are **accurate** but **difficult to understand**.

> **Can we directly optimise deep models for interpretability?** (M. Wu, M. C. Hughes, S. Parbhoo, M. Zazzi, V. Roth, F. Doshi-Velez, AAAI 2018.)

*[Figure: generic deep MLP — 2 input units, 4 hidden columns of 5 fully-connected units, 2 output units — re-used as a visual cue for "complex/opaque" deep model.]*

## Slide 69: Methods for Interpretability

> **Most methods try to interpret trained models.**

*[Figure: three panels showing the dominant post-hoc interpretability families. **Left (Selvaraju et al., 2017 — Grad-CAM):** image-captioning explanations and DenseCap comparisons — heatmaps overlaid on photos highlight which pixels drove captions like "A group of people flying kites on a beach" or "A house with a green roof". **Right (Olah et al., 2017 — feature visualization):** dataset examples vs. optimization-based visualizations of single neurons (e.g. *mixed4a, Unit 6* responds to baseball stitches **or** stripes; another unit responds to animal faces **or** snouts), showing that "what a neuron actually detects" can be ambiguous. **Bottom (Ribeiro et al., 2017 — LIME):** an opaque model predicts "Flu" from features (sneeze, weight, headache, no fatigue, age); a local explainer LIME highlights the few features (sneeze, headache, no fatigue) that locally drove the prediction so a human can review it.]*

## Slide 70: Small Trees are interpretable

- Decisions may be **simulated**.
- Decisions may be understood directly in terms of feature space.
- **Average path length:** cost of simulating an average example.
- But decision trees produce **less accurate predictions**.

> **Can we optimise a neural network to be interpretable and accurate?**

*[Figure: small medical decision tree. Root: "Blood pressure > 91?" — False → "High risk"; True → "Age > 62.5?" — False → "Low risk"; True → "Tachycardic?" — True → "High risk"; False → "Low risk". Average path length is small (≤ 3) so a clinician can simulate any prediction in their head.]*

## Slide 71: RNNs (set-up for tree regularisation)

- Time-series data: $N$ sequences, $T_n$ timesteps each, binary outputs.
- Train a **recurrent neural network (RNN)** with loss

$$\lambda\, \psi(W) + \sum_{n=1}^{N}\sum_{t=1}^{T_n} \operatorname{loss}\!\left(y_{nt}, \hat{y}_{nt}(x_{nt}, W)\right),$$

where $\psi$ is a regularizer (e.g. $L_1$ or $L_2$) and $\lambda$ is a regularization strength.

*[Figure: same general RNN circuit + unfolded chain as Slide 39, reused here to remind the reader of the model class to be regularised.]*

## Slide 72: Tree Regularisation for Interpretability

- Pass the training data $X$ through the RNN to make predictions $\hat{\boldsymbol{y}}$.
- Train a decision tree (DT) on $(X, \hat{\boldsymbol{y}})$ to try to match the RNN predictions.

> **At any point in the optimization, approximate the partially trained RNN with a simple DT.**

*[Figure: pipeline diagram. **Step 1 — Data $(X, y)$** flows into **Step 2 — RNN** (compact circuit with weights $W$). **Step 3 — Predict $\hat{y}$** produces a 2-D scatter of RNN predictions. **Step 4 — Train tree on $(X, \hat{y})$** outputs a small decision tree mimicking the RNN.]*

## Slide 73: Tree Regularisation for Interpretability (loss)

- Use the **average path length** of the DT to constrain predictions.
- Interpretation: the **cost for a human to simulate the average example**.
- Redefine loss function:

$$\lambda \sum_{n=1}^{N}\sum_{t=1}^{T_n} \operatorname{pathlength}(x_{nt}, \hat{y}_{nt}) + \sum_{n=1}^{N}\sum_{t=1}^{T_n} \operatorname{loss}\!\left(y_{nt}, \hat{y}_{nt}(x_{nt}, W)\right).$$

*[Figure: pipeline. The tiny decision tree from Slide 70 is annotated with per-leaf path lengths (1, 2, 3); a `count` step averages them across all training examples to give a scalar (e.g. 2.1) which is plugged into the regularised RNN loss as $\Psi(W) = 2.1$ in place of an ordinary $L_1/L_2$ regularizer.]*

## Slide 74: Optimizing a Surrogate of the Tree

But DTs aren't differentiable $\to$ use a **surrogate network** to mimic the tree.

- **Given fixed surrogate MLP**, optimize $W$ via gradient descent.
- **Given fixed $W$**, find the best surrogate MLP.

*[Figure: pipeline showing the alternation. Top row: RNN (parameters $W$) → `train` → decision tree → `count` → average path length $\approx 2.1$. Bottom row: a **Surrogate MLP (approx. tree)** that is differentiable and outputs an estimate $\approx 2.2$ of the same average path length, which can be back-propagated into $W$. The two are alternated until convergence.]*

## Slide 75: Toy dataset

- Parabolic decision function $y = 5(x - 0.5)^2 + 0.4$.
- Points above the parabola are positive, points below negative.
- **Tree regularization produces axis-aligned boundaries.**

*[Figure (multi-panel): dataset and learned decision boundaries under three regularizers across a sweep of strengths.

- **Dataset (left):** scatter on $[0,1]^2$ with red points above the parabola (positive) and yellow below (negative). The true parabola is overlaid in black with grey margin.
- **L1 sweep (top row, 5 panels):** at $\lambda = 0.0005, 0.002, 0.0025, 0.0035, 0.004$ the learned decision boundary deforms from a noisy curve close to the parabola to an essentially linear cut at the strongest regularization — i.e. L1 collapses the model.
- **L2 sweep (middle row):** at $\lambda = 0.05, 0.8, 0.9, 1.0, 1.30$ the boundary stays curvy and irregular at moderate strengths and degenerates to a linear cut only at the largest $\lambda$.
- **Tree-reg sweep (bottom row):** at $\lambda = 0.01, 100, 700, 9500, 12000$ the boundary becomes increasingly **axis-aligned and rectangular**, eventually a clean rectangular envelope around the parabolic positive region — exactly the shape a small decision tree would produce.

Takeaway: tree regularization induces axis-aligned, tree-friendly boundaries that L1/L2 do not.]*

## Slide 76: Results — High Accuracy Predictions

> **Better performance in high-regularization (human-simulatable) regimes.**

*[Figure: AUC (test) vs. average path length on the toy dataset, four curves: MLP (L1), MLP (L2), MLP (Tree), Decision Tree. All methods reach AUC $\approx$ 0.95–1.0 at large path lengths (low regularization). Crucially, in the **low-path-length regime ($\leq 5$, simulatable)** the **MLP (Tree)** curve climbs much faster than L1/L2, hitting AUC $\approx$ 0.85 already at path length 1.5; L1, L2, and the plain decision tree reach the same AUC only around path length 5–7. Takeaway: tree-regularized MLPs are more accurate than L1/L2 MLPs and plain decision trees when constrained to be human-simulatable.]*

## Slide 77: Real-world Data — Sepsis (Johnson et al. 2016)

- Time-series data for 11 k septic intensive-care-unit (ICU) patients.
- 35 hourly features: respiration rate (RR), blood oxygen levels (paO2) etc.
- Binary outcome: whether ventilation was used.

*[Figure: AUC (test) vs. average path length, four curves: GRU (L1), GRU (L2), GRU (Tree), Decision Tree. At path length $\approx$ 3–4 all three GRU variants jump to AUC $\approx$ 0.88, while the decision tree only reaches AUC $\approx 0.55$ in the same regime and tops out around 0.76 at path length $\geq 10$. The GRU (Tree) curve reaches good AUC at the shortest path lengths (around 3.5) — i.e. interpretable **and** accurate. Takeaway: on real ICU data, tree regularization yields models that are both human-simulatable and clinically performant.]*

## Slide 78: Sepsis — Mechanical Ventilation tree

> **Important features (FiO2, RR, CO2, paO2) are medically valid.**

*[Figure: small decision tree extracted from the tree-regularised GRU on the Sepsis cohort, predicting mechanical-ventilation ON/OFF. Root split: GCS ≤ 13.998 (Glasgow Coma Scale) — True → mechvent OFF (large clean leaf, 67 874 cases). False side branches further on FiO2_100 ≤ 37.002, then either CO2_mEqL ≤ 31.131 (giving a clean mechvent ON leaf of 12 674) or, further down, FiO2_100 ≤ 46.663 followed by a refinement on RR ≤ 19.136 and CO2_mEqL ≤ 27.007, with a deepest split on paO2 ≤ 112.252 separating mechvent ON (885 / 541) from OFF (445 / 644). Takeaway: the splits the tree-regularised model picks line up with established clinical reasoning around oxygenation, ventilation rate and CO₂.]*

## Slide 79: Real-world Data — EuResist (Zazzi et al. 2012)

- Time-series data for 50 k patients diagnosed with HIV.
- Time steps: 4–6-month intervals (hospital visits).
- **40 input features** (blood counts, viral load, viral genotype, etc.).
- **15 output features** (viral-load reduction, adherence issues, etc.).
- The average sequence length is 14 steps.

*[Figure: electron micrograph of HIV virions (HR Gelderblom et al., Virology 1987) — decorative, anchors the EuResist case study.]*

## Slide 80: EuResist — Poor-Adherence tree

(Langford et al. 2007; Socas et al. 2011): **high baseline viral loads** $\to$ faster disease progression $\to$ need multiple drug cocktails $\to$ harder for patients to adhere to prescription.

*[Figure: decision tree extracted from the tree-regularised model predicting **Poor Adherence** ON/OFF. Root split: Baseline VL ≤ 45.68 → Poor Adherence OFF (146 / 3 524, clean leaf). False side: Baseline VL ≤ 900 486.29 → further splits on Number of prior treatment lines < 4.0 (giving Poor Adherence OFF in the 27 262 / 21 472 leaf and ON in the 2 279 / 9 799 leaf), or, on the high-VL branch, Baseline CD4 < 216.94 → ON (1 647 / 467) vs. further splits on Age < 38.0, Sex ≤ 0.5, IDU ≤ 0.5 producing a finer-grained adherence prediction. Takeaway: the splits the model picks (baseline VL, prior-treatment-line count, CD4, age, sex, IV-drug-use) are exactly the clinically established adherence risk factors.]*

## Slide 81: Summary of Tree Regularisation

> Regularise deep models so that they have **high accuracy and low complexity**. Axis-aligned decision boundaries that are **easy to interpret and explain decisions**. Decision trees that make faithful predictions and can be used to **personalise therapies**.

*[Figure: same training-pipeline schematic as Slide 74 — RNN (with weights $W$) → trained decision tree → average path length 2.1; surrogate MLP approximates the same path length 2.2; given a fixed surrogate MLP, $W$ is optimised via gradient descent.]*
