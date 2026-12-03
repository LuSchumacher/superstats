<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/superstats-long-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="img/superstats-long-dark.svg">
  <img alt="Superstats logo" src="./img/superstats-long-light.svg">
</picture>
</div>
<br>

[![Tests](https://img.shields.io/github/actions/workflow/status/LuSchumacher/superstats/tests.yml?branch=main&style=for-the-badge&label=Tests)](https://github.com/LuSchumacher/superstats/actions/workflows/tests.yml)
[![Coverage](https://img.shields.io/codecov/c/github/LuSchumacher/superstats/main?style=for-the-badge&label=Coverage)](https://app.codecov.io/gh/LuSchumacher/superstats/tree/main)
[![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)](LICENSE)
[![Contributions Welcome](https://img.shields.io/badge/contributions-welcome-brightgreen?style=for-the-badge)](https://github.com/LuSchumacher/superstats/issues)

## What is Superstats?

Superstats is a Python library for simulation and Bayesian estimation of dynamic models with time-varying and time-invariant parameters.

The library aims to be domain-agnostic, but for now focuses on cognitive modeling. It provides users with:

- A lean API for non-stationary models: specify which parameters change across time, and how.
- A library of transition models: random walks, ARs, levy flights, jump processes, mixtures, and Gaussian processes, as well as deterministic trends such as linear, polynomial, exponential, and logarithmic.
- Built-in cognitive models, plus a plug-in interface for any simulator of your own.
- Amortized Bayesian inference built on top of [BayesFlow](https://github.com/bayesflow-org/bayesflow): train once, then quickly fit every data set.
- Diagnostics and visualization tools for every critical step in a principled Bayesian workflow.

## Conceptual overview

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./img/superstats-arch-light.svg">
  <source media="(prefers-color-scheme: light)" srcset="./img/superstats-arch-light.svg">
  <img alt="Overview graphic of superstats" src="./img/superstats-arch-light.svg">
</picture>
</div>
<br>

A superstatistical model has two levels. A **low-level observation model** $\mathcal{G}$ generates the data $x_t$ at each time step.
A **high-level transition model** $\mathcal{T}$ describes how the parameters of that model evolve:

$$\theta_t = \mathcal{T}(\theta_{0:t-1}; \eta) \qquad x_t = \mathcal{G}(x_{1:t-1}; \theta_t, \lambda)$$

Superstats trains neural estimators on simulations from generative models of this form. Let $\phi = (\eta, \lambda)$ collect the time-invariant transition hyperparameters and shared observation parameters, and let $x_{1:T}$ denote the observation sequence. Generally, we can ask for four types of posteriors covering both the time-varying trajectory $\theta_{1:T}$ and the invariant parameters $\phi$:

- **Marginal filtering (MF):** $q_{\mathrm{MF}}(\theta_{1:T}, \phi \mid x_{1:T}) = q(\phi \mid x_{1:T}) \prod_{t=1}^T q(\theta_t \mid \phi, x_{1:t})$.
- **Marginal smoothing (MS):** $q_{\mathrm{MS}}(\theta_{1:T}, \phi \mid x_{1:T}) = q(\phi \mid x_{1:T}) \prod_{t=1}^T q(\theta_t \mid \phi, x_{1:T})$.
- **Full joint filtering (JF):** $q_{\mathrm{JF}}(\theta_{1:T}, \phi \mid x_{1:T}) = q(\phi \mid x_{1:T}) \prod_{t=1}^T q(\theta_t \mid \theta_{1:t-1}, \phi, x_{1:t})$.
- **Full joint smoothing (JS):** $q_{\mathrm{JS}}(\theta_{1:T}, \phi \mid x_{1:T}) = q(\phi \mid x_{1:T}) \prod_{t=1}^T q(\theta_t \mid \theta_{1:t-1}, \phi, x_{1:T})$.

Choose `estimator="marginal"` or `estimator="joint"` and set `mode` to `"filtering"` or `"smoothing"` when constructing a `Workflow`. An estimator passed directly to `Workflow` keeps its own mode. Marginal factors are independent across time conditional on the observations and invariants. Joint factors also condition on the preceding parameter trajectory. Sharing an invariant draw can induce temporal dependence even in the marginal approximations.
See the [estimator guide](docsrc/user_guide/estimators.md) for configuration and tensor shapes.

## Install

Superstats supports Python 3.12 and 3.13 and requires BayesFlow 2.1.1 or later.

Install Superstats with pip.

```bash
pip install superstats
```

If you want the latest features, you can install from source:

```bash
pip install git+https://github.com/LuSchumacher/superstats.git@dev
```

### Deep learning backend

Per default, `superstats` installs [JAX](https://docs.jax.dev/en/latest/installation.html) on Linux/MacOS machines and [PyTorch](https://pytorch.org/get-started/locally/) on Windows machines. This is because `JAX` does not natively support GPU acceleration on Windows. You can also manually install and configure any of the three backends:

- [Install JAX](https://jax.readthedocs.io/en/latest/installation.html)
- [Install PyTorch](https://pytorch.org/get-started/locally/)
- [Install TensorFlow](https://www.tensorflow.org/install)

## Getting started

A complete workflow using a diffusion decision model whose drift rate and thresold are free to vary across time:

```python
import superstats as sup

# 1. Assume which parameters move, and how
joint_prior = sup.JointPrior(
    v=sup.transition.RandomWalk(), a=sup.transition.RandomWalk(), tau=sup.Prior(dist="halfnormal", scale=0.15), bias=0.5
)

# 2. Plug in an observation model (any simulator will do)
model = sup.Model(
    prior=joint_prior, simulator=sup.simulation.sample_ddm, missing="random", contamination="random_choice"
)

# 3. Train a neural estimator
workflow = sup.Workflow(model=model)
history = workflow.fit_online(num_steps=100, epochs=20, batch_size=16)

# 4. Fit any number of data sets
samples = workflow.sample(data=rt_data, num_samples=250)
```

It is highly recommended to use a GPU for fast training and inference. For an in-depth exposition, check out the examples below.

## Examples

| Notebook | What it covers |
|---|---|
| [Workflow demo](https://github.com/LuSchumacher/superstats/blob/main/examples/workflow_demo.ipynb) | Demonstration of full modeling workflow |
| [Marginal versus joint smoothing](https://github.com/LuSchumacher/superstats/blob/main/examples/joint_vs_marginal.ipynb) | Compact comparison of the two trajectory estimators |
| [Context and regressors](https://github.com/LuSchumacher/superstats/blob/main/examples/context_and_regression.ipynb) | Context generation and regression formulas |

More examples are always welcome. If you have an application, please consider opening a pull request.


## Contributing

Contributions are welcome. Install from source and see the [contributing guide](docsrc/contributing.md) for details.

## Reporting issues

Please open an issue on [GitHub](https://github.com/LuSchumacher/superstats/issues) for bug reports and
feature requests. For questions about the underlying inference machinery, the
[BayesFlow Forums](https://discuss.bayesflow.org/) are a good place to ask.

## Citation

If you use Superstats in your research, please cite:

```bibtex
@article{schumacher2023neural,
  title   = {Neural superstatistics for {B}ayesian estimation of dynamic cognitive models},
  author  = {Schumacher, Lukas and B{\"u}rkner, Paul-Christian and Voss, Andreas and K{\"o}the, Ullrich and Radev, Stefan T.},
  journal = {Scientific Reports},
  volume  = {13},
  number  = {1},
  pages   = {13778},
  year    = {2023},
  doi     = {10.1038/s41598-023-40278-3}
}

@article{schumacher2025validation,
  title   = {Validation and comparison of non-stationary cognitive models: A diffusion model application},
  author  = {Schumacher, Lukas and Schnuerch, Martin and Voss, Andreas and Radev, Stefan T.},
  journal = {Computational Brain \& Behavior},
  volume  = {8},
  number  = {2},
  pages   = {191--210},
  year    = {2025},
  doi     = {10.1007/s42113-024-00218-4}
}
```

## License

MIT
