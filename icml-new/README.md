# Generic Global Convergence of Linear ResNets: ODE and SDE Limits

[Read the paper](paper.pdf) or open the [LaTeX source](paper.tex).
This directory is self-contained. Run the commands below from here.

[Section 2](sections/result.tex) states three results for squared loss. In each, a single draw gives exponential convergence to the target for the limiting model and all sufficiently deep linear ResNets, including heavy-ball training at small inertia. Rates and thresholds may depend on the draw.

- **Theorem 2.1, random target.** From zero residual weights, training succeeds for almost every orientation-preserving target in the plane. In higher dimensions the theorem applies under the alignment condition (8).
- **Theorem 2.2, smooth Gaussian initialization.** For every fixed orientation-preserving target, a smooth Gaussian perturbation of a fixed smooth profile gives almost-sure convergence. As in Theorem 2.1, the predictor error due to discretizing the neural ODE is $O(N^{-1})$.
- **Theorem 2.3, independent Gaussian layers.** For every fixed orientation-preserving target, one Brownian path couples the neural SDE and the finite networks. The depth error is $O(N^{-\theta})$ for each $0<\theta<1/2$. The endpoint $1/2$ fails almost surely even at initialization.

[Section 3](sections/reduction.tex) transfers convergence from one reference flow across depths and inertias. [Section 4](sections/collapse.tex) classifies singular limits for the neural ODE. The proofs then separate: [Section 5](sections/target.tex) varies the target, [Section 6](sections/initialization.tex) varies the smooth initial profile, and [Section 7](sections/independent.tex) studies the drift learned around a fixed Brownian realization. For non-Gaussian i.i.d. layers with the same covariance, success holds in probability as depth grows and the effective step tends to zero. [Section 8](sections/numerics.tex) illustrates the ODE results on a half-turn.

The [appendix guide](appendix/guide.tex) links to the detailed arguments, including [discrete momentum](appendix/steps.tex) and [general Gaussian covariances](appendix/completion.tex).

## Build the paper

Run `make` with a TeX distribution providing pdfLaTeX, BibTeX and
latexmk. The ICML style and the [figure](figures/half-turn.pdf) are
included. The build writes `paper.pdf` and keeps intermediate files
in `build/`. Python is only needed to regenerate the figure.

## Reproduce Figure 1

The [experiment](numerics/half_turn.py) needs no data files. The dependency
versions below were tested with Python 3.14.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r numerics/requirements.txt
make figure PYTHON=.venv/bin/python
make
```

The script checks the gradient against finite differences, recovers
the shared cosine coefficients at three depths, and tests the exact
quarter-turn time before plotting. Panel (a) integrates the two scalar
equations. Panels (b)-(d) train untied matrix layers from midpoint
samples of the truncated Gaussian series (seed 42, scale 1/4).
The number of modes increases with depth, from 7 to 23 in the figure.

Errors are maximum Frobenius distances over 801 training times in
`[0, 40]`. The depth comparison uses depth 2048 as a numerical
reference. The inertia comparison uses gradient flow at the same
depth, 64. The script prints both tables and the difference between
the depth 1024 and 2048 reference runs.
