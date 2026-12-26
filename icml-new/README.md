# Generic Global Convergence of Linear ResNets and Neural ODEs

[Read the paper](paper.pdf) or open the [LaTeX source](paper.tex).
This directory is self-contained. Run the commands below from here.

[Theorem 2.1](sections/result.tex) establishes almost-sure exponential
convergence from a smooth Gaussian initialization. One draw works for
the neural ODE and all sufficiently deep linear residual networks at
small inertia. The thresholds and rate can depend on the draw.

[Section 3](sections/reduction.tex) reduces the proof to boundedness of
the neural ODE trained by gradient flow. [Section 4](sections/collapse.tex)
proves this boundedness almost surely. [Section 5](sections/numerics.tex)
illustrates how perturbations restore convergence for a half-turn and
compares predictions at different depths and inertias.
The [appendix guide](appendix/guide.tex) links to the detailed proofs.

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
