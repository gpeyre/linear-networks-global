# Linear ResNets and neural ODEs

Run `make -C icml/node` at the repository root for the standalone
extract (`nodes.pdf`), or `make -C icml` for the whole article.
Both use the same section and proof files.

- `../sections/resnets.tex`: model, normalized gradient, conditional
  rate, transfer to large depths, and deterministic failure.
- `section.tex`: monotone Gram losses, the deterministic capture
  test, generic convergence and uniform approximation.
- `proofs/gram.tex`: gradient representation, regression examples,
  exclusion of corank-one limiting levels and a strongly convex
  counterexample showing why the PL inequality alone is insufficient.
- `proofs/total-collapse.tex`: normalized dynamics and the nullity
  of total collapse for analytic monotone Gram losses.
- `proofs/conditional.tex` and `proofs/transfer.tex`: depth-dependent
  estimates, weak convergence of initializations, and the change of
  training time for radial losses.
- `proofs/direct-guide.tex`: route through the longer proof of generic
  boundedness. The remaining files follow the order in `appendices.tex`.

The trainable object is a square matrix per layer (a matrix curve in
continuous depth). Time is normalized using the depth-averaged Frobenius
inner product. The conditional rate assumes a smooth PL endpoint loss;
the generic theorem fixes a target of positive determinant. It covers
real-analytic monotone Gram losses in dimension two and radial PL
losses in every dimension. For the latter, changing training time
reduces the analysis to squared loss. The rate and depth threshold
may depend on the draw. Generic convergence for nonradial monotone
Gram losses in higher dimensions remains open.
