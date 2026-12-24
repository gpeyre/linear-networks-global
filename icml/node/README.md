# Linear ResNets and neural ODEs

Run `make -C icml/node` at the repository root for the standalone
extract (`nodes.pdf`), or `make -C icml` for the whole article.
Both use the same section and proof files.

- `../sections/resnets.tex`: model, normalized gradient, conditional
  rate, transfer to large depths, and deterministic failure.
- `section.tex`: generic convergence for radial PL losses, uniform
  approximation, and a strongly convex counterexample to general PL.
- `proofs/conditional.tex` and `proofs/transfer.tex`: depth-dependent
  estimates, weak convergence of initializations, and the change of
  training time for radial losses.
- `proofs/direct-guide.tex`: route through the longer proof of generic
  boundedness. The remaining files follow the order in `appendices.tex`.

The trainable object is a square matrix per layer (a matrix curve in
continuous depth). Time is normalized using the depth-averaged Frobenius
inner product. The conditional rate assumes a smooth PL endpoint loss;
the generic theorem additionally assumes radial symmetry about a fixed
target with positive determinant. Radial training follows the squared-loss
trajectory at a different speed. The depth threshold and common path
bound may depend on the draw.
