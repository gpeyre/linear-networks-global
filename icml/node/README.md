# Linear ResNets and neural ODEs

Run `make -C icml/node` at the repository root for the standalone
extract (`nodes.pdf`), or `make -C icml` for the whole article.
Both use the same section and proof files.

- `../sections/resnets.tex`: model, normalized gradient, conditional
  rate at finite and continuous depth, and deterministic failure.
- `section.tex`: generic boundedness and uniform transfer to deep stacks.
- `proofs/conditional.tex` and `proofs/transfer.tex`: depth-dependent
  estimates and the proof of transfer under weak initialization convergence.
- `proofs/direct-guide.tex`: route through the longer proof of generic
  boundedness. The remaining files follow the order in `appendices.tex`.

The trainable object is a square matrix per layer (a matrix curve in
continuous depth). Time is normalized using the depth-averaged Frobenius
inner product. The conditional rate assumes a smooth PL endpoint loss;
the generic theorem uses squared loss to a fixed target with positive
determinant. The depth threshold and common path bound may depend on the draw.
