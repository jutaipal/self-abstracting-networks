# A matrix of the bends learned by a ReLU layer

Write a scalar prediction as

$$
f(x)=c+\ell^\top x+\sum_j a_j [u_j^\top x-t_j]_+,\qquad \|u_j\|=1.
$$

For a nonzero incoming column $w_j$, bias $b_j$ and outgoing weight $v_j$, take $u_j=w_j/\|w_j\|$, $a_j=v_j\|w_j\|$ and $t_j=-b_j/\|w_j\|$. A constant unit can go in the intercept. Let $U$ contain the columns $u_j$ and $\phi$ be the standard Gaussian density.

## The operation

$$
M=U\,\mathrm{diag}(a_j\phi(t_j))\,U^\top.
$$

A hidden unit votes for its **axis** with strength proportional to its signed output and the density of examples at its bend. Aligned votes add. Opposite effects can cancel. The operation uses the trained weights alone. Positive rescaling, permuting hidden units, splitting one unit into copies with the same combined output weight, or adding an affine function all leave $M$ unchanged. Reversing both the direction and threshold changes a hinge by a linear function plus a constant, so the axis rather than its orientation is the natural object.

## Proof and recovery conditions

Define $g(m)=\mathbb E[f(m+Z)]$ for $Z\sim N(0,I)$. A unit contributes $a_j [s\Phi(s)+\phi(s)]$, with $s=u_j^\top m-t_j$ and $\Phi$ the Gaussian CDF. Differentiating twice gives $a_j\phi(s)u_j u_j^\top$. Thus $M=\nabla^2g(0)$. This is the Hessian **after Gaussian smoothing**. The ordinary pointwise Hessian of a ReLU network vanishes away from its bends.

For orthogonal directions and distinct nonzero signed eigenvalues, each nonzero eigenvector is a true direction up to sign. If $z$ is one such unit eigenvector and $Mz=\lambda z$, the next derivative yields

$$
\frac{\nabla^3g(0)[z,z,z]}{\lambda}
=\frac{\sum_j a_j t_j\phi(t_j)(z^\top u_j)^3}{\lambda}.
$$

For one hinge per direction, the ratio is the threshold in the chosen orientation. Dividing $\lambda$ by the density at that threshold gives its amplitude. The affine part can be fitted separately. This exactly reconstructs that restricted function up to the affine term. The identity describes the function already learned, which can have the wrong thresholds. The numerical `analytic` control clips ratios to ±2.5.

**Limits.** Equal eigenvalues give an arbitrary basis of the tied subspace. With nonorthogonal directions, eigenvectors generally mix mechanisms. With several bends on one axis, the ratio only summarises their weighted locations. For example $[x-t]_+-[-x-t]_+$ with $t>0$ is nonlinear and has zero $M$. No single centred second moment can recover it. The Gaussian assumption is for the chosen probe distribution. Whether its curvature is useful under the actual input distribution is a separate question.

## What distinguishes training first from going straight to the data?

Differentiating the Gaussian density instead gives $M=\mathbb E[(ZZ^\top-I) f(Z)]$. An affine function contributes zero. This motivates a strong control that replaces $f(Z)$ with the observed labels after fitting out affine effects, then uses the same axis search and refit. The empirical residuals are sample dependent. Training first may denoise that moment, but may also bias it or cost more. It cannot create additional observations.

This uses established ideas from [Li's principal Hessian directions](https://doi.org/10.1080/01621459.1992.10476258) and [shallow network identification via derivatives](https://arxiv.org/abs/1804.01592). The experiment asks when the trained layer provides a useful starting point for revising itself. It makes no priority claim about Hessian methods.
