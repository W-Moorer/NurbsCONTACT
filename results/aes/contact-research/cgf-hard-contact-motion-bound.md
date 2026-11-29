# A motion-error bound for a six-degree-of-freedom Coulomb contact step

**Proposed contribution.** For a frozen rigid-body contact problem, we test whether a fast velocity prediction is accurate enough to accept under the full circular Coulomb law. A kinematically separating comparison velocity bounds the unknown normal impulses. These bounds enclose the linear and angular velocity of every solution of the same discrete problem and give a one-step surface-position tolerance. Individual impulses may remain indeterminate.

## Discrete model and predictor

Write the free velocity as \(v_f\), the positive-definite mass matrix as \(M\), and the next velocity as \(v\). For one free body \(v=(V,\omega)\) has six components. Contact \(i\) has affine relative velocities \(w_{ni}(v)=a_i^\top v+b_i\) and \(w_{ti}(v)=T_iv+d_i\). The rows include the moment arm about the center of mass. Use the Euclidean disk for friction. With normal impulse \(n_i\) and tangential impulse \(t_i\), the target is

\[
M(v-v_f)=\sum_i(a_i n_i+T_i^\top t_i),\quad
0\le n_i\perp w_{ni}(v)\ge0,\quad
t_i\in-\mu_i n_i\,\partial\|w_{ti}(v)\|_2 .
\]

The disk subgradient at zero slip includes sticking. The same equations allow release, sliding, translation and rotation about any axis. They also cover contact islands by stacking the bodies' twists. The contact sites, time discretization and velocity biases are the same for the prediction audit and the reference solve.

A simple predictor solves the frictionless mass-metric projection onto \(C=\{v:w_{ni}(v)\ge0\ \forall i\}\), giving \(\hat v\) and its normal multipliers \(\hat n_i\). The theorem also accepts any \(\hat v\in C\) and any \(\hat n_i\ge0\) complementary to its normal velocities. One can always choose all \(\hat n_i=0\) for a feasible candidate, at the price of a looser bound. Choose \(s_i\in\partial\|w_{ti}(\hat v)\|_2\). At nonzero slip it is the unit slip direction. Put

\[
r_0=M(\hat v-v_f)-\sum_i a_i\hat n_i,\qquad g_i=\mu_i T_i^\top s_i.
\]

Here \(r_0=0\) at the exact frictionless projection. A solver residual alone does not establish the predictor's normal feasibility. When doing a floating-point certification, those inequalities, any multipliers used, and bounds on rounding errors must be validated.

## From a comparison motion to a bound on the true motion

**Impulse budget.** Pick a test velocity \(u\) with \(\delta_i=w_{ni}(u)-\mu_i\|w_{ti}(u)\|_2>0\) at every contact. This is a strict version of the Acary–Cadoux sufficient condition for existence of a time-step solution. Every solution \((v^*,n^*,t^*)\) obeys

\[
\sum_i\delta_i n_i^* \ \le\ E,\qquad E=\tfrac14\|u-v_f\|_M^2 .
\]

To prove this, take the inner product of the momentum equation with \(v^*-u\). The relative velocities at the true solution contribute \(-\sum_i\mu_i n_i^*\|w_{ti}(v^*)\|\le0\). The work of its impulses against the test velocities is at least \(\sum_i\delta_i n_i^*\), by the friction disks. Completing the square gives \(-(v^*-u)^\top M(v^*-v_f)=E-\|v^*-(u+v_f)/2\|_M^2\le E\). Prescribed support velocities enter through the same affine biases in both evaluations. [Acary & Cadoux, §4.3, Theorem 1](https://tripop.inrialpes.fr/people/acary/publications/Acary.Cadoux_LNACM2013.pdf)

**Velocity enclosure.** For any exact solution freeze just its normal impulses \(n^*\) as the friction capacities. Its velocity minimizes the strongly convex function

\[
\tfrac12\|v-v_f\|_M^2 + I_C(v)+\sum_i\mu_i n_i^*\|w_{ti}(v)\|_2 ,
\]

where \(I_C\) is the feasible-set indicator. The original momentum and contact equations are precisely sufficient optimality conditions for this frozen problem. At \(\hat v\), \(r(n^*)=r_0+\sum_i n_i^*g_i\) is an admissible subgradient. Strong monotonicity gives

\[
\|\hat v-v^*\|_M^2\le (\hat v-v^*)^\top r(n^*).
\]

The unknown \(r(n^*)\) belongs to the convex hull of \(r_0\) and the \(m\) vectors \(r_i=r_0+(E/\delta_i)g_i\), because the true impulses satisfy the impulse budget. Thus

\[
\|\hat v-v^*\|_M \le D,\qquad
D=\max_{r\in\{r_0,r_1,\ldots,r_m\}}\|r\|_{M^{-1}} .
\]

For an output \(l^\top v^*\), completing the square gives intervals centered at \(l^\top\hat v-\tfrac12 l^\top M^{-1}r\) with half-width \(\tfrac12\|l\|_{M^{-1}}\|r\|_{M^{-1}}\). Take the least lower and greatest upper endpoint over the same \(m+1\) vectors. The upper endpoint is convex and the lower endpoint concave in \(r\), so these extrema enclose all admissible impulses. This can certify the sign of an angular velocity even when tangential impulses partly cancel in force. For example, impulses changing by \(+0.02\) and \(-0.02\) N·s along a common tangent at locations 0.12 m apart perpendicular to that tangent leave a \(0.0024\) N·m·s couple. The rows \(T_i\) preserve both contributions.

**Cost and decision.** With a given predictor and separator the test takes one pass over \(m\) contact sites, up to constant factors, for a fixed number of outputs. For a free body one inverse mass block is used. For freely moving bodies with block-diagonal inertia, each \(g_i\) touches at most two blocks, and \(\|r_0+\alpha g_i\|_{M^{-1}}^2\) takes constant additional work after computing \(M^{-1}r_0\). The norm bound costs \(O(m+B)\) for \(B\) bodies. Articulated inverse-mass products and finding a predictor or a separator have separate costs. If the enclosure fits the motion tolerance, accept the prediction for that output. Otherwise run the same-law coupled solver. The bound can remain wide even at an exact prediction. A missing strict separator, as in an opposing clamp, also calls for the coupled solve. Per-contact force reporting requires its own accuracy criterion.

## A quantitative regime with eccentric and inclined supports

Consider a 1 kg free body with \(I=0.04\,\mathrm{kg\,m^2}\,\mathrm{Id}_3\) about its center. Let every contact be within 0.20 m of the center, have \(\mu_i\le0.20\), and have its normal within \(\arccos(0.90)\) of upward. Any number of asymmetric contacts with distinct normals is allowed. Suppose the frictionless projection requires \(\|\hat v-v_f\|_M\le0.010\,\sqrt{\mathrm{kg}}\,\mathrm{m/s}\) and all its relative slip speeds are at most \(0.040\,\mathrm{m/s}\). Both quantities are checked on the predictor. No rotational coordinate is prescribed.

Choose \(u\) by adding \(0.040\,\mathrm{m/s}\) of upward translation to \(\hat v\) against fixed or prescribed supports. The normal speed increases by at least \(0.036\,\mathrm{m/s}\), and slip speed increases by at most \(0.040\sqrt{1-0.90^2}\,\mathrm{m/s}\). Consequently \(\delta_i>0.02448\,\mathrm{m/s}\), \(E\le0.000625\,\mathrm J\), and the sum of all normal impulses is below \(0.02554\,\mathrm{N\,s}\). A unit tangent has \(\|T_i^\top s_i\|_{M^{-1}}\le\sqrt{1/1+0.20^2/0.04}=\sqrt2\) in SI units. Substitution gives \(D<0.00723\,\sqrt{\mathrm{kg}}\,\mathrm{m/s}\). In particular,

\[
\|V^*-\hat V\|<0.00723\,\mathrm{m/s},\qquad
\|\omega^*-\hat\omega\|<0.0362\,\mathrm{rad/s}.
\]

A predicted spin component of \(+0.100\,\mathrm{rad/s}\) is positive for every coupled solution. For a 10 ms step and body radius at most 0.35 m, every surface point is displaced by less than 0.20 mm relative to the fully solved step. This follows from \(h(\|\Delta V\|+R\|\Delta\omega\|)\) for center translation and the exponential rotation update from a shared initial pose. For skew matrices \(A,B\), the integral difference formula for the exponential gives \(\|\exp A-\exp B\|_2\le\|A-B\|_2\). These are analytical bounds under the stated inputs, with no timings, simulations or assumptions about the direction of the true friction impulses.

## Closest work and backend scope

| Published or current baseline | Matched comparison and remaining evidence |
| --- | --- |
| Song et al. use forward–backward–forward splitting and an inner cone QP for exact reduced Coulomb contact. | Use the same circular disk, mass, biases and zero constitutive regularization. A certified step requires zero friction-coupling solves after the predictor. A failed check pays predictor and audit costs in addition to any remaining solve. Song et al. report benchmarks for their solver. Relative wall time and the fraction of certified steps here are unmeasured. [Song et al., CGF 2026](https://doi.org/10.1111/cgf.70576) |
| Anitescu & Hart already analyze early termination and bound the error of a first fixed-point iteration. Their Theorem 7 includes the slip of an exact solution in its estimate. | The proposed bound uses a candidate, a test motion, the mass and the contact Jacobians. The estimate covers every solution of the specified circular-cone law once the separator passes. Early stopping and fixed friction capacities both have prior art. [Anitescu & Hart, §4 and Theorem 7](https://sites.pitt.edu/~gdhart/AniHa04.pdf) |
| Acary & Cadoux already establish existence from a dual-cone condition. The project's SOCCP branch already computes a natural contact residual. Castro et al.'s Lagged method uses an earlier normal load in a compliant model. | The contribution to assess is converting the strict separating motion into an impulse budget and computable six-coordinate motion bounds. The native integration point is the unregularized circular-Coulomb branch, with exact checks on the affine velocity biases. The spring–damper and SAP branches have different target laws. [Existence theorem](https://tripop.inrialpes.fr/people/acary/publications/Acary.Cadoux_LNACM2013.pdf) · [Current impulse assembly](../../../src/surface_impulse.cpp) · [Lagged model, §V.B](https://arxiv.org/pdf/2312.03908) |

This is a proposed predictor acceptance rule for a general rigid-body solver. The inexpensive certificate covers a subset of steps. General dynamics, integrator accuracy, multi-frame error, geometry discretization error, and penetration of the advanced pose have separate verification requirements.
