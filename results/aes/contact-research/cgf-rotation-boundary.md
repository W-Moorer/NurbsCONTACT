# Which applied impulses reverse the next rotation?

## Proposed contribution

For a mechanism that can translate along a guide and rotate about an eccentric axis, we derive the boundary in applied-impulse space at which the next angular velocity crosses a prescribed value. For frozen, frictionless, piecewise-affine compliant contact, this boundary has a piecewise-polynomial parametrization of linear size. After construction, a query returns the complete range of critical angular impulses over an interval of linear impulses and an input attaining each extreme. This lets a motion editor determine whether any admissible input reverses rotation, including reversals missed by checking the two endpoints.

## Inputs and output

Take a single frozen implicit step of length \(h>0\). Use generalized velocity \(v=(u,\omega)\), a pure translation and a rotation about a fixed instantaneous axis, and a symmetric positive-definite mass matrix \(M\). A known momentum offset from the incoming state and known external forces is absorbed into the input coordinates \(b,q\). They denote the total generalized driving momenta, respectively linear and angular. To obtain the applied impulses alone, subtract this known offset. The contact model on each planar triangle \(T_i\) has affine initial pressure \(p_{0i}(x)\), constant \(\kappa_i=hg_i>0\), and normal velocity \(a_i u+\ell_i(x)\omega\). Here \(a_i\) is the projection of the translation direction onto the face normal and \(\ell_i(x)\) is the signed normal moment arm, affine on the face. Face normals may differ. Patches may be asymmetric, disconnected and heterogeneous. The pressure is \(p_i=[p_{0i}-\kappa_i(a_i u+\ell_i\omega)]_+\).

The output is the sign of the **converged** angular velocity relative to a target \(s\), usually zero. For interval inputs it also gives actual witnesses on either side, when both outcomes are attainable.

## Why the boundary determines the converged motion

Define the unloaded objective before subtracting the driving momenta,

\[
\Psi(v)=\tfrac12v^\top Mv+
h\sum_i\int_{T_i}\frac{[p_{0i}-\kappa_i(a_i u+\ell_i\omega)]_+^2}{2\kappa_i}\,dA .
\]

The implicit step is the unique minimizer of \(\Psi(v)-bu-q\omega\). Its momentum equation is \(\nabla\Psi(v)=(b,q)\). On the target line let \((B(u),C(u))=\nabla\Psi(u,s)\). Written out,

\[
B=M_{uu}u+M_{u\omega}s-h\sum_i a_i\int_{T_i}p_i\,dA,\qquad
C=M_{\omega u}u+M_{\omega\omega}s-h\sum_i\int_{T_i}\ell_i p_i\,dA .
\]

Strong convexity gives \(B(u_2)-B(u_1)\ge M_{uu}(u_2-u_1)\) for \(u_2>u_1\). Hence \(B\) increases onto the real line and \(q_c(b)=C(B^{-1}(b))\) is single-valued. At load \((b,q_c)\) the implicit solution is \(v_c=(B^{-1}(b),s)\). At load \((b,q)\) call it \(v_q\). Subtract the two momentum equations and take their inner product with \(v_q-v_c\). Then

\[
(q-q_c)(\omega_q-s)\ \ge\ (v_q-v_c)^\top M(v_q-v_c).
\]

For unequal loads the right-hand side is positive. This proves the sign test on either side of the curve. The same sign argument applies to a freely coupled strongly convex normal-contact step with more coordinates if all momenta except the queried angular impulse are held fixed and the constrained equilibrium is solved. The fast construction below uses one remaining translational coordinate.

## Building and querying the entire curve

1. Fix \(s\). A vertex changes pressure sign at \(u=(p_{0i}-\kappa_i\ell_i s)/(\kappa_i a_i)\) if \(a_i\ne0\). A triangle produces at most three finite breakpoints. If \(a_i=0\), its pressure is independent of \(u\) on the target line and its moments can be integrated once.
2. Between successive vertex events on one face the pressure gradient in space is fixed. Intersections of the zero-pressure line with a crossed edge therefore move affinely in \(u\). Triangulate the loaded subpolygon symbolically within this interval. Each subtriangle area is at most quadratic in \(u\), its vertex pressures are at most linear, and its vertex moment arms are at most linear. Integrating the affine pressure gives degree at most three. Integrating its product with the moment arm gives degree at most four, since the fixed reference-triangle moments of barycentric products are constants. This construction uses the open intervals and continuity at endpoints. Equal vertex values, parallel edges and spatially constant pressures are handled by grouping coincident events and omitting zero-length intervals.
3. Each triangle thus produces a constant number of polynomial coefficient changes. Sort and accumulate the changes to obtain \(B,C\) on at most \(3N+1\) intervals for \(N\) triangles. Store the increasing values of \(B\) at the knots. For each segment precompute the minimum and maximum of \(C\) and their locations, checking its endpoints and the real roots of \(C'\) in the segment. Store these extrema with witnesses in a range-query tree. The two unbounded end segments can be handled directly for finite queries. Construction costs \(O(N\log N)\) operations and \(O(N)\) storage.
4. For any finite \([b_-,b_+]\), binary-search the two endpoint segments and invert \(B\) there. This requires at most two monotone polynomial roots of degree at most three. Use the stored extrema on complete interior segments and evaluate the two partial end segments, including stationary points in their query subintervals. This costs \(O(\log N)\) per interval in the fixed-degree real-arithmetic model. Let the resulting attainable critical impulses be \(q_{\min},q_{\max}\). For independently varying \(q\in[q_-,q_+]\), positive rotation relative to \(s\) is possible exactly when \(q_+>q_{\min}\), and negative rotation exactly when \(q_-<q_{\max}\). A tie is attainable exactly when the two closed intervals overlap. The attaining \(u\)'s give witness linear momenta \(b=B(u)\).

The representation is parametric in \(u\). Its graph as a function of \(b\) need not itself be polynomial. Reusing the table requires the same geometry, pressure law, mass matrix, step and target speed. Fixed-precision speed, coefficient conditioning near close knots, and certified sign decisions in floating point remain implementation questions. Near equality, interval root isolation or exact predicates would be appropriate. A single forward step usually provides too few queries to amortize construction.

## An interior reversal that endpoint checks miss

Use normalized units with \(h=\kappa_i=M_{uu}=M_{\omega\omega}=1\), \(M_{u\omega}=0\), and \(s=0\). Take two finite pads of unit area. Their initial uniform pressures are 1 and 2 and their mean signed moment arms are \(-2\) and \(+1\), respectively. Both normals align with the allowed translation. These are ordinary finite support areas and their outlines may differ. At the target velocity the pressures are constant on each pad, so their mean arms give the exact moments. Away from the target the method still refers to the fully distributed implicit solution.

\[
B(u)=u-[1-u]_+-[2-u]_+,\qquad
C(u)=2[1-u]_+-[2-u]_+ .
\]

On \(0\le u\le1\), \((B,C)=(3u-3,-u)\). On \(1\le u\le2\), \((B,C)=(2u-2,u-2)\). Thus the exact critical angular impulse at \(b=-3,0,2\) is \(0,-1,0\), respectively. For \(q=-1/2\), both ends of the input interval predict negative angular velocity. All \(b\in(-3/2,1)\) give positive angular velocity, and the boundary cases give zero. This is an analytic consequence of the two-pad model. The signed load range is relative to the chosen reference and can be shifted by an initial momentum offset.

![Analytic rotation boundary for the two-pad model](cgf-rotation-boundary.svg)

The same construction gives an impossibility result for a fixed sampling grid. Set \(q=-1+\varepsilon\), \(0<\varepsilon<1\). The inputs giving positive angular velocity are exactly \((-3\varepsilon,2\varepsilon)\) within the example interval. Changing the incoming linear momentum translates this window in the applied-impulse coordinate. For any predetermined finite set of samples in a nontrivial load interval, an open gap exists. Place the translated window strictly inside that gap and choose \(\varepsilon\) small enough to fit. Every sampled angular velocity can then be negative while positive velocities remain attainable. This counterexample holds even with an exact forward solver at every sample. A model-aware adaptive algorithm with certified bounds is a stronger comparator and is outside this sampling argument. The centroid and the distributed model agree on the target line in the uniform-pad illustration. Its discriminating feature is the range query.

## What the closest published methods already provide

| Published capability | Consequence for the contribution |
| --- | --- |
| Masterjohn et al. map an input to the next velocity using a polygon-centroid pressure update. Castro et al. develop a convex primal step for compliant contact. | A forward solve answers a single input. For a matched reference, use the same continuous pressure law and exact face integration in the implicit solve. Our threshold theorem gives its converged direction for the whole query rectangle. The cost claim concerns repeated interval queries and excludes trajectory prediction. [Masterjohn et al.](https://arxiv.org/pdf/2110.04157) · [Castro et al.](https://arxiv.org/abs/2110.10107) |
| Hybrid forward/inverse dynamics recovers the force required to prescribe some motion coordinates while other coordinates remain free. Structural section and footing methods already construct axial-load/moment interaction curves. | A single critical reaction and the idea of a load–moment diagram are established. A strong same-model comparator prescribes the target speed, solves for the remaining velocity and integrates the pressure and its moment. The table eliminates that repeated face traversal and finds internal extrema of the one-step motion threshold. An implementation that precomputes the same weighted polynomials and range extrema inherits the same bound. [Featherstone](https://royfeatherstone.org/spatial/v1/documentation.html) · [Papanikolaou](https://doi.org/10.1016/j.compstruc.2012.02.004) · [Analytical footing capacities](https://doi.org/10.1061/%28ASCE%29GM.1943-5622.0000218) |
| Bajaj et al. accumulate univariate splines for geometric contour attributes on simplicial meshes. | The knots and geometric accumulation have direct precedent. Our derivation couples the two pressure moments to implicit momentum balance, proves the sign of the freely evolving rotation, and returns attainable impulse bounds for a whole input range. [Bajaj et al.](https://www.cs.utexas.edu/~bajaj/cvc/papers/1997/conference/00663875.pdf) |

The intended graphics task is to edit a push or an applied torque and identify all inputs that change the immediate motion. The mathematical result concerns this single-step editing query. Multi-step simulation browsing is already established and serves a broader task. The repository's force assembly presently consumes a region point, a normal, a depth and a pressure arm. Building the table would require the facet vertices, their affine preload data and the mapping from generalized velocities to each face. [Twigg & James](https://graphics.cs.cmu.edu/projects/mwb/) · [Region interface](../../../include/nurbscontact/contact_dynamics.hpp) · [Force assembly](../../../src/contact_dynamics.cpp)
