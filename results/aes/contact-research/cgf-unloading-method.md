# Contact forces and moments during partial unloading

## The contact response lost at the centroid

A rigid body can tilt away from a support while one edge still carries load. Freeze a planar polygon \(D\) of area \(A\) for one velocity trial. Let \(p_0(x)\) be its initial affine pressure, \(g>0\) its constant effective pressure gradient, \(h>0\) the step size, and \(v_n(x)\) the affine normal separation velocity. Use zero additional normal damping. Masterjohn et al. update pressure and apply its positive part at the face centroid \(x_D\). Consider the same predictor \(z=p_0-hg v_n\) and apply the same unilateral law \(p=[z]_+\) pointwise. Both discretizations request the normal force on the same frozen face at the same trial velocity. [Masterjohn et al., §IV, Eqs. 11–16](https://arxiv.org/pdf/2110.04157)

Let \(P=\int_D[z]_+\,dA\) and \(U=\int_D[-z]_+\,dA\). Since \(A z(x_D)=\int_D z\,dA=P-U\), the force omitted by the centroid update is exactly

\[
N_{\rm field}-N_{\rm centroid}=P-[P-U]_+=\min(P,U).
\]

The deficit is strictly positive whenever both signs occupy positive area. If \(U\ge P>0\), the centroid reports separation while the face still transmits its entire load \(P\). This identity holds for an asymmetric patch and any tilt axis. It also identifies the faces on which both updates agree in total force.

## Computing the force and moment on the original boundary

Choose an in-plane unit vector \(e\) tangent to the contours of \(z\), with any direction admissible for constant \(z\). Use coordinates \(x=o+s e+t e_\perp\), where \(e_\perp\) is \(e\) rotated by \(90^\circ\) about the face normal. For each force or moment kernel \(f\), define \(K_f(s,t)=\int_0^s f(q,t)\,dq\). With \(m\) the outward in-plane unit normal on the boundary,

\[
\int_D p f\,dA=\int_{\partial D}p(x)(e\cdot m)K_f(s,t)\,d\ell .
\]

Indeed \(p\) is constant along \(e\), including across the transition to zero pressure in the weak-derivative sense. The divergence of \(e\,pK_f\) is therefore \(pf\). This gives the stated identity componentwise. The kernels \(1\) and \(x-o\) give the total normal force and its first moment. Their primitives are \(s\) and \(\tfrac12s^2e+st e_\perp\). On each straight edge, split at any interior sign change of \(z\). The loaded intervals have polynomial integrands of degree at most three, so two Gauss points per interval suffice for these normal outputs in exact arithmetic.

For simultaneous sliding and spin, take \(o=c\), the instantaneous center of tangential motion. Write \(r=x-c\), \(v_T=\omega Jr\), where \(J\) rotates by \(90^\circ\), and use the traction \(-\mu p\,v_T/\sqrt{\|v_T\|^2+\nu^2}\) with friction coefficient \(\mu>0\) and speed regularization \(\nu>0\). For \(\omega\ne0\), let \(\sigma=\nu/|\omega|\), \(L=\sqrt{t^2+\sigma^2}\), \(Q=\sqrt{s^2+L^2}\) and \(B=\operatorname{asinh}(s/L)\). The tangential force and signed spin torque about \(c\) are

\[
F_T=-\mu\,\mathrm{sgn}(\omega)\,J\int_D p\,r/Q\,dA,\qquad
M_c=-\mu\,\mathrm{sgn}(\omega)\int_D p\,\|r\|^2/Q\,dA .
\]

Their respective kernels have primitives \(e(Q-L)+e_\perp tB\) and \(\tfrac12 sQ+(\tfrac12 L^2-\sigma^2)B\), as differentiation in \(s\) verifies. Thus every trial uses the same loaded edge intervals for the supporting force, tipping moment, sliding force and braking torque. Pure translation has a constant slip vector, so its force and torque follow from the normal load and first moment.

## An asymmetric support under tilt and spin

Take any scalene triangle of area \(A\). Let \(H\) be the altitude from vertex \(v_1\) to the opposite edge, and \(\lambda_1\) its barycentric coordinate. Set \(z=p_*(\lambda_1-\tfrac12)\), \(p_*>0\), and place the spin center \(c\) anywhere on that opposite edge. A rigid normal translation and tilt can realize this predictor from a constant preload, independently of the in-plane spin. Compare both updates on this single triangle with identical geometry, velocity and friction parameters.

The centroid has \(\lambda_1=1/3\), hence zero load and zero moment of either kind. The loaded triangle has area \(A/4\). The area density in \(\lambda_1\) is \(2A(1-\lambda_1)\), so integration gives \(N=p_*A/24\) and the pressure-weighted mean of \(\lambda_1\) is \(3/4\). The normal force consequently acts at distance \(3H/4\) from the opposite edge. Its tipping moment has magnitude \(p_*AH/32\).

For the same trial let \(R=\max_{x\in D}\|x-c\|\) and let \(x_p\) be the pressure center. Since \(Q\le\sqrt{R^2+\sigma^2}\) and \(\int p\|x-c\|^2\,dA\ge N\|x_p-c\|^2\), the braking torque satisfies

\[
|M_c|\ \ge\ \frac{9\mu N H^2}{16\sqrt{R^2+\sigma^2}}>0 .
\]

The two moments refer to different axes through the same point \(c\). One acts about the edge and the other opposes spin about the surface normal. Losing the last loaded part of this face removes both contributions from the angular-momentum update. These results quantify the load at the specified velocity trial. The converged velocity of a free body also depends on its inertia, other loads and the time step.

## Contribution and comparison at equal output

We identify exactly how much support a centroid pressure update loses during partial unloading and derive a boundary formula for the associated normal and frictional wrench. Aligning the antiderivative with a pressure contour makes the moving release line contribute zero flux. The normal moments are polynomial on loaded edge intervals, and the regularized spin and slip kernels admit analytic inner primitives.

Gunderman et al. already reduce area integration to the boundary. Their generic rule evaluates an inner numerical antiderivative at each outer node. Applied with \(m\) outer nodes and order \(q\) at each, that stage requires \(mq\) integrand samples. For the same outer nodes and pressure-contour direction, our formulas replace those samples with \(m\) primitive evaluations per kernel. The remaining work includes locating edge crossings, evaluating the primitives and controlling outer quadrature error. Explicitly clipping the loaded subpolygon and integrating it also recovers the same normal moments. Saye's high-order method can integrate over implicit subdomains without triangulating the loaded region. Chervinskiy already treats uniform-pressure friction on polygons. The operation count establishes a saving against numerical antidifferentiation, and the face example establishes an accuracy gain against one centroid. Equal-tolerance total time relative to a specialized integration method remains open. [Gunderman, Weiss & Evans](https://arxiv.org/abs/2005.07780) · [Saye](https://doi.org/10.1016/j.jcp.2021.110720) · [Chervinskiy](https://www.mathnet.ru/eng/irj189)

The proposed backend would need the polygon and its pressure coefficients at the force-assembly stage. The current soft-contact assembly evaluates slip at a representative point and applies a pressure arm to the normal load. The derivation above gives a target for that interface and an analytic reference for its outputs. [Current force assembly](../../../src/contact_dynamics.cpp) · [Region interface](../../../include/nurbscontact/contact_dynamics.hpp)
