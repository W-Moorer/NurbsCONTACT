# Which motions does a rigid Coulomb step actually determine?

**Proposed CGF contribution.** Given a scalar readout of a rigid body's six-dimensional velocity, we bound the readout for every solution of the frozen circular-Coulomb step and verify attainable values directly against the original law. Agreement between an outer bound and an attained value proves an exact extremum. Two separated witnesses give a lower bound on the motion uncertainty that persists even at zero solver residual. An asymmetric clamp admits closed-form bounds on both yaw velocity and the normal impulse required for reversal.

## An enclosure that survives opposing contacts

Use the same affine contact velocities, positive-definite mass matrix \(M\), free twist \(v_f\), and normal/tangential impulses \(n_i,t_i\) as in the [one-step audit](cgf-hard-contact-motion-bound.md). All dynamic coordinates remain free. Suppose a reference twist \(u\) produces zero relative normal and tangential velocity at each site, including its affine bias. Stationary supports at zero gap admit \(u=0\). Let \(p\) be the frictionless mass-metric projection of \(v_f\) onto the normal-feasible velocities. Every fully coupled solution satisfies

\[
\left\|v-\frac{u+p}{2}\right\|_M\le\frac12\|p-u\|_M .
\]

Indeed, contact complementarity and sliding dissipation give
\((v-u)^\top M(v-v_f)=-\sum_i\mu_i n_i\|w_{ti}(v)\|\le0\).
The feasible velocities relative to \(u\) form a cone. By the projection optimality condition, \((v-u)^\top M(v_f-p)\le0\). Adding these inequalities in the form \((v-u)^\top M(v-p)\le0\) proves the ball bound. No upper bound on the clamping load and no strictly separating motion is needed. If \(p=u\), all solutions have that velocity. The projection's normal reactions with zero tangential impulse witness existence in this case.

For a direction \(l\ne0\), the linear readout \(l^\top v\) therefore lies between
\[
 l^\top (u+p)/2 \ \pm\ \tfrac12\|p-u\|_M\|l\|_{M^{-1}} .
\]
The candidate twists at the two endpoints follow from equality in Cauchy–Schwarz. At a prescribed candidate velocity, separation enforces zero impulse, sliding fixes the tangential direction and magnitude relative to \(n_i\), and sticking allows the complete friction disk. Finding reactions that balance the required six-component momentum change is a convex cone feasibility problem. A feasible witness proves an endpoint is sharp. For interior witnesses \(L_{\rm in},U_{\rm in}\) and outer limits \(L_{\rm out},U_{\rm out}\), the true infimum lies in \([L_{\rm out},L_{\rm in}]\) and the true supremum in \([U_{\rm in},U_{\rm out}]\). Interior values need their own attainability argument if the solution set is disconnected.

**Obtaining witnesses from the predictor.** For a candidate family of closed, sliding sites, take the unit tangent directions \(e_i\) from the predictor. Impose \(w_{ni}(v)=0\), \(w_{ti}(v)=s_i e_i\), \(s_i\ge0\), and \(t_i=-\mu_i n_i e_i\). These are linear constraints, including at \(s_i=0\) where the chosen impulse is a legal sticking reaction. Directions may differ between sites. Minimize and maximize the readout over these constraints and momentum balance. Each feasible linear-program endpoint gives a witness for the circular law. When both meet the global outer limits, two linear programs suffice after the frictionless projection. No other modes or directions need to be enumerated. A gap leaves that side uncertified. This inner search can miss extrema with different slip directions.

## A general outer bound and its scope

For different support motions, use \(w_{ni}=a_i^\top v+b_i\), \(w_{ti}=T_iv+d_i\). Keep the linear momentum equation, normal nonpenetration and the friction disks. Add the convex quadratic inequality
\[
 v^\top M(v-v_f)+\sum_i(b_i n_i+d_i^\top t_i)\le0.
\]
It follows by summing the work at all contacts. Optimizing a linear velocity readout over these constraints gives outer bounds wherever finite. A known total impulse cap \(\sum_i n_i\le P\) can be imposed if physically supplied. Pose updates, stabilization biases and friction regularization must match on both sides of a comparison.

With a finite cap, a complete outer approximation in velocity space is possible in principle. Momentum balance makes velocity bounded and the cap makes impulses bounded. Cover the velocity domain by boxes. Drop an impulse when the box's minimum normal opening is positive. For a slip-velocity box enclosed by a ball of radius \(\eta\) around \(s\), keep the friction disk. If \(\|s\|>\eta\), also impose
\[
\|t_i+\mu_i n_i s/\|s\|\|\le 2\mu_i n_i\eta/\|s\|.
\]
The normalized slip direction at any point in the ball differs from \(s/\|s\|\) by at most \(2\eta/\|s\|\). These convex constraints retain all legal steps. On subdivisions with maximum diameter tending to zero, any sequence of feasible relaxed pairs has a convergent subsequence. At its limit the normal impulse vanishes at every strictly open site, sliding has its exact direction, and the disk is already exact at zero slip. The limit satisfies the original momentum and contact equations. Thus the outer extrema converge to the true extrema for a nonempty solution set. This is a completeness argument. It gives neither a useful worst-case running time nor guaranteed finite-step recovery of a floating-point witness. The exact checker below implements witness validation and the compatible-frame bound.

## Opposite rotations under identical native hard-contact rows

A 1 kg free body has principal inertias \(0.02\,\mathrm{kg\,m^2}\). Two pairs of pads are at \(y=+0.20\) m and \(y=-0.10\) m, each at \(x=0,\ z=\pm0.02\) m. The upper and lower unit normals are \((0,0.6,\mp0.8)\). Friction is 1. The free step has \(V=(0.20,-0.06,0)\) m/s and \(\omega=(0,0,-0.50)\) rad/s. With fixed supports, all four free normal speeds are \(-0.036\) m/s. At \(h=0.010\) s take each predicted depth as \(0.00036\) m. The production unregularized SOCCP normal row \(a_i^\top(v-v_f)-d_i/h\) then equals \(a_i^\top v\) identically. This matches the equations at the assembled-row level and permits a zero-velocity comparison frame even though the predicted depths are positive.

The previous strict-separation audit provably fails here. Equal opposing vertical impulses on an upper and lower pad of one arm have zero resultant force and torque. Each lies strictly inside its friction cone since its tangential-to-normal ratio is \(0.6/0.8<1\). A strict separator would do positive total virtual work on this pair, whereas its net wrench is zero.

The normal-only projection adds \(0.06\) m/s in \(y\) and retains the initial translation in \(x\) and spin. Two equal \(0.05\) N·s normal impulses on either arm witness it. The mass ball consequently has yaw center \(-0.25\) and half-width \(0.75\) rad/s. To attain its boundaries, distribute a total normal impulse of \(0.10\) N·s between the two arms. Write \(\alpha\in[0,1]\) for the fraction on the long, positive arm and split each arm's load equally between its two pads. At every loaded pad apply tangential impulse \(-n_i e_x\). The next twist satisfies

\[
 V=(0.10,0,0)\ {\rm m/s},\qquad \omega=(0,0,-1+1.5\alpha)\ {\rm rad/s}.
\]

The relative velocity at each pad points along \(x\), with component \(0.10-y\omega_z\ge0\). Thus sliding opposes slip and the saturated disk is also admissible at either sticking endpoint. Normal impulses balance the incoming \(y\) momentum. The upper and lower pads cancel the out-of-plane moments. These witnesses fill the entire outer yaw interval. The result holds both without a cap and with a specified **exact** total normal impulse of \(0.10\) N·s. Every witness has the same net linear impulse \((-0.10,+0.06,0)\) N·s. The torque changes because the load is carried at a different lever arm.

Both directions also occur **within one strictly sliding mode**. At \(\alpha=1/3\) and \(5/6\), yaw is \(-0.50\) and \(+0.25\) rad/s, respectively. All four sites carry positive impulse and slide along \(+x\) in both solutions. This persists for every incoming spin \(-0.75<\Omega<-0.25\) rad/s with the other inputs fixed. The same two splits then give \(\Omega\) and \(\Omega+0.75\), both strictly between the slip-transition limits \(-1\) and \(0.5\). Kinematic contact-mode enumeration assigns both witnesses the same mode.

The two extreme twists have identical center motion and produce a lateral marker separation of \(0.20[\sin(0.005)+\sin(0.010)]\) m over 10 ms for a marker initially at \((0.20,0,0)\) m. That distance exceeds 2.9999 mm. By the triangle inequality, every single predicted marker position is at least half this distance from one of the two admissible endpoints. A statement about the motion of a physical device would also require its preload distribution or a material model.

**What a load measurement adds.** Given the four normal impulses in the family above, the tangential problem has a unique velocity. In fact, subtract the two momentum equations for any two solutions with those same normal impulses. Monotonicity of the subgradient of slip speed makes the friction contribution to their relative kinetic work nonpositive, while the inertial side is their squared mass-norm distance. Hence the twists coincide. Equal upper and lower pad readings on each arm and a total of \(0.10\) N·s therefore make reversal possible exactly as specified by \(\omega_z=-1+1.5\alpha\). The positive arm must carry strictly more than two thirds for positive yaw. An aggregate load reading alone leaves both directions attainable.

The local impulse ranges can also be recovered at the two yaw extremes. Equality in the outer bound fixes the entire twist. Its contact impulses dissipate zero work, so the other, sliding arm is unloaded. Balance of linear and angular momentum forces the two active pads' world impulses to be \((-0.05,0.03,\mp Z)\) N·s. Their normal magnitudes are the same \(n=0.018+0.8Z\). The friction disk is equivalent to
\[
 (0.05)^2+(0.0375-0.75n)^2\le n^2,
 \qquad n\ge0.05\ {\rm N\,s}.
\]
Every value in this interval gives a legal sticking reaction. An exact total normal impulse of \(0.10\) N·s fixes both active values to \(0.05\) N·s and both inactive values to zero. The [inclined fixture certificate](inclined-clamp-impulses.json) checks both extremizing reactions and the production bias identity with rational arithmetic.

## An opposed fixture and its sharp preload threshold

Take a free body of mass 1 kg and inertia \(0.02\,\mathrm{kg\,m^2}\) about each principal axis. Four fixed pads touch it at \(x=0\), at the two lever arms \(y=+0.20\) m and \(y=-0.10\) m, with \(z=\pm0.02\) m at each arm. Top and bottom normals point toward the body along \(\mp z\). All friction coefficients are \(0.5\). The free velocity is \(V_x=0.20\) m/s and \(\omega_z=-0.50\) rad/s, with zero remaining components. It satisfies normal feasibility, so \(p=v_f\). Opposing pads on each arm preclude a strictly separating twist. No mechanical joint or coordinate lock is introduced.

Let \(P\) be an optional upper bound on the **sum** of the four normal impulses in N·s over the step. With no cap use \(P=\infty\). In SI units the exact attainable yaw range is
\[
 j=\min(0.5P,0.10),\qquad
 \omega_z\in[-0.50-5j,\,-0.50+10j]\ {\rm rad/s}.
\]

**Attainment.** Choose either arm \(y\). Apply a total tangential impulse \(-J\,e_x\), split equally between its two pads, for any \(0\le J\le j\). Give each pad normal impulse \(J/(2\mu)\) and unload both pads on the other arm. The forces normal to the pads cancel, as do the pitch moments. This gives \(V_x=0.20-J\) and \(\omega_z=-0.50+yJ/0.02\). At the loaded arm the slip along \(x\) is \(0.20+0.50y-(1+y^2/0.02)J\). It is positive up to \(J=0.10\) and zero there, so the reactions satisfy the exact circular law throughout. All four normal velocities are zero. The two families meet at \(J=0\), proving attainability of every yaw in the stated interval.

**Exclusion.** The mass ball for \(l^\top v=\omega_z\) has center \(-0.25\) and half-width \(0.75\) rad/s. Thus no solution, including any with off-axis motion, can exceed \([-1,+0.5]\). For \(P\le0.20\), momentum and the friction disks give \(V_x\ge0.10\) m/s and \(|z\omega_y|\le0.002\) m/s, since \(x=0\) and only tangential impulses along \(x\) generate pitch. For \(\omega_z\ge-0.50\), the \(x\)-slip \(V_x+z\omega_y-y\omega_z\) is strictly positive on the negative arm. Its tangential impulse along \(x\) is nonpositive and cannot increase yaw. The maximum increase is therefore \(0.20\mu P/0.02\). For \(\omega_z\le-0.50\), that slip is strictly positive on the positive arm, which cannot decrease yaw. The largest decrease is \(0.10\mu P/0.02\). These bounds coincide with the witnesses. For \(P\ge0.20\) the witnesses attain the mass-ball extrema.

| Upper bound on total average normal force over 10 ms | Reachable yaw velocity in rad/s |
| --- | --- |
| 8 N | \([-0.70,-0.10]\) |
| 10 N | \([-0.75,0]\) |
| 12 N | \([-0.80,+0.10]\) |
| 20 N or more, including an unspecified cap | \([-1.00,+0.50]\) |

The applied cap bounds the contacts collectively. A cap above 10 N **permits** reversal. It does not force reversal. Changing initial spin also preserves the ambiguity on an open interval. With the same geometry and no cap, the sticking endpoints generated separately by the two arms have yaw \((I_z\Omega+myV)/(I_z+my^2)\). Their signs differ for every incoming \(-2<\Omega<1\) rad/s at \(V=0.20\) m/s. The particular sharp outer limits above use \(\Omega=-0.50\).

**Visible error and local loads.** At both uncapped endpoints the center moves at \(0.10\) m/s along \(x\). For the surface marker initially at \((0.20,0,0)\) m and a 10 ms exponential rotation update, the final lateral positions differ by \(0.20[\sin(0.005)+\sin(0.010)]\) m, approximately **3.00 mm**. Every single predicted marker position is at least **1.50 mm** away from one of these legal predictions, to the displayed precision. This is an ambiguity in the discrete law. It does not establish an error relative to a physical measurement.

At an uncapped yaw extremum, equality in the energy bound fixes the entire twist and demands zero total sliding dissipation. The two pads on the opposite arm have nonzero slip and must be unloaded. At the loaded arm, force and torque balance then fix each tangential impulse to \(-0.05e_x\) N·s. The two normal magnitudes are equal, each at least \(0.10\) N·s. Every such common magnitude is admissible. With \(P=0.20\) they are uniquely \(0.10\) N·s apiece. This identifies which local loads can be recovered and which require additional preload information.

## Prior work, backend boundary and verification

- Acary and Cadoux give an explicit multiple-solution example for an incremental Coulomb problem. The advance pursued here is a computable sharp motion range and identifiable local load information on the same frozen input, including ambiguity within one sliding mode. The existence of multiple solutions is established prior art. [Acary & Cadoux, §4.5.7](https://tripop.inrialpes.fr/people/acary/publications/Acary.Cadoux_LNACM2013.pdf)
- Song et al. solve the circular hard Coulomb equations with an outer coupling iteration and an inner cone QP. In a matched frozen step, each endpoint above is an exact solution. A single converged output cannot identify the other endpoint or the sharp preload threshold. Their performance results do not provide timing for our range query. [Song et al., CGF](https://onlinelibrary.wiley.com/doi/10.1111/cgf.70576)
- Balkcom and Trinkle already distinguish possible and guaranteed outcomes for planar fixture contact modes. Huang et al. enumerate kinematically feasible contact modes in 3D. Halm and Posa approximate sets of velocities under a model that allows different orders of simultaneous impacts. The proposed quantity is the achievable range of a readout of **one specified implicit 3D step**, with outer proofs, admissible impulse witnesses and an optional preload cap. Set-valued rigid-body dynamics, wrench feasibility, and energy bounds each have precedent. A same-law exhaustive calculation would recover the same extrema. [Balkcom & Trinkle](https://doi.org/10.1177/0278364902021012003) · [Huang et al.](https://xianyicheng.github.io/files/huang_wafr20.pdf) · [Halm & Posa](https://doi.org/10.1177/02783649241236860)
- The current production SOCCP entry requires strictly positive overlap and sets the normal bias in correction velocity to \(-d_i/h\). The inclined fixture matches this entry's rows. The exactly opposing, zero-gap fixture uses a distinct geometric input contract. At vertically aligned opposing pads, simultaneous positive overlaps require \(a^\top\Delta v\ge d_1/h\) and \(-a^\top\Delta v\ge d_2/h\). Their sum certifies infeasibility. With overlaps of 50 and 30 µm over 10 ms, at least one opening inequality is violated by **at least 0.004 m/s** for every candidate correction. This follows from the rows before iteration and does not depend on friction. The production loop allows 4,000 sweeps. That is a code limit, not a measured saving. [Current impulse assembly](../../../src/surface_impulse.cpp)
- The [independent reference implementation](../../../benchmarks/contact_validation/verify_coulomb_motion.py) constructs both rational linear-program witnesses from the normal projection with the command below. It checks both against the original momentum and circular-Coulomb equations and compares the extremal readouts with the global outer limits. Omit the flag to verify supplied witnesses. The optional LP generator requires rational unit slip directions and nonzero predictor slip at its sites. The direct witness checker also accepts sticking. Both the [matched positive-overlap inputs](inclined-clamp-impulses.json) and the [parallel zero-gap inputs](clamp-impulses.json) are available. This reference implementation is separate from production time stepping. No simulation, timing or solver hit-rate measurement underlies these results.

```console
python benchmarks/contact_validation/verify_coulomb_motion.py results/aes/contact-research/inclined-clamp-impulses.json --derive
```
