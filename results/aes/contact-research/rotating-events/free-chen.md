# Two detectors on the same six-degree-of-freedom trial

The secondary pad first carries load at **2.942409529 ms** and releases at **17.153146826 ms** on the first 20 ms trial exported by the free rigid-body HHT solver. The unmodified Chen TDIB implementation and the stratified sweep both flagged the two corresponding intervals when the trial was partitioned into 16 slabs. After verification on the original motion, both produced the same secondary peak force of **61.3074 N** and pad impulse of **0.580704 N·s**. The primary pad remained active throughout. [Measured inputs, proposals, checks and loads](free-chen.json)

The trial translates the centre of mass by $(2.20710,-1.60430,0.0145764)$ mm. Its end orientation relative to its initial orientation has world rotation vector $(0.398395,0.020526,0.040617)$ rad. Translation and the four homogeneous quaternion coordinates use the cubic Hermite interpolant of the actual endpoint positions and velocities. Normalizing the quaternion gives the rotation at each time. Both detectors ultimately return loads on this frozen trial. In the separate free dynamics integration, reevaluating forces and accepting new trial states changes the secondary entry and release to 2.984230 and 13.024249 ms respectively. [Free dynamics and DOP853 reference](free-rigid.json)

## Geometry and detector inputs

The fixture consists of two trimmed quadratic pads supported by a plane. In body coordinates each crown is $p(u,v)=c+(u,v,k(u^2+v^2))$ over its original convex polygon. The four-sided primary pad and five-sided secondary pad use their actual boundaries. The native sweep compiles these graphs and trim loops and evaluates boundary strata along the enclosed Hermite motion. TDIB receives an exact polynomial restriction of each crown to a triangle fan, with two quadratic triangles for the primary and three for the secondary. For a material triangle edge joining parameter points $U_i,U_j$, its mixed quadratic Bernstein ordinate in height is $c_z+k\,U_i^\top U_j$. Both detectors receive the same 240 by 200 mm floor rectangle. On the complete trial, bounds on all transformed Bernstein controls place the swept crowns at least 77.2 and 65.9 mm inside its rim, respectively.

The official solver accepts positions and linear velocities for its control points. Each 1.25 ms slab therefore gives it a chord between the exact transformed controls at the two ends. For release, the solver searches a chord from its clear endpoint backwards. The stratified sweep uses the full Hermite motion. Exact arithmetic independently isolates the events of the chord-interpolated surface at 2.974679 and 17.124376 ms. The resulting interpolation errors are +32.27 and −28.77 µs. For each control, the world coordinate along the original motion is a rational function $P(s)/D(s)$ of normalized time. Bernstein bounds on it and its first two derivatives give a per-slab chord error of at most $h^2\sup\|p''\|_1/8$. The maximum bounds were 6.10 and 6.01 µm for the two pads. The study records binary64 endpoint and velocity-subtraction error separately. All TDIB negative results on the chords are checked on the original motion. [Official TDIB-CCD revision](https://github.com/xw-c/TDIB-CCD/tree/b70aa3e95ab4f75d2166df7e0cbe52b64515a3cb) · [Chen et al., equations 1–4](https://xw-c.github.io/publications/siga24TDIF.pdf)

| Work over two pads and 16 time slabs | Official Chen TDIB | Stratified sweep |
| --- | ---: | ---: |
| Detector input per query | Two curved triangles with linear control-point velocities | Trimmed crown and floor with continuous Hermite pose bounds |
| Stopping setting | Combined parameter/time width 0.20; 1 s subprocess timeout | Time width 0.375 ms; 600 nodes per pad-slab; at most four spatial splits per branch |
| Detector work | 160 triangle-pair calls; 46 returned candidates | 32 pad-slab sweeps; 8,282 visited nodes; 370 retained boxes |
| Candidate pad-slabs | 18 / 32 | 20 / 32 |
| Candidate pad-slabs containing a change of positive support | 2 | 2 |
| Timeouts or exhausted node budgets | 0 | 0 |
| Negative pad-slabs rechecked on the full motion | 14 | 0 |
| Pad-slabs passed to the exact support verifier | 32 | 20 |

The two earliest raw TDIB hints on the entry and reverse-release slabs differ from the original-motion event times by 8.16 and 8.36 µs. The hints and the original-motion roots are different numerical quantities. The other flagged slabs include ordinary surface crossings while a pad already carries load. The full-motion sweep excludes 12 pad-slabs outright. The experiment uses different internal stopping parameters, records process and query timings separately, and provides no matched-tolerance end-to-end speed comparison. A fixed-pose sign check at the 17 slab endpoints also detects both changes in this fixture. A sign check at the two outer trial endpoints detects neither.

On a single 20 ms control-point chord, all six official secondary-pad queries returned clear. The exact polynomial test also finds no contact on that chord. The full Hermite path has both crossings. The native coarse sweep retained 80 boxes spanning the whole interval in 508 nodes, with no exhausted budget. Omitting the secondary pad on the original motion reduces total impulse from 6.088852 to 5.508148 N·s and changes the signed body $y$ angular impulse from −0.0183144 to +0.0018147 N·m·s.

## Original-motion verification and a direct control

Let $D=w^2+x^2+y^2+z^2$ for the cubic homogeneous quaternion. Multiplication by $D$ makes the world height of a pad point

$$
G(u,v,s)=B(s)+N_x(s)u+N_y(s)v+A(s)(u^2+v^2).
$$

Here $B$ includes world vertical translation, $N_x,N_y$ are components of the unnormalized last row of the rotation matrix, and $A=kN_z$. The verifier checks $D>0$ and $A>0$ over the complete trial. The constrained minimum on a convex polygon occurs in the interior, at a stationary point of an edge, or at a vertex. For a polygon with $m$ vertices, a load change therefore requires a zero of one of $2m+1$ univariate polynomials.

- The interior polynomial is $4AB-N_x^2-N_y^2$.
- On an edge parameterized by $t$, write $G=a_et^2+b_et+c_e$. Its stationary-point polynomial is $4a_ec_e-b_e^2$.
- At a vertex $V$ the polynomial is $G(V,s)$.

The numerators of the rotation matrix have degree at most six. The translation times $D$ has degree at most nine, giving degree at most fifteen for every event polynomial. Bernstein sign variation excludes root-free subintervals or proves one root in a subinterval with a single sign change. Rational bisection then isolates it to normalized-time width at most $2^{-46}$. Exact minimum evaluations between consecutive isolators account for the polygon inequalities and remove zeros on inactive features. A persistent zero, a root on a partition endpoint, or overlapping isolators without an exact common-point witness trigger an unresolved result in this research driver. Running the nine and eleven polynomials on the complete trial also recovers both events directly. The JSON reports its construction, isolation and load-integration times separately from the hybrid methods. [Source and reproduction driver](../../../../benchmarks/chen/secondary_free_pose.py)

In this run, constructing the 20 feature polynomials took 0.032 s. Isolating their roots on the full trial took 0.265 s and integrating verified loads took 0.133 s. The Python verifier took 1.879 s for the 32 TDIB pad-slabs and 1.976 s for the 20 retained native windows. Raw C++ queries totalled 0.411 s for TDIB and 0.139 s for the native sweep. The separate Python-driven launches and setup totalled 3.165 and 0.175 s, including those queries. The TDIB harness launches a fresh process for each triangle pair to enforce its watchdog, whereas native sweeps batch all slabs for a pad in one process.

## Forces and angular impulses

The freely moving body's contact law assigns $140{,}000[-g_i]_+$ N to each pad, where $g_i$ is the minimum signed height in metres. The force is vertical through that pad's constrained minimizer. Both detectors use these regional loads after verification. Piecewise Gauss–Legendre integration with 32 nodes between changes gives the following results. A separate adaptive vector quadrature queries all pads at every evaluation.

| Quantity on the 20 ms trial | Verified value |
| --- | ---: |
| Peak total upward force | 375.653315 N |
| Peak primary / secondary force | 314.348588 / 61.307431 N |
| Total upward impulse | 6.088852233 N·s |
| Body angular impulse about the moving centre of mass | $(0.00079228144,-0.01831438720,0)$ N·m·s |
| Floor angular impulse about the fixed world origin | $(0.05279758819,0.11026932285,0)$ N·m·s |
| Peak absolute body / floor $y$ moment | 2.035936 / 7.710922 N·m |

The body and floor angular impulses use different moment origins. The floor moment at each time is $-\mathbf M_{\rm body}-\mathbf x_{\rm COM}\times\mathbf F_{\rm body}$. The absolute total-impulse discrepancy against adaptive quadrature was below $4\times 10^{-14}$ N·s. Both angular-impulse vector discrepancies were below $10^{-15}$ N·m·s. These are quadrature comparisons on the prescribed path. The separate free integration gives body and floor $y$ impulses of −0.00856166 and +0.08477341 N·m·s.

## Reproduction

The comparison uses the existing trimmed-pad dynamics executable, SymPy, SciPy and NumPy. Build the dynamics target with testing enabled and configure the Chen comparison with the pinned source tree and Eigen. The run writes the trial in the supplied working directory and records its hash in the requested JSON. [Chen build instructions](../../../../benchmarks/chen/README.md)

~~~powershell
cmake --build build/aes-contact-studies/native --config Release --target nc_rotating_rigid_loads
cmake --build build/chen-common --config Release --target nc_chen_triangles nc_secondary_free_pose
python benchmarks/chen/secondary_free_pose.py build/aes-contact-studies/native/Release/nc_rotating_rigid_loads.exe build/chen-common/Release/nc_chen_triangles.exe build/chen-common/Release/nc_secondary_free_pose.exe build/free-pose-chen results/aes/contact-research/rotating-events/free-chen.json
~~~
