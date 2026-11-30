# Sphere contact at a circular through-hole

A 20 mm sphere moves above a 5 mm bore in a 5 mm thick plate. Its centre stays 19.9 mm above the plate. The sphere therefore cuts the top plane in a disk of radius $a=\sqrt{20^2-19.9^2}=\sqrt{3.99}$ mm. Over $T=20$ ms, the disk centre moves along a radius at azimuth 45°, with distance $s(t)=5-a+b-0.8(t/T-1/2)^2$ mm from the bore axis. A second sphere follows the same translation with a 50 mm offset along x. Its entire contact disk stays on the plate throughout each trial.

| Bias $b$ (mm) | Secondary support | Event times | Time with positive secondary overlap |
| ---: | --- | --- | ---: |
| −0.05 | The sphere clears the bore wall and rim | None | 0 ms |
| 0 | The sphere touches the rim at one point | 10 ms, grazing | 0 ms |
| +0.05 | A connected crescent of material overlap forms and disappears | 5 ms, 15 ms | 10 ms |

The sphere cross-section shrinks monotonically below the top plane. Thus the sphere overlaps plate material exactly when its top-plane disk protrudes beyond the circular hole. The signed radial protrusion is $s(t)+a-5=b-0.8(t/T-1/2)^2$. On the rising and falling branches its sign determines birth and release. At zero bias its maximum is zero. The penetration at the primary support stays 0.1 mm, so the same rigid assembly remains supported throughout all three trials.

The geometry generator writes closed analytic solids to STEP, reads them back, validates their topology, compiles the complete pad and plate and runs the general stratum cover on their Hermite trial. The quadratic translation is reproduced exactly by the supplied endpoint positions and derivatives, up to floating-point representation. The plate has a circular trim on its top face and an actual cylindrical bore wall. The sphere uses a horizontal polar axis. Its periodic seam and its two degenerate poles are kept in the compiled search. The rim witness falls inside its spherical chart. The source check independently uses Open CASCADE point-to-edge extrema on the reread top circular edge and Boolean common volumes of the two reread solids. [Reproduction](../../../../benchmarks/aes/aperture_events.py)

The circular-rim filter substitutes the prescribed geometry into the radial protrusion and encloses its complete range over each time subinterval using rational arithmetic. Its inputs include the known concentric top-plane/bore geometry, fixed sphere height and radial trajectory. Its query counts therefore describe a specialized predicate. The general native cover receives the complete solids. Per-case source distances, native candidate unions, event bounds and uniformly sampled figure data are recorded together. [Numerical results](events.json)

| Bias (mm) | Minimum signed STEP centre-to-rim distance minus sphere radius (µm) | Peak secondary Boolean volume (mm³) | Rim-predicate range tests | Rim-predicate candidate union (ms) |
| ---: | ---: | ---: | ---: | --- |
| −0.05 | +5.05561 | 0 | 1 | Empty |
| 0 | 0 | 0 | 47 | [9.99512, 10.00488] |
| +0.05 | −4.93185 | 0.0000756509 | 87 | [4.99512, 5.00488], [14.99512, 15.00488] |

On the isolated secondary sphere, the native cover processed all 3,465 combinations of plate and sphere strata. At a 0.25 ms time tolerance and eight allowed material subdivisions per branch, all three trials returned 11,392 candidate boxes after 44,911 visits. The time union was [0,20] ms in every case. All retained boxes belonged to the top planar face or the cylindrical wall paired with the spherical face. The search completed within budget and met its individual box-width target. Its time union did not distinguish the three regimes.

The independent extremum calculation on the STEP top edge located the two crossings at 5.00000 and 15.00000 ms. At the peak of the positive trial, the sphere extends 4.9554 µm below the top plane at the closest rim point. The three-dimensional tangency point is (3.53553,3.53553,0) mm. In the sphere's imported chart it lies at (4.78325,0.07068) rad, 1.49994 rad from the periodic seam and 1.50012 rad from the nearest pole. The primary spherical cap has constant analytical volume 0.627271333 mm³.

## Two supports on one rigid body

The joined-body control fuses the two spheres with a 3 mm radius horizontal cylinder. The low point of the connector is 16.9 mm above the top plane. Each circular footprint occupies a separate neighbourhood, and the solid Boolean can report each positive-volume component independently. On the secondary sphere every positive overlap point can move vertically to the connected top-plane crescent while remaining inside the overlap. [Joined moving solid](joined.step) · [Perforated plate](plate.step) · [Isolated secondary sphere](sphere.step)

The native part compiler verified one solid per body. The moving STEP faces are the primary sphere (1), connector (2) and secondary sphere (3). The plate's top face is 3 and its bore wall is 7. The full-body native run processed all 165 × 591 stratum pairs, visited 150,529 nodes and returned 13,568 candidate boxes per trial. Their time union again spans [0,20] ms. The 1,920 top/primary boxes identify the persistent support separately from the 5,760 top/secondary and 5,888 bore/secondary boxes. No candidate involves the connector.

In the positive-bias trial the independent STEP Boolean counted one overlap solid at 0, 5, 15 and 20 ms, and two at 7.5, 10 and 12.5 ms. Both other trials had exactly one positive-volume overlap at every sampled instant. The joined volume agreed within 0.000002 mm³ with the analytical primary cap plus the independent isolated secondary Boolean at all 21 checks. These are prescribed-translation geometry results. No force law or time integrator is used.

## The STEP rim on the stored Hermite path

A second rim filter reads the circle and sphere geometry from STEP and takes the endpoint positions and velocities sent to the native cover. In the circle's material frame let $s^2=x^2+y^2$, $z$ be the axial coordinate, $R$ the rim radius and $r$ the sphere radius. The nearest rim distance is $D=\sqrt{(s-R)^2+z^2}$. With $B=s^2+z^2+R^2-r^2$, the polynomial $F=B^2-4R^2s^2$ has the sign of $D-r$ whenever $B>0$. The code verifies this branch on the full trial. The Hermite coordinate cubics give a Bernstein polynomial of degree at most 12 for $F$. The filter encloses its range by the extrema of its control coefficients and bisects with exact rational arithmetic on the stored binary inputs. A prescribed distance band is tested by replacing $r$ with $r\pm\epsilon$. [Geometry-derived rim predicate](../../../../benchmarks/aes/aperture_rim.py)

At a $10^{-7}$ mm distance band and 5 µs leaf-width target, the negative trial is excluded in one test. The positive trial retains the two 9.766 µs windows in the table above in 87 tests. The grazing trial requires 59 tests and retains [9.975586,10.024414] ms. Its wider ambiguity reflects the quadratic minimum. In the ideal manufactured case the two boundaries touch exactly at 10 ms. With zero distance band, the **stored binary** trial instead has a midpoint gap of −1.40 × 10⁻¹⁵ mm. At a 1 ps leaf-width target two disjoint intervals bracket roots about 2.65 ns on either side of 10 ms. Opposite endpoint signs and one-signed Bernstein derivative coefficients prove exactly one crossing in each interval. This depth lies far below the stated geometric band and the source Boolean's resolution. The three prescribed regimes, the finite-band classifications and the zero-band binary results are recorded separately in the data.

## Reproduction

Build `nc_compile_part` with Open CASCADE and `nc_contact_events` with testing enabled. Add the installed Open CASCADE runtime and its dependency directories to the executable search path. Run from the repository root using Python with cadquery-ocp and SciPy.

```powershell
python benchmarks/aes/aperture_events.py path/to/nc_compile_part.exe path/to/nc_contact_events.exe build/aperture-control results/aes/contact-research/aperture/events.json
```
