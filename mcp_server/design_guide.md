# Kirigami design guide for agents

This guide is for agents that know no mechanics. It covers what the tools compute, what the numbers
mean, which way each knob moves them, and how to spend the solver's time. The numbers below come
from the stored simulations of this platform (`results/kdb`, `results/collective`) and from the
KiriSMILES paper. They hold within the ranges stated; outside them, simulate.

This page is a snapshot (2026-11-28): the fits will change as more designs are simulated. The
MCP server serves it only when started with `--knowledge guide`.

## 1. What is simulated

A thin sheet, by default 120 x 60 mm with thickness h = 0.127 mm and E = 3500 MPa (PET), has cuts
through it. One short end is clamped and the other is pulled along x, the length of the sheet.

What a cut sheet does as you pull it:

1. **It stretches flat.** It is stiff in this phase, but only for a tiny stretch: every one of
   400 stored staggered-slit designs buckled below 0.25 % strain.
2. **It buckles.** The strips between the cuts twist and pop out of plane. This happens at the
   stretch `Delta_c` (mm), or the strain `eps_c` = Delta_c / L.
3. **It is soft after buckling.** The cuts open like a spring. For the tutorial design the
   stiffness drops by a factor of about 400.
4. **It stiffens again at large stretch,** as the opened strips line up with the pull.

Most applications use phase 3. **The stiffness before buckling (from `buckle`) is not the
stiffness the user will feel at useful stretches.** For that, run `start_simulation` and fit the
force history.

## 2. Words and numbers

| Term | Meaning | Unit |
|---|---|---|
| stiffness k | force per mm of stretch, the slope of the force-stretch curve | N/mm |
| stiffness before / after buckling | slope in phase 1 / in phase 3 | N/mm |
| E_eff / E | stiffness before buckling relative to an uncut sheet | 1 |
| Delta_c, eps_c | stretch / strain at which the sheet buckles | mm, 1 |
| out-of-plane deflection w | how far the sheet moves out of its plane | mm |
| stretchability | applied strain at which the most strained point of the material reaches its yield strain (2 % for PET), i.e. how far it can stretch without permanent damage | 1 |
| ligament | the material between two cuts, or between a cut and an edge | mm |

## 3. Staggered parallel slits: which knob does what

The string is `P<d>x<b+g>S1/2O0[V<b>@0,0]N<n>E<e>`. Here b is the slit length, g the gap between
slit ends in a column, d the spacing between columns, and n the number of lattice columns (for
these slits also the number of columns of cuts).

These are power-law fits to stored runs on 120 x 60 x 0.127 mm sheets. The ranges are d 3 to
9.5 mm, b 10 to 50 mm, g 2 to 8 mm and n 3 to 29.

| Quantity | Fit | Runs | Fit quality (R²) |
|---|---|---|---|
| stiffness before buckling | k ∝ b^-3.0 d^2.2 g^0.3 n^-1.1 | 400 | 0.99 |
| stretchability | ∝ b^3.1 d^-1.2 g^-0.2 n^1.5 | 146 | 0.96 |
| buckling strain eps_c | ∝ b^-0.4 d^-0.8 n^0.8 (between 0.01 % and 0.22 %) | 400 | 0.94 |

The stored stiffness spans 0.06 to 96 N/mm.

What the fits say:
- **Slit length b is the strongest knob.** Doubling b makes the sheet about 8 times softer and
  about 8 times more stretchable.
- **Denser columns (smaller d) and more columns (larger n)** make it softer and more stretchable.
  Columns act like springs in series.
- **The gap g matters little** in this range. Keep it at least 1 mm, the minimum ligament the
  check allows.
- **Reference design** `P5x40S1/2O0[V36@0,0]N20E4`:
  - k before buckling 0.52 N/mm, E_eff/E = 0.0024, eps_c = 0.09 %;
  - stretchability 0.22.
- **Most stretchable stored design of this family** `P4x44.5S1/2O0[V41@0,0]N16E3.5`: stretchability 0.25.
  It has long slits, narrow gaps and dense columns.

These fits are correlations within the ranges given, which is good for choosing where to start.
Confirm any final design by simulation.

## 4. Other families

- **Rotating squares** `P<a>x<2a>S1/2O<o>[H<2a-t>@0,0;V<2a-t>@0,1/2]N<nx+1>E<t>`:
  - Panels of side a, joined by hinges about t wide, counter-rotate in plane and the sheet
    expands sideways as it is pulled (it is auxetic).
  - Narrower hinges are softer. In the paper's equal-biaxial runs (8 mm panels, a rubber with
    E = 2 MPa, 72 x 64 mm sheet, kept flat), the initial stiffness is 0.34, 0.24, 0.17 and
    0.12 N/mm for hinges of 2, 1.5, 1 and 0.5 mm.
  - The thickness decides the path. A sheet about as thick as its hinges are wide rotates in
    plane; a much thinner one tilts out of plane from the start.
- **Single cut** `V<b>@0,0`:
  - The cut buckles at Delta_c ~ (W/b)(h²/b).
  - Far above that, the deflection follows (w/b)² ~ Delta/W, which does not depend on the
    thickness or the material.
- **Actuator cells** (pitch, roll, yaw cells, listed in `kirismiles://notation`) turn a pull into
  a rotation. Start from those strings rather than inventing a cell.

## 5. Thickness, size and material

- **Thickness.** In the plate model the thickness only sets a scale. Delta_c ∝ h², and the shape
  after buckling is the same once deflections are divided by h. Thicker sheets buckle later.
- **Size.** Scaling every length of the design and the sheet together changes nothing but the
  scale. Changing only the sheet size changes the design.
- **Material.** E scales every force in proportion. The yield strain of the material sets the
  stretchability.

## 6. How to spend the solver's time

| Tool | Cost | Use it to |
|---|---|---|
| `check_design` | instant | reject invalid designs; always run it first |
| `preview_design` | instant | look at the pattern |
| `find_runs` | instant | reuse a stored result instead of solving again |
| `buckle` | seconds | get the stiffness before buckling and Delta_c; screen many designs |
| `start_simulation` | minutes | get the force-stretch curve, the stiffness after buckling and the deflection; one job at a time |

A good loop:
1. Choose a family and use section 3 to guess the parameters for the target.
2. Run `check_design`.
3. Run `find_runs`.
4. Run `buckle` on a few candidates.
5. Run `start_simulation` on the best one or two.
6. Fit the stiffness and compare it with the target, as 100 x |k / k_target - 1| %.

Where the result needs to be accurate in phase 1, pass `pre_steps` (for example 5) so the
stiffness before buckling is fitted to several points rather than one.

## 7. Common mistakes

- **Reporting the stiffness before buckling as the design's stiffness.** It applies only to the
  first 0.1 % of stretch.
- **A trim `E` larger than the slits.** Every piece shorter than E is dropped, so a large E can
  leave no cuts at all. Keep E about g and below the shortest cut you mean to keep.
- **Slits longer than the cell height minus 1 mm** (b > py - 1). The ligaments fall below 1 mm
  and the check fails.
- **Too many columns.** Keep (n - 1) x d well below L, so that the cuts stay off the clamped
  ends.
- **Cuts that cross without a kerf.** Add `k1` or similar.
- **Mixing units.** Everything is in mm, N, MPa; strain is a fraction, not a percentage.

## 8. What the model does not include

- tearing and fracture (yield is only used as a criterion);
- plasticity;
- contact between the strips;
- gravity;
- friction at the grips.

The MuJoCo comparison (`scripts/mujoco_check.py`) is for robotics. Use its corrected bending
(`--bending kirchhoff`); the built-in bending of MuJoCo 2D flexes makes twist too stiff.
