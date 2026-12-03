# KiriSMILES in one page

One string describes the cuts in a rectangular L x W sheet, in mm. The sheet is pulled along x;
the ends x = 0 and x = L are clamped and the long edges are free. Sheet size, thickness and
material are not part of the string. The full reference is the `kirismiles://notation` resource.

**Lattice form**: a pattern repeated on a lattice. This covers most designs.

    P<px>x<py> S<shift> O<offset> [<motif>] N<columns> E<trim>      (no spaces needed)

| Part | Meaning |
|---|---|
| `P5x40` | cell 5 mm along the pull x 40 mm across it |
| `S1/2` | each column shifted by half a cell (staggered); `S0` keeps the columns in register |
| `O0` | y offset of the lattice from the centre line (mm) |
| `[V36@0,0]` | the motif: a 36 mm slit across the pull at the lattice point. Positions are fractions of the cell; several slits are joined by `;` |
| `N20` | 20 lattice columns (columns of lattice points), centred along the sheet; they span (N - 1) x px mm |
| `E4` | drop cut pieces shorter than 4 mm (the stubs clipped at the free edges) |

The lattice fills the whole width; only the lattice columns are counted. `N` counts lattice
columns, not columns of cuts: a slit is kept only where it lies entirely within the span of the
lattice columns. A `V` slit at the lattice point appears in all N columns; an `H`, `D`, `A` or
tilted slit, or one placed between lattice points, can appear in fewer (e.g.
`P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4` has 9 columns of V slits and 7 of H slits).

**Slit letters**:
- `V`: across the pull.
- `H`: along the pull.
- `D`: 45°.
- `A`: 135°.
- `R30:`: any whole angle in degrees.

**Free form**: pieces placed directly in the sheet. Here (x, y) are in mm from the centre of the sheet.

| Piece | Meaning |
|---|---|
| `V40@0,0` | a 40 mm slit across the pull at the centre |
| `(V40@6,0){mx}` | a slit and its mirror image at x = -6 |
| `(V20@0,0){t10x5}` | five slits 10 mm apart |
| `C(x,y;x,y;...)` | a cut along a polyline |
| `K15@0` / `K15@0t` | a crack 15 mm in from the bottom / top edge |
| `X(...)` / `+(...)` | a polygon hole / a polygon of material added back |
| `...k1` | cut as 1 mm wide slots; needed wherever cuts meet or cross |

Pieces are joined by `;`.

**Families as strings**:
- **Staggered parallel slits**, with slit length b, gap g between slit ends, column spacing d and n columns:
  `P<d>x<b+g>S1/2O0[V<b>@0,0]N<n>E<about g>`. The example is `P5x40S1/2O0[V36@0,0]N20E4`.
- **Rotating squares**, with panel a and hinge t: `P<a>x<2a>S1/2O<o>[H<2a-t>@0,0;V<2a-t>@0,1/2]N<nx+1>E<t>`.
  Here o = (-W/2) mod 2a.

**Rules that `check_design` enforces**:
- Cuts stay off the clamped ends and inside the sheet.
- Cuts that touch need a kerf.
- Every ligament (material between two cuts, or between a cut and an edge it does not open onto) is at least 1 mm.
- Both ends stay joined through material.

Its messages give the location and the reason. Fix the design and check again.
