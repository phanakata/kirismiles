# 切り😊 KiriSMILES

[![tests](https://github.com/phanakata/kirismiles/actions/workflows/tests.yml/badge.svg)](https://github.com/phanakata/kirismiles/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2612.00034-b31b1b.svg)](https://arxiv.org/abs/2612.00034)

**An open-source effort to lay down the infrastructure for kirigami informatics.**

> **KiriSMILES** = **Kiri**gami **S**implified **M**etamaterial-**I**nput **L**ine-**E**ntry **S**ystem

*Kiri* (切り) is Japanese for "cut", and the name borrows from SMILES (Simplified Molecular-Input
Line-Entry System), the line notation chemistry uses for molecules. One line of text describes
one cut pattern:

```
P5x45S1/2O0[V42@0,0]N18E3      the classic alternating pattern
```

| Pitch θ_y (concave cell) | Roll θ_x | Yaw θ_z |
|:---:|:---:|:---:|
| ![pitch](results/configs/pitch_concave.gif) | ![roll](results/configs/roll.gif) | ![yaw](results/configs/yaw.gif) |

## What is the KiriSMILES project?

Kirigami designs are hard to collect and compare. They are shared as figures, as parameters that
only make sense within one family of designs, or as cut files that list hundreds of coordinates,
and the results that go with them are scattered across papers in different forms. Data-driven
kirigami design, from searching a design space to training models, needs designs and results
that are written down the same way by everyone.

The KiriSMILES project aims to lay down the infrastructure for **kirigami informatics**: a series
of standards and open-source software that make it easier for mechanicians, people who design
and fabricate cut sheets, and data and computer scientists to share designs and results, and so
to speed up data-driven kirigami research, in the spirit of Emma Lejeune's
[Mechanical MNIST](https://open.bu.edu/items/c8346371-81b3-42f2-9741-22a6299a119c) datasets.

**Standards**

- **A line notation, KiriSMILES,** that writes a cut pattern, from a single slit to a lattice
  or an actuator cell, as one line of text. [Details](#1-describing-structures-kirismiles).
- **An identity for every design.** A canonical string and a geometry key, so that the same
  design written two ways is recognised as one.
- **A data format.** JSON specs record a design together with its context: sheet, material, mesh
  and load.

**Software**

- **Parsing, checking and generating designs.** The notation's parser and validity checks, and
  generators, symmetry operations and tiling that build patterns from smaller parts.
  [Details](#2-generating-structures).
- **An open-source simulation engine with a benchmark.** A FEniCSx plate and shell solver for
  cut sheets of any material, under clamped uniaxial, roller (uniaxial-stress) or equal-biaxial
  loading, out of plane or kept in plane. It is validated against the finite-element results of
  [*Kirigami Actuators*](https://pubs.rsc.org/sm/article-abstract/13/48/9087/585682/Kirigami-actuators)
  and checked on rotating-squares kirigami. [Details](BENCHMARK.md).
- **A platform for people and AI agents.** The notation and the engine, together with a shared
  job queue and a store of results indexed by the identity of each design, form one platform.
  People use it through a command-line interface, a Python API and a local web app; AI agents
  such as Claude Code use it through an MCP server. Both get the same operations: writing and
  checking designs, running simulations, following their logs, and retrieving results.
  [Details](#4-the-kirismiles-platform).

The project is under active development. [How to get involved](#how-to-get-involved) says how
to help.

## Installation

### What you need

| Part | Needed for | How to get it |
|---|---|---|
| Python 3 with numpy, scipy, matplotlib, Pillow | the notation, design checks, command line, web app, plots | `pip install -r requirements.txt` |
| [Docker](https://docs.docker.com/get-docker/) (Docker Desktop on Windows and macOS) | simulations | install Docker, then start it |
| the FEniCSx image `dolfinx/dolfinx:v0.9.0` | simulations | pulled by Docker on the first simulation |
| pytest | the tests (optional) | `pip install pytest` |
| the MCP Python SDK | the server for AI assistants (optional) | `pip install "mcp>=2.3,<3"` |

The solver and everything it depends on, FEniCSx, PETSc, SLEPc, MUMPS and gmsh, live inside the
Docker image, so there is nothing to compile. Writing, checking and drawing designs work without
Docker. The code is developed with Python 3.13 on Windows and Docker Desktop; the tests also pass
on Linux (Ubuntu 24.04, Python 3.12).

**Memory.** The command line gives each simulation container up to 3 GB, so give Docker at
least 4 GB (Docker Desktop: *Settings → Resources*).

No environment variables need to be set. Pick the steps for your system below; after them, every
command in this README is the same on all three.

### Steps

**Windows 10 or 11**

1. Install [Python 3](https://www.python.org/downloads/) (tick *Add python.exe to PATH* in the
   installer), [Git for Windows](https://git-scm.com/download/win) (it also brings Git Bash, for
   `./run.sh`) and [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/).
   Start Docker Desktop.
2. In PowerShell:

   ```powershell
   git clone https://github.com/phanakata/kirismiles.git
   cd kirismiles
   python -m venv .venv
   .venv\Scripts\Activate.ps1             # Command Prompt: .venv\Scripts\activate.bat
   pip install -e .                       # the dependencies and the `kirismiles` command
   pip install -e ".[dev]"                # optional: tests, MCP server, database records, lint, types
   docker pull dolfinx/dolfinx:v0.9.0     # optional: otherwise the first simulation pulls it
   ```

   If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"), allow it once
   for your account with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. In Git Bash the
   activation line is `source .venv/Scripts/activate`.

**macOS (Apple Silicon or Intel)**

1. Install Python 3 ([python.org](https://www.python.org/downloads/macos/) or
   `brew install python`), Git (`xcode-select --install` brings it) and
   [Docker Desktop for Mac](https://docs.docker.com/desktop/setup/install/mac-install/), for your
   chip. Start Docker Desktop. The solver image is built for both Intel and Apple chips, so it
   runs natively on either.
2. In Terminal:

   ```bash
   git clone https://github.com/phanakata/kirismiles.git
   cd kirismiles
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e .                       # the dependencies and the `kirismiles` command
   pip install -e ".[dev]"                # optional: tests, MCP server, database records, lint, types
   docker pull dolfinx/dolfinx:v0.9.0     # optional: otherwise the first simulation pulls it
   ```

   Inside the activated `.venv`, `python` works as well as `python3`.

**Linux**

1. Install Python 3 with its `venv` module, and Git. On Debian or Ubuntu:
   `sudo apt install python3 python3-venv git`. Install [Docker Engine](https://docs.docker.com/engine/install/)
   (or Docker Desktop for Linux), and to use it without `sudo` add yourself to the `docker` group:
   `sudo usermod -aG docker $USER`, then log out and in again.
2. In a terminal:

   ```bash
   git clone https://github.com/phanakata/kirismiles.git
   cd kirismiles
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e .                       # the dependencies and the `kirismiles` command
   pip install -e ".[dev]"                # optional: tests, MCP server, database records, lint, types
   docker pull dolfinx/dolfinx:v0.9.0     # optional: otherwise the first simulation pulls it
   ```

   Docker Engine runs containers as root, so the solver container is started as you (`--user`
   with your user and group id), and the files it writes in `results/runs/` and `.cache/` stay
   yours. Rootless Docker and Docker Desktop map the files to you already, so nothing is added
   there. To choose the user yourself, set `KIRISMILES_DOCKER_USER` to `uid` or `uid:gid`, or to
   `root` for Docker's default.

**All systems.** Check the install with `kirismiles validate specs/alternating.json` (it prints a
line with `"ok": true`) and Docker with `docker run --rm hello-world`. To use the `.venv` in a new
terminal later, run the activation line again from the `kirismiles` folder.

`pip install -r requirements.txt` still works too; then use `python scripts/kirigami_cli.py`
wherever this README writes `kirismiles`.

### Getting started

**New here?** The [tutorials](tutorials/README.md) walk through one complete example, from the
design to its stiffness, three ways: the command line, the web app, and an AI assistant.

```bash
python -m pytest -q                            # run the tests (ruff check . and mypy as in CI)
kirismiles validate specs/alternating.json     # check a design
kirismiles simulate specs/alternating.json     # run it (minutes; needs Docker)
python webapp/server.py                        # or use the web app (next section)
```

### Using the web app

The web app runs in your browser, so after it is started no commands are needed. It runs on
your own computer; nothing is sent to the internet.

**Start it**

1. Start **Docker Desktop** if you want to run simulations. Drawing and checking designs work
   without it.
2. Open a terminal in the `kirismiles` folder. In VS Code: *Terminal → New Terminal*. On
   Windows you can also right-click the folder in Explorer and choose *Open in Terminal*; on
   macOS, open *Terminal* and type `cd ` followed by the folder's path.
3. Type the line for your system and press Enter:

   | System | Command |
   |---|---|
   | Windows (PowerShell or Command Prompt) | `.venv\Scripts\python webapp\server.py` |
   | Windows (Git Bash) | `.venv/Scripts/python webapp/server.py` |
   | macOS, Linux | `.venv/bin/python webapp/server.py` |

   These use the Python of the `.venv` made during installation, so there is no need to
   activate it first.
4. The terminal prints

   ```
   Kirigami FEM app on http://localhost:8000  (open it in your browser)
   To stop the app, press Ctrl+C in this window.
   ```

   Open **http://localhost:8000** in your browser. Leave the terminal open: the app runs as long
   as that window does.

**Stop it**

- Click in the terminal window and press **Ctrl+C** (also on macOS: Control, not Command). The
  terminal prints `Kirigami FEM app stopped.` Closing the terminal window stops it as well.
- Let a running simulation finish, or press **Cancel** under its progress bar, before you stop
  the app.
- Closing the browser tab does not stop the app. Open http://localhost:8000 again to return
  to it.

**If something goes wrong**

- *Port 8000 is already in use*: the app is probably still running in another terminal, so open
  http://localhost:8000. Or start a second copy on another port by adding `--port 8001` to the
  command, and open http://localhost:8001.
- *is not recognized* or *No such file or directory*: the terminal is not in the `kirismiles` folder, or the `.venv` was
  not created; see [Steps](#steps).

[TOOLS.md](TOOLS.md#web-app-kirigami-fem-studio) shows what each part of the page does.

A simulation prints its progress while it runs, one row per load step, and keeps the full
solver output in `results/runs/<name>/log.txt`:

```
Job started  2026-11-24 23:33:24   simulate progress_demo
log: results/runs/progress_demo/log.txt
mesh: 18,280 triangles   material: E = 3500 MPa, nu = 0.38, h = 0.127 mm
stiffness: 7.903 N/mm   buckling: Delta_c = 0.08228 mm (strain 0.0686 %)
 step   Delta(mm)  strain(%)     F(N)   max|w|(mm)    e_loc   time(s)
    1      0.0411      0.034    0.3252       0.0000    0.0008      13.8
    2      0.0864      0.072    0.6551       0.0922    0.0024      41.1
  ...
   14     24.0000     20.000    2.8096       7.4604    0.1489     468.5
files: results/runs/progress_demo/history.npz
       results/runs/progress_demo/deformation.gif
       results/runs/progress_demo/log.txt
Job ended    2026-11-24 23:41:24   completed in 8 min 0 s
{"ok": true, "name": "progress_demo", ...}
```

The progress goes to stderr and the last line, on stdout, is the JSON result that scripts and
agents read. `--print-every N` prints every N-th step, `--quiet` only the JSON line.

The command line takes a design as a JSON **spec**. The KiriSMILES string goes inside it, as
`"pattern": {"generator": "kirismiles", "params": {"code": "<string>"}}`, next to the sheet,
material and loading (example in [section 2](#2-generating-structures)). The file name is up to
you; the spec's `name` sets the output folder `results/runs/<name>/`. Stored results are found by
the geometry key of the design, not by the file name.

Simulations start their own container. To run one of the scripts in `scripts/` that need the
solver yourself, use `./run.sh`, which starts the same image with this folder mounted, as the
same user as the command line (macOS and Linux, or Git Bash on Windows):

```bash
./run.sh python3 scripts/single_cut_buckling.py
```

The first solve of each model takes longer, while FEniCSx compiles its forms; the compiled forms
are kept in `.cache/` for later runs.

## 1. Describing structures: KiriSMILES

The notation is the first standard of the project. A kirigami metamaterial is a unit cell
repeated many times, so the notation writes the unit and the rule for repeating it, not every
copy. The [motivation](KIRISMILES.md#why-a-line-notation) and the full notation are in
[`KIRISMILES.md`](KIRISMILES.md). A design has a string, for example:

```
P5x45S1/2O0[V42@0,0]N18E3
│     │   │  │        │  └ E: edge trim, drop clipped pieces shorter than 3 mm
│     │   │  │        └ N: 18 lattice columns (of lattice points, not of cuts), centred in the sheet
│     │   │  └ motif: one slit, V(ertical, across the pull), 42 mm, at the cell origin
│     │   └ O: y offset of the lattice (mm)
│     └ S: each column shifted by 1/2 cell along y
└ P: cell 5 mm (along the pull) × 45 mm (across)
```

**The lattice form** repeats a motif. Changing one part of the string changes one feature of the
pattern. Below, the orange dots are the lattice points, the dashed box is one cell, and the shaded
strip is the band the lattice columns fill. `N` counts lattice columns, not columns of cuts: a slit
is kept only where it lies entirely within the band, so a slit that is not across the pull (`H`,
`D`, `A`, `R<deg>:`) or sits off the lattice point can appear in fewer than N columns of cuts (see [`KIRISMILES.md`](KIRISMILES.md#lattice-form)).

![Lattice parameters: column shift, offset, number of columns, and motifs](results/kirismiles/lattice.png)

**The free form** places pieces directly in the sheet: slits, polyline cuts, cracks from the free
edges, holes, and solids added back inside holes. A `k` after a cut turns it into a slot of that
width.

![Building blocks of the free form](results/kirismiles/pieces.png)

**Operations** copy pieces. Parentheses make a group, and a group can be mirrored (`{mx}`, `{my}`),
turned by half a turn (`{i}`) or repeated (`{t20x3}`). Orange is what was written, blue is what
the operation added.

![Symmetry operations and repetition](results/kirismiles/symmetry.png)

Together they keep strings short. The pitch actuator of the paper is one U-shaped cut and one
crack, each mirrored:

![The pitch cell built in four steps](results/kirismiles/build_pitch.png)

**Supercells** hold different motifs in one cell. A group of pieces is copied whole to every
lattice point, so (a) four slits A–D written as one group tile the sheet as 2 × 2 supercells,
and (b) the pitch (A) and roll (B) cells of the paper can be laid out as [A, B; B, A]. Each type
of cell is shaded in its own colour; the [notation](KIRISMILES.md#supercells) gives the strings.

![Supercells: four slits as one group, and the pitch and roll cells in a 2 x 2 layout](results/kirismiles/supercell.png)

Every figure here is drawn by the parser from the string above its panel. The
[full notation](KIRISMILES.md) explains each part, with more examples.

- **Two forms.** The *lattice form* repeats a motif. The *free form* places pieces directly in the
  sheet and can apply symmetries: `(V40@6,0){mx}` is one slit plus its mirror image.
- **Context stays outside the string.** Sheet size, thickness and material are stored separately,
  just as SMILES leaves out conditions.
- **One design, one identity.** `canonical` normalises the spelling of a string. `geometry_key`
  hashes the cuts themselves, so different ways of writing the same pattern share a key, which
  plays the role InChIKey plays for molecules.
- **Validity checks.** `check` reports readable problems such as a ligament that is too narrow,
  crossing cuts, or a piece cut loose from the clamped ends.

```python
from kirigami import kirismiles as ks

ks.canonical("V40@6,0;V40@-6,0")                  # 'V40@-6,0;V40@6,0'
ks.geometry_key("(V40@6,0){mx}", 120, 60)         # 'b9b667f804fa'
ks.geometry_key("V40@-6,0;V40@6,0", 120, 60)      # 'b9b667f804fa', the same design
ks.pattern("(V40@6,0){mx}", L=120, W=60)          # {"cuts": [...], "holes": [...], "solids": [...]}
ks.check("V40@0,0;V40@0.8,0", 120, 60)            # ['ligament of 0.80 mm < 1 mm between cuts[0] and cuts[1] near (60.4, 10.0)']
```

Every configuration of the paper is one string
([the list](KIRISMILES.md#the-papers-configurations)), and `tests/test_kirismiles.py` checks that
each string cuts exactly what the matching generator in `kirigami/geometry.py` cuts:

![The paper's configurations, each drawn from its KiriSMILES string](results/kirismiles/paper.png)

Designs from other papers are written the same way. A [corpus of 20 published designs](KIRISMILES.md#the-papers-configurations)
covers rotating squares and triangles, hierarchical cuts, kirigami skins and shells, a
machine-learning grid, graded and random patterns, and precursors of 3D assemblies, in 7 to 674
characters each (`specs/corpus/literature.json`, table in
[`results/corpus/corpus.md`](results/corpus/corpus.md)).

## 2. Generating structures

There are three ways to build a pattern, and they can be combined.

**From a string.** Lattices, symmetries (`{mx}`, `{my}`, `{i}`) and translated copies (`{t<p>x<n>}`)
are part of the notation.

**From a JSON spec.** New designs don't need Python. A design is a small JSON **spec**: sheet size,
material, a cut pattern, and optionally mesh, load and probe points. The pattern is a KiriSMILES
string, one of the built-in generators (`single_cut`, `two_cuts`, `pitch_cell`, `pitch_chain`,
`roll_cell`, `yaw_cell`, `alternating`, `rotating_squares`) with parameters, or explicit cuts,
holes and solids. Examples are in `specs/`, and the format is documented in `kirigami/spec.py`.

```json
{
  "name": "my_design",
  "sheet": {"L": 120, "W": 60},
  "pattern": {"generator": "kirismiles", "params": {"code": "P5x40S1/2O0[V36@0,0]N20E4"}},
  "material": {"E": 3500, "nu": 0.38, "h": 0.127},
  "boundary": {"type": "biaxial", "in_plane": false}
}
```

Only the name, sheet and pattern are required. The material defaults to the PET of the benchmark
and the loading to clamped ends; both can be set to whatever a study needs (see
[section 3](#3-simulation-engine-and-validation)).

**From Python.** `kirigami/geometry.py` provides `tile`, `translate`, `merge` and `clip_to_sheet`,
to build arrays from any unit pattern.

Designs can also be typed as strings or drawn by hand in the
[web app](TOOLS.md#web-app-kirigami-fem-studio), which shows the string of any design on its canvas.

## 3. Simulation engine and validation

KiriSMILES is more than a grammar: every design it describes can be simulated with an open-source
engine built on [FEniCSx](https://fenicsproject.org). The engine meshes the cut sheet, applies the
loading, and follows the sheet through buckling and large rotations with a geometrically exact
Kirchhoff–Love shell (or a Föppl–von Kármán plate).

**Material.** Any isotropic elastic sheet: Young's modulus `E`, Poisson's ratio `nu` and thickness
`h` are part of the spec. The default is the PET sheet of *Kirigami Actuators*, which the benchmark
below uses.

**Loading.** The sheet is stretched by Δ along x; `spec["boundary"]` chooses how it is held:

| `type` | Edges | Use |
|---|---|---|
| `clamped` (default) | x = 0 fixed, x = L moved by Δ, no rotation at either end | tensile-tester grips, as in *Kirigami Actuators* |
| `roller` | the ends move only along x and may slide sideways and rotate | uniaxial stress |
| `biaxial` | all four edges move outward along their normals | equal-biaxial strain |

`"in_plane": true` holds the sheet flat and drops bending: a membrane model, the analogue of the
plane calculations often used for rotating-unit kirigami.

**Validation.** The engine reproduces the finite-element results of
[*Kirigami Actuators*](https://pubs.rsc.org/sm/article-abstract/13/48/9087/585682/Kirigami-actuators)
(Dias *et al.*, *Soft Matter* **13**, 9087 (2017)), co-authored by this project's maintainer, with the
paper's material and boundary conditions: the single cut, two interacting cuts, and the pitch,
roll and yaw actuators.

![summary](results/configs/fig5a_summary.png)

The new loading modes are checked on rotating-squares kirigami, the level-1 pattern of
Cho *et al.* (*PNAS* **111**, 17390 (2014)), written `P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4`. Under equal-biaxial load the panels counter-rotate
uniformly and the cut band strains equally in x and y; thinner hinges move the response toward
the rigid rotating-squares mechanism; and the out-of-plane buckling stretch scales as h², as
plate theory predicts.

![Rotating squares: in-plane biaxial deformation, rotation against strain, and buckling against thickness](results/rotating_squares/rotating_squares.png)

### Cells in series

Cells placed one after another along the pull carry the same force. Identical cells share the
stretch: the three ribbons of a chain of pitch cells all turn, in the same direction, by 66 to
68° at 6 % stretch. Different cells deploy in sequence. In the [A, B; B, A] supercell of pitch
(A) and roll (B) cells above, the roll cells buckle first and take up almost the whole stretch;
as they open, the force in each row rises until the pitch cells tilt too, from about 7 % stretch,
reaching 36–37° at 10 % while the roll cells reach 67°. Both rows behave the same way.

| Chain of three pitch cells (415 × 60 mm) | Pitch and roll, [A, B; B, A] (290 × 121 mm) |
|:---:|:---:|
| ![pitch chain](results/configs/pitch_chain.gif) | ![pitch and roll supercell](results/configs/pitch_roll_2x2.gif) |

The design is built by [`scripts/build_pitch_roll.py`](scripts/build_pitch_roll.py) and simulated
with `python scripts/kirigami_cli.py simulate specs/pitch_roll_2x2.json` (about 1.5 hours on a
laptop).

[`BENCHMARK.md`](BENCHMARK.md) has the models, the mesh, how to run every case, the comparisons
and the limits of each.

## 4. The KiriSMILES platform

The notation, the engine, the job queue and the results store make up one platform, and every
way in, for people or for agents, reaches the same operations and the same stored results.

The present version is meant to run locally, on your own computer or a machine shared by a
trusted group. A public service for the whole community would need more: accounts and roles,
a database for many users, separate machines for queries and for simulations, and backups.
The notation, the design identity and the operations are what such a service would build on.

- **Command line.** `scripts/kirigami_cli.py` validates, previews, simulates and exports designs,
  printing one line of JSON for each command.
- **Python API.** `kirigami/` can be used directly from your own scripts.
- **Web app.** Kirigami FEM Studio draws designs, runs the solver and shows the results.
- **MCP server.** Claude Code and other MCP clients can check, preview, simulate and export
  designs as tools. The repository's `.mcp.json` registers it for Claude Code; with `--http` it
  runs as one server for several clients, people or agents, at once.
- **Results stored by design.** Every run is found by the geometry key of its design, so a
  design that was already simulated with the same settings is returned without solving again.
- **One run engine.** The web app, the MCP server and batch scripts share one job queue
  (`kirigami/jobs.py`), which runs one solve at a time on the machine and keeps a record of every
  job.
- **Fabrication.** Laser-cut SVG/DXF and 3D-print STL files can be exported from any design.
- **In and out.** A laser-cut SVG or DXF can be imported as a string, so an existing design
  joins the platform in one step, and the finite element mesh of any design can be exported
  for other codes (gmsh, Abaqus, Nastran, VTK, XDMF), or as a MuJoCo model for robotics
  (below).

[`TOOLS.md`](TOOLS.md) has the commands and details.

### Kirigami in MuJoCo, for robotics

Any design can also be exported to [MuJoCo](https://mujoco.org), the physics engine used for robot
learning, where it can be put in a robot scene, simulated in many copies at once on a GPU
(MuJoCo Warp, MJX) for training or design sweeps, or used as a digital twin of a kirigami gripper or
skin. The design's mesh becomes a MuJoCo 2D flex shell, clamped at one end and held by a grip at the
other:

```bash
pip install "mujoco>=4.0.1"
python scripts/kirigami_cli.py mesh specs/<design>.json              # the design's mesh (mesh.vtk)
python scripts/export_mujoco.py --mesh results/runs/<name>/mesh.vtk --L 120 --nu 0.38 --out design.xml
```

`scripts/mujoco_check.py` computes MuJoCo's quasi-static force–strain curve of a design and compares
it with the FEniCSx engine, and `scripts/mujoco_gif.py` renders a gripper pulling the sheet.

**How far to trust it.** MuJoCo's flex is built for speed, not as a verified plate element. On an
uncut sheet (`scripts/pristine_fenics.py`, `scripts/pristine_mujoco.py`, `scripts/mujoco_uncut.py`),
MuJoCo 4.0.1 reproduces the in-plane stiffness exactly and the buckling load under compression within
1%, but its bending has no Poisson coupling: any deformation with Gaussian curvature costs the energy of
a plate with ν ≈ −1/3 whatever ν is given, so twisting is 1.3× (ν = 0) to 1.9× (ν = 0.38) too stiff
([MuJoCo issue 3960](https://github.com/google-deepmind/mujoco/issues/3960)). The flex also has only
linear triangles and no static solver, so a quasi-static pull is computed by dynamic relaxation.

**Corrected bending.** `scripts/mujoco_check.py --bending kirchhoff` replaces MuJoCo's bending with
a discrete Kirchhoff plate that has the Poisson coupling (`kirigami/kirchhoff_bend.py`), added through
MuJoCo's passive-force callback; MuJoCo itself is unchanged and keeps its membrane. On the uncut sheet
it brings twisting to within 1% and every other test within 2%.

For the alternating pattern `P5x40S1/2O0[V36@0,0]N20E4` (PET, ν = 0.38):
- Before buckling, MuJoCo is 10% stiffer with either bending: linear triangles on a coarser mesh. It
  falls to 6% on the FEniCSx mesh.
- Both codes buckle at the same strain, with the same pattern of tilted flaps.
- After buckling, MuJoCo's built-in bending gives a force 24–26% too high and a largest deflection
  13–17% too low. The corrected bending gives the force within 2–4% and the deflection within 2%,
  up to about 4% strain.
- Beyond about 5% strain, both bendings fall below FEniCSx (−13% in force at 20% strain with the
  corrected one): both are linear in the node positions, exact only for small rotations.
- The dynamic relaxation uses a mass factor of 12 (the default); with 6, a buckled sheet can keep
  ringing without converging.

![MuJoCo vs FEniCSx](results/mujoco_check/fig_mujoco.png)

Use MuJoCo for robotics, dynamics and large-scale studies, and the FEniCSx engine for accurate forces
and large deformations. All MuJoCo results here use MuJoCo 4.0.1 (`pip install "mujoco>=4.0.1"`).

### Designing kirigami by talking to an AI assistant (MCP)

**What MCP is.** The [Model Context Protocol](https://modelcontextprotocol.io) is a standard way to
plug tools into an AI assistant. This repository includes an MCP server, so an assistant such as
[Claude Code](https://claude.com/claude-code) can check, draw, simulate and export kirigami
designs for you. You describe what you want in plain language; the assistant picks the tools,
runs them, and shows you the results. You do not need to learn the commands or the notation
first.

**Setting it up (once).**

1. Install the MCP Python package: `pip install "mcp>=2.3,<3"`. The repository's `.mcp.json`
   starts the server with `python`, so start `claude` from a terminal where the `.venv` is active
   (on macOS and Linux a plain `python` may not exist outside it).
2. Start Docker Desktop if you want simulations. Checking and drawing designs work without it.
3. Run `claude` in this repository. It finds the server through the repository's `.mcp.json` and
   asks you to approve "kirismiles": choose yes. Typing `/mcp` shows the server and its tools;
   press Esc to return to the prompt.

**Using it.** Type a request at the normal prompt. The first time the assistant uses a tool, it
asks for permission; you can allow the kirismiles tools for the rest of the session.

**An example session.** The request:

> *Check the alternating pattern `P5x40S1/2O0[V36@0,0]N20E4` on a 120 × 60 mm sheet, show me
> what it looks like, and simulate it to 10 % stretch.*

The tool calls an assistant makes for it, with the results of a real run through the server:

| Step | Tool | Result |
|---|---|---|
| 1 | `check_design` | valid: 50 cuts, geometry key `7acc55b51e60` |
| 2 | `preview_design` | a picture of the pattern (left below) |
| 3 | `buckle` | stiffness 0.523 N/mm; buckles out of plane at Δ_c = 0.109 mm (10 s) |
| 4 | `start_simulation` | job `7a8fe7e5` queued: Δ/L up to 10 % in 30 steps |
| 5 | `wait_for_job` (repeated) | progress reports (26 %, 49 %, 73 %, 97 %), then done after about 20 min |
| 6 | `show_run` | max lift 3.4 mm, final force 0.076 N; the final shape and stress–strain curve (below) |

![What the assistant saw: the checked design, the sheet at 10 % stretch, and the stress-strain curve](results/tools/mcp_example.png)

From these results the assistant can explain what happened: the slits open into a lattice of
tilted ribbons, the sheet becomes soft once it buckles, and the peak local strain stays below
the 2 % yield estimate all the way to 10 % stretch.

**More things to ask.**

- *"Design a pattern of staggered slits that is valid on a 100 × 50 mm sheet, and show it."*
- *"Why is `V30@0,0;H30@0,0` invalid, and how do I fix it?"*
- *"Preview the pitch cell from the samples, then make its ribbon 10 mm longer."*
- *"Compare the buckling stretch of these two designs."*
- *"Export laser-cut files for the design we just checked."*
- *"Turn my laser-cut file `my_cut.svg` into a string, check it, and simulate it."*
- *"Export the mesh of this design so I can run it in Abaqus."*
- *"Show me the results of my last simulation."*

Simulations take minutes and run one at a time; you can keep working while one runs, and it
keeps running even if you close the session. If the same design was already simulated with the
same settings, the stored result comes back at once instead.

![The KiriSMILES platform: who uses it, what its server offers, and where the work goes](results/engine/server.png)

To keep one server running for several clients, start it with
`python mcp_server/server.py --http --port 8765` and connect each client with
`claude mcp add --transport http kirismiles http://127.0.0.1:8765/mcp`. It has no
authentication, so keep it on your own machine or a trusted network. [`TOOLS.md`](TOOLS.md#mcp-server-kirigami-tools-for-ai-assistants)
lists every tool and explains how jobs are run.

The server points an assistant to a one-page version of the notation. With `--knowledge guide`
it also serves a [design guide](mcp_server/design_guide.md) for assistants with no background in
mechanics: what the numbers mean and which way each part of a design moves them, fitted to the
stored runs, so it changes as more designs are simulated. For experiments on what a model knows
by itself, `--knowledge none` withholds every help page and `--blind` withholds the stored
results ([details](TOOLS.md#limiting-what-the-assistant-is-told-experiments)).

## How to get involved

Kirigami informatics needs more than one group's designs. Ways to help:

- **Write your designs in KiriSMILES.** If the notation cannot express a design of yours, please
  open an issue with a figure or cut file: those cases decide how the notation grows.
- **Share designs and results.** Strings or specs from your papers, with simulated or measured
  results, are the start of the open dataset.
- **Propose and discuss extensions** to the notation, such as graded patterns or several lattice
  bands, in the issues.
- **Improve the software:** the solver and its benchmark, the checks, the tools, and the
  documentation.

## Who's behind the project?

KiriSMILES was started by Paul Z. Hanakata, a co-author of *Kirigami Actuators*, as the
open-source companion to that work, and is developed in the open. Contributors are welcome.

## Citing

If you use KiriSMILES, please cite the paper:

> P. Z. Hanakata, *KiriSMILES: a line notation and open platform for kirigami design,
> simulation, and AI agents*, [arXiv:2612.00034](https://arxiv.org/abs/2612.00034) (2026).

```bibtex
@misc{hanakata2026kirismiles,
  title         = {{KiriSMILES}: a line notation and open platform for kirigami design,
                   simulation, and {AI} agents},
  author        = {Hanakata, Paul Z.},
  year          = {2026},
  eprint        = {2612.00034},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.soft},
  url           = {https://arxiv.org/abs/2612.00034}
}
```

GitHub's "Cite this repository" button gives the same reference (from `CITATION.cff`). For the
actuator benchmark, please also cite Dias *et al.*, *Soft Matter* **13**, 9087 (2017).

## References

- Dias *et al.*,
  [Kirigami actuators](https://pubs.rsc.org/sm/article-abstract/13/48/9087/585682/Kirigami-actuators),
  *Soft Matter* **13**, 9087 (2017).
- Cho *et al.*,
  [Engineering the shape and structure of materials by fractal cut](https://doi.org/10.1073/pnas.1417276111),
  *PNAS* **111**, 17390 (2014).
- Weininger, SMILES, *J. Chem. Inf. Comput. Sci.* **28**, 31 (1988).
- Krenn *et al.*, SELFIES, *Mach. Learn.: Sci. Technol.* **1**, 045024 (2020).
- Lejeune, Mechanical MNIST, *Extreme Mechanics Letters* **36**, 100659 (2020).

## License

[MIT](LICENSE).

SMILES is used here to describe the kind of notation. This project isn't affiliated with Daylight
Chemical Information Systems.

**Third-party software.** KiriSMILES uses, but does not include, the following. Their own
licences apply to them:

| Package | Licence |
|---|---|
| FEniCSx: DOLFINx, UFL, FFCx | LGPL-3.0-or-later |
| Basix | MIT |
| PETSc, SLEPc, petsc4py, slepc4py | BSD-2-Clause |
| MUMPS (in the FEniCSx container) | CeCILL-C |
| gmsh | GPL-2.0-or-later, with the Gmsh exception |
| NumPy, SciPy, mpi4py | BSD-3-Clause |
| Matplotlib | Matplotlib licence (PSF-based) |
| MCP Python SDK | MIT |

The solver runs in the official `dolfinx/dolfinx` container, which this repository does not
redistribute. Because the meshing calls gmsh's Python interface, anyone who distributes this
code bundled with gmsh must follow the GPL for that bundle; the KiriSMILES source itself remains
MIT. Abaqus, Nastran and COMSOL are trademarks of their owners; the mesh export only writes
files in their input formats, and no code or endorsement of theirs is involved.

**Use of AI tools.** Much of this code was written with Claude Code (Anthropic), directed and
checked by the author. Every change is covered by the tests in `tests/`, and every design in the
paper is checked by `scripts/check_strings.py`.

## Layout

```
BENCHMARK.md           validation of the simulation engine: models, mesh, loading, results, limits
TOOLS.md               command line, Python API, web app and MCP server
tutorials/             step-by-step walkthroughs: command line, web app, AI assistant (MCP)
KIRISMILES.md          the notation: specification, with figures
kirigami/kirismiles.py  parse, canonical form, geometry key, validity checks
kirigami/grammar.py    lattice form of the notation: encode/decode, cut-set hash, features
kirigami/geometry.py   pattern generators, tiling, and gmsh meshing (slits, slots, windows)
kirigami/fvk.py        FvK plate: in-plane solve, linear buckling (SLEPc), post-buckling
kirigami/shell.py      geometrically exact Kirchhoff-Love shell (large rotations; clamped,
                       roller, biaxial and in-plane loading)
kirigami/strain.py     local material strain (membrane + bending) from displacement snapshots
kirigami/spec.py       JSON design specs: format, defaults, validation
kirigami/api.py        buckle / simulate / export / mesh from a spec (runs in the container)
kirigami/export.py     laser-cut SVG/DXF and 3D-print STL
kirigami/importer.py   laser-cut SVG/DXF back to a KiriSMILES string (curves, units, nesting)
kirigami/jobs.py       run engine: job queue, one solve at a time, job records, orphaned-run recovery
kirigami/mjcf.py       a design's mesh as a MuJoCo 2D flex (MJCF)
kirigami/kirchhoff_bend.py  corrected bending for MuJoCo (discrete Kirchhoff plate, with the Poisson coupling)
scripts/kirigami_cli.py  one JSON-in/JSON-out entry point for people and agents
webapp/                local web app (server.py + static/index.html): samples, editor, run, GIF
mcp_server/server.py   MCP server: the tools for AI assistants (registered in .mcp.json)
mcp_server/notation_short.md, design_guide.md  its help pages for assistants
scripts/               paper-reproduction drivers, plotting, GIF rendering
specs/                 example design specs
specs/rs_thickness/    rotating-squares validation runs (thickness, loading, hinge width)
specs/star/            multistable star pattern runs (three hinge widths, neo-Hookean membrane)
specs/corpus/          20 kirigami designs from the literature as strings (scripts/corpus.py,
                       scripts/corpus_tex.py for a LaTeX table, scripts/make_piecewise_corpus.py
                       for the graded and random-link strings)
scripts/export_mujoco.py  a design's mesh -> MuJoCo model (MJCF)
scripts/mujoco_check.py   MuJoCo vs FEniCSx force-strain of a design (dynamic relaxation), figure
scripts/mujoco_gif.py     GIF of a gripper pulling the sheet in MuJoCo
scripts/pristine_*.py     uncut-sheet check of MuJoCo's membrane, bending and twist against FEniCSx
scripts/mujoco_uncut.py   uncut sheet relaxed in MuJoCo and its own buckling load, built-in vs corrected bending
results/mujoco_check/  MuJoCo comparison data, figures and GIFs
scripts/verify/        rigid-unit mode counts that check the hierarchical (fractal) cut strings
tests/                 tests of the notation, the import, the run engine, the MCP server and the MuJoCo export
scripts/check_strings.py  every simulated design survives geometry -> string -> geometry
scripts/build_pitch_roll.py  the [A, B; B, A] supercell of pitch and roll cells -> specs/pitch_roll_2x2.json
doc/                   developer guide: how the code fits together, where to start reading
results/single_cut/    Fig. 2 data and figures
results/configs/       multi-cut data (.npz), GIFs and figures
results/kirismiles/    figures of KIRISMILES.md (scripts/plot_kirismiles.py,
                       scripts/plot_notation_buildup.py)
results/rotating_squares/  rotating-squares check (scripts/plot_rotating_squares.py)
results/corpus/        corpus table and figure (scripts/corpus.py)
results/tools/         figures of TOOLS.md (scripts/plot_api_workflow.py, screenshot_webapp.py)
results/runs/<name>/   outputs of CLI runs (spec, JSON summaries, cut files, GIFs)
run.sh                 runs a command in the FEniCSx container
requirements.txt       Python packages for the host side (the solver is in Docker)
```
