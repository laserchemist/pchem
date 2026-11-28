# Instructor book
### Computational chemistry (CHEM 3376): from electrons to infrared spectra

This book covers all seven computational labs in `comp_chem/`. The **instructor notebooks** in `comp_chem/instructor/<lab>/`
are the other half of it: each holds the full solution, a sample answer for every written question (abstract, discussions,
conclusions), instructor notes, the plain answer key and the outputs of a complete reference run. Open the instructor
notebook next to this book when you prepare a session.

Contents: 1. Purpose and learning goals · 2. Theory background: the thread through all seven parts · 3. Schedule ·
4. Setup and distribution · 5. The answer checks · 6. Part-by-part notes (theory in brief, the goal of each part, questions
students ask, reference values, teaching points, every check and the mistakes it recognises) · 7. Assessment ·
8. Troubleshooting · 9. Maintaining the material · 10. Further reading

**If electronic-structure theory or simulation is not your field,** read §2 first (about 20 minutes), then, before each
session, the "Theory in brief" and "Goals, part by part" of the parts you will run. That is enough to answer the questions
students ask during a session; the reference values and check tables are for looking things up while you circulate.

## 1. Purpose and learning goals

**One lab, seven parts.** The computational investigation is *one* lab of the course, about a week, divided into
seven short parts (40–100 minutes each) so that each part carries one idea: six guided parts over two 3-hour sessions,
then the project (Part 7). Call them parts, not labs, when you introduce them: seven "labs" sounds like seven weeks.

The parts take physical chemistry juniors and seniors from the hydrogen atom to a dynamical simulation of an infrared spectrum,
with the physics in front and the code kept short. By the end, students should be able to:

1. explain the variational principle and the Born–Oppenheimer potential energy surface, and compute surfaces with
   Hartree–Fock, full CI, MP2, coupled cluster and DFT, including spin states;
2. explain electron correlation and basis-set convergence, and why wavefunction methods can be improved systematically
   (and why agreement with experiment is not the same as convergence);
3. obtain harmonic frequencies from curvature, and normal modes from the mass-weighted Hessian;
4. solve the 1-D vibrational Schrödinger equation on a grid, and relate anharmonicity, zero-point energy, overtones and isotope
   shifts to the shape of the curve;
5. predict IR activity from symmetry and from dμ/dQ, and connect the CO₂ bend to the greenhouse effect;
6. build and *test* a machine-learned potential energy surface (Gaussian process) with symmetry-adapted coordinates;
7. integrate Newton's equations (velocity Verlet), choose a time step, and compute a spectrum from the Fourier transform of
   the dipole moment;
8. communicate a computational result as an abstract, conclusions and figures.

The ML/MD part follows research practice in a form undergraduates can complete: symmetry built into the inputs, sampling by
normal-mode displacement, held-out test sets, harmonic frequencies checked against the reference, a physically motivated dipole
model, and classical (not ring-polymer) dynamics.

**The course format.** Every part has the course initialization cell, an **Abstract** cell at the top (written last), short
scaffolded code (`x = ...` blanks, usually one to three per question) with a 💡 hint under each question, answer checks after
each question (`lab.check('2.1')`), discussion questions answered in markdown, a practice quiz (jupyterquiz), **Conclusions**,
a **Reflection**, `lab.score()` and the course **Submit** button. Students then export a PDF to Canvas.

## 2. Theory background: the thread through all seven parts

The seven parts follow one chain of ideas: **electrons → a potential energy surface → vibrations → an infrared spectrum**.
Each part adds one link. This section explains the chain at the level of an undergraduate physical chemistry course (Atkins
Topics 7–11 or McQuarrie & Simon Chapters 5–13 are enough background). Each part section in §6 then adds the details for
that part.

### 2.1 Two problems instead of one: the Born–Oppenheimer approximation
The Schrödinger equation for a molecule includes electrons and nuclei. Nuclei are at least 1836 times heavier than electrons,
so the electrons adjust almost instantly to wherever the nuclei are. The problem therefore splits in two:

1. **The electronic problem.** Fix the nuclei at positions **R** and solve for the electrons. The resulting energy E(**R**),
   including the nucleus–nucleus repulsion, is the **potential energy surface** (PES); for a diatomic it is a curve E(R).
2. **The nuclear problem.** The nuclei move on E(**R**). Its minimum is the equilibrium geometry; its curvature gives the
   vibrational frequencies; its depth gives the bond energy.

Parts 1–2 solve problem 1, the electronic problem. Parts 3–6 solve problem 2, the nuclear problem: Part 3 does it quantum
mechanically, Part 4 in the harmonic approximation and Part 6 classically. A consequence used in Part 3 is that isotopes share
one PES, because the electronic problem does not depend on the nuclear masses; only the masses in the nuclear problem change.

### 2.2 The electronic problem: how computational chemistry approximates ψ
Apart from one-electron systems such as H and H₂⁺, the electronic Schrödinger equation cannot be solved exactly. Every
method makes two choices.

- **A basis set.** Orbitals are written as sums of fixed functions centred on the atoms. Real atomic orbitals decay as
  e^(−ζr) (Slater functions). Codes use **Gaussians**, e^(−αr²), instead, because the product of two Gaussians on different
  atoms is another Gaussian, which makes every integral analytic and fast. The price is that a Gaussian is flat at the nucleus
  (it misses the cusp) and decays too quickly, so several Gaussians are combined to imitate one Slater function (STO-3G).
  More functions give a more flexible basis: minimal (STO-3G), split-valence (6-31G), then the correlation-consistent
  cc-pVDZ, cc-pVTZ and cc-pVQZ ("double-, triple-, quadruple-zeta"), built so that results converge as the basis grows.
- **A treatment of the electron–electron repulsion.** This is what the method names mean:

| method | idea | cost grows as* | improvable by a known path? | where |
|---|---|---|---|---|
| Hartree–Fock (HF) | each electron moves in the *average* field of the others; one Slater determinant | N⁴ | no (its error is the correlation energy) | Parts 1, 2 |
| MP2 | second-order perturbation theory on top of HF | N⁵ | partly (the series can misbehave) | Part 2 |
| CCSD, CCSD(T) | coupled cluster: add excitations of one, two (and, perturbatively, three) electrons out of HF | N⁶, N⁷ | yes: CCSD → CCSD(T) → CCSDT … | Part 2 |
| Full CI | every determinant that fits in the basis: exact *within that basis* | exponential | exact in the basis | Part 1 (H₂) |
| DFT (B3LYP) | the energy as a functional of the density; an approximate exchange–correlation functional | ≈ N³–N⁴ | no: functionals are chosen, not converged | Parts 1, 4–7 |

\*N is the number of basis functions; doubling it makes HF about 16 times slower and CCSD(T) about 128 times slower.

Four ideas recur throughout:

- **The variational principle.** For any trial wavefunction, ⟨H⟩ ≥ E₀. Lowering the energy by adjusting parameters
  therefore moves toward the truth, and a larger basis can only lower (or keep) a variational energy. HF, full CI and the
  STO-nG fits of Part 1 are variational. MP2 and coupled cluster are *not*, so a lower MP2 energy is not automatically a
  better one.
- **Correlation energy.** E_corr = E_exact − E_HF. It is under 1 % of the total energy but as large as the chemistry: for
  CO it is about −8 eV, comparable to the 11 eV bond energy. HF also fails qualitatively when bonds break: it dissociates H₂ into a
  half-ionic mixture (Part 1).
- **Systematic improvability.** Wavefunction methods form a ladder of method and basis, and climbing it converges toward the
  exact answer. DFT is cheaper and often as accurate, but it has no ladder: when B3LYP is wrong (O₂'s bond energy, N₂O's
  dipole), there is no next step to take. That is why Part 1 uses full CI where it is affordable, and DFT for O₂ and the
  triatomics.
- **Agreement is not convergence.** A method can match experiment through a cancellation of errors. CCSD(T)/cc-pVTZ gives
  CO's frequency almost exactly while its bond length is still 0.004 Å too long (Part 2).

### 2.3 The nuclear problem: vibrations from the surface
- **Harmonic approximation.** Near the minimum, E ≈ E_e + ½k(R − R_e)². This gives ν̃ = (1/2πc)√(k/μ), with μ the
  reduced mass. For a polyatomic molecule, the 3N × 3N matrix of second derivatives (the **Hessian**), divided by √(mᵢmⱼ)
  (mass weighting), has eigenvalues ω² and eigenvectors called the **normal modes**. A linear molecule has 3N − 5
  vibrations and a nonlinear one 3N − 6; the other five or six eigenvalues are translations and rotations, which come out
  near zero.
- **Beyond harmonic.** A real curve is anharmonic: levels crowd together as v increases, the fundamental lies below ω_e,
  overtones appear, and the zero-point energy is not exactly ω_e/2. Part 3 solves the 1-D Schrödinger equation numerically on
  the computed curve to get all of these.
- **Harmonic ≠ observed.** A computed harmonic frequency should be compared with the experimental harmonic constant ω_e, not
  with the observed fundamental. For CO the two differ by 2ω_e x_e ≈ 26 cm⁻¹, and for O–H stretches by more than
  150 cm⁻¹. B3LYP stretching frequencies in these parts come out 3–9 % above the observed fundamentals; bends vary in both
  directions (CO₂'s bend is 2 % low). This is why published work often applies empirical scale factors near 0.96.

### 2.4 From vibrations to infrared spectra
A vibration absorbs infrared light only if it changes the dipole moment. In the harmonic picture, the intensity is
proportional to (∂μ/∂Q)², the squared derivative of the dipole along the normal mode. This is the gross selection rule. Two
consequences run through the parts:

- **Symmetry decides activity.** Homonuclear diatomics (O₂, N₂) have no dipole at any bond length, so they are IR-inactive.
  CO₂'s symmetric stretch keeps the centre of inversion and therefore keeps μ = 0, so it is inactive. The bend and the
  antisymmetric stretch break the symmetry and are active. In a molecule with a centre of inversion, no mode is both IR- and
  Raman-active (the rule of mutual exclusion).
- **Why CO₂ is a greenhouse gas.** Earth radiates like a 288 K black body peaking near 565 cm⁻¹, and CO₂'s IR-active bend
  (667 cm⁻¹) sits right under that peak. N₂ and O₂, the bulk of the atmosphere, have no IR-active vibration at all.

### 2.5 Making the surface cheap: machine learning (Part 5)
Molecular dynamics needs the energy and forces 10⁴–10⁵ times, and a B3LYP energy costs about a second, so running DFT at every
step would take hours. Instead, compute a few hundred DFT energies at sampled geometries and fit a smooth function through them.
That function is a **machine-learned potential**. The fit uses a **Gaussian process (GP)**, which predicts the energy at a
new geometry as a weighted average of the training energies, weighted by how similar the geometries are. The similarity
measure, called the **kernel**, has length scales learned from the data, and the GP also reports its own uncertainty. Three
habits from research practice are built in:

- **Inputs that respect the physics.** Energy does not change when the molecule moves, rotates or swaps identical atoms, so the
  model sees bond lengths and cos θ, not Cartesian coordinates.
- **Honest testing on data the model never saw.** The training error says little; the error on held-out test points is what
  counts.
- **Physical checks.** The harmonic frequencies of the GP surface must reproduce the DFT ones.

ML potentials interpolate well and extrapolate badly: away from the training data the GP's prediction reverts to the mean,
although its uncertainty grows so that it "knows" it is guessing.

### 2.6 Letting the nuclei move: molecular dynamics (Part 6)
Classical MD integrates Newton's equations, mᵢẍᵢ = −∇ᵢE, in small time steps. Velocity Verlet is the standard integrator: it
is time-reversible and conserves energy without long-term drift, and its energy error scales as Δt². The time step must be
about 1/20 of the fastest vibrational period: 0.5 fs for CO₂ (a period of 14 fs) and 0.25 fs for molecules with X–H
stretches.

The IR spectrum comes out of the dynamics directly. A molecule absorbs at frequency ω when its dipole oscillates at ω, so the
spectrum is the Fourier transform of μ(t), or equivalently of the dipole autocorrelation function. Unlike a harmonic
calculation, MD includes anharmonicity, coupling between modes, rotation (which gives P and R branches) and temperature.
What classical MD lacks is quantization: there is no zero-point energy and there are no discrete levels, so at 300 K the band
positions sit close to the harmonic values rather than at the quantum fundamentals of Part 3.

### 2.7 Units used in the code
`labkit` works in **eV, Å, amu and fs** (and cm⁻¹ for wavenumbers, D for dipoles). PySCF works in atomic units
(hartree = 27.2114 eV, bohr = 0.529177 Å). Most wrong answers are unit errors, which is why the checks diagnose factors such as
27.2114, 0.529177, 1000 and 2π. In MD, with forces in eV/Å and masses in amu, acceleration = F/m × `lk.ACC` in Å/fs²
(`lk.ACC` = 0.009648).

### 2.8 Misconceptions to watch for
- "A lower energy is always better." This holds only for variational methods, and only when comparing the same system.
- "It agrees with experiment, so it is right." Agreement can come from cancelling errors (Part 2), and the comparison must be
  like with like (harmonic vs ω_e; the B3LYP minimum vs the experimental r_e).
- "The harmonic frequency is what the spectrometer measures." See §2.3.
- "IR activity depends on how polar the molecule is." It depends on whether the vibration *changes* the dipole: CO₂ has no
  dipole but absorbs strongly, and CO has a tiny dipole but a strong band.
- "The ML model is a black box that knows chemistry." It knows only its training data, as Part 5 Section 5 shows.
- "MD is a quantum simulation." The nuclei move classically; only the surface they move on comes from quantum mechanics.

### 2.9 Coding with PySCF: the calls the parts use
Slides 18–20 of the introductory slide show (§3) teach this to students; this is the same material as an instructor's
quick reference. Every call below was run on PySCF 2.14. PySCF is free, open-source quantum chemistry in Python
(Sun et al. 2018, 2020; §10), so a calculation is ordinary Python, and the parts wrap these calls in short functions such as
`co_energy(r, method, basis)` (Part 2) or `co2_mf(X)` (Part 4).

**Three steps to an energy** (slide 18):

```python
from pyscf import gto, scf
mol = gto.M(atom="C 0 0 0; O 0 0 1.128",           # "Element x y z; ..." in Å (unit="Angstrom" is the default)
            basis="cc-pvdz", charge=0, spin=0, verbose=0)
mf = scf.RHF(mol).run()
print(mf.e_tot * 27.2114, "eV")                      # e_tot is always in hartree
```

`spin` in PySCF is the number of unpaired electrons, N_α − N_β = 2S, **not** the multiplicity: the H atom is `spin=1`,
triplet O₂ is `spin=2`, closed-shell molecules are `spin=0`. An odd electron count with `spin=0` stops with `RuntimeError: Electron number 1 and spin 0 are not
consistent` (PySCF adds the reminder that `mol.spin = 2S`), the most common first error in Part 1.

**One line per method** (slide 19). Each correlated method takes the converged Hartree–Fock object `mf` as its input:

| method | code | returns | used in |
|---|---|---|---|
| Hartree–Fock, closed shell | `mf = scf.RHF(mol).run()` | `mf.e_tot` | Parts 1–2 |
| Hartree–Fock, open shell | `mf = scf.UHF(mol).run()` | `mf.e_tot` | Part 1 |
| MP2 | `pt = mp.MP2(mf).run()` | `pt.e_tot`, `pt.e_corr` | Part 2 |
| CCSD and CCSD(T) | `c = cc.CCSD(mf).run()` | `c.e_tot`; CCSD(T) = `c.e_tot + c.ccsd_t()` | Part 2 |
| Full CI | `fci.FCI(mf).kernel()` | a tuple (energy, CI vector): take `[0]` | Part 1 (H₂) |
| DFT (B3LYP), closed shell | `mf = dft.RKS(mol); mf.xc = "b3lyp"; mf.kernel()` | `mf.e_tot` | Parts 1, 4–7 |
| DFT, open shell | `dft.UKS(mol)`, same pattern | `mf.e_tot` | Part 1 (O₂) |

Pitfalls the checks catch: `ccsd_t()` returns only the triples *correction*, not a total energy; `fci.FCI(...).kernel()`
returns two things; for O₂'s closed-shell singlet use `dft.RKS` (a `UKS` with `spin=0` breaks symmetry and gives a misleading
0.45 eV gap, §6 Part 1). For scale: HF, MP2, CCSD and CCSD(T) for CO in cc-pVDZ together take about a second.

**Beyond the energy** (slide 20). All in atomic units; the parts convert at once (1 hartree = 27.2114 eV,
1 bohr = 0.529177 Å):

| property | code | shape and units | used in |
|---|---|---|---|
| dipole moment | `mf.dip_moment(unit="Debye")` | 3 numbers (x, y, z), D | Parts 2, 4 |
| dipole from a correlated density | `mf.dip_moment(dm=c.make_rdm1(ao_repr=True), unit="Debye")` | D (unrelaxed density) | Part 2 (CCSD) |
| energy gradient (−force) | `mf.nuc_grad_method().kernel()` | (N, 3), hartree/bohr | Part 7 |
| Hessian | `mf.Hessian().kernel()` | (N, N, 3, 3), hartree/bohr² | Part 4 |

The Hessian's (N, N, 3, 3) layout is why Part 4 transposes it to (N, 3, N, 3) before reshaping to 3N × 3N; a student who
reshapes directly gets the right units but rows and columns in the wrong order, and the Part 4 check says so. Two habits
worth insisting on: `verbose=0` in `gto.M` (otherwise PySCF prints pages per calculation), and checking `mf.converged` when a
geometry is far from equilibrium (sampled geometries in Parts 5 and 7).

## 3. Schedule

| | content | time | compute (2 cores) | notes |
|---|---|---|---|---|
| **Session 1** | Introduction (20–25 min): the slide show `comp_chem/slides/intro.html` (see below) | | | have students run the Software check while you present; running the first H-atom example together helps |
| | Part 1 `comp01_H2_O2`: H atom → Gaussians → variational principle → H₂⁺ → H₂ → O₂ | 100 min | 1 min | |
| | Part 2 `comp02_CO_ab_initio`: CO ab initio and basis sets | 45 min | 2 min | saves the CO curve for Part 3 |
| | Part 3 `comp03_CO_vibrations`: vibrational levels | 40 min | seconds | the most mathematical part; can be finished at home |
| **Session 2** | Recap (10 min): normal modes, IR selection rule | | | |
| | Part 4 `comp04_CO2_normal_modes`: CO₂ harmonic analysis and IR | 50 min | 25 s | saves modes for Parts 5–6 |
| | Part 5 `comp05_CO2_ML_surface`: ML surface | 60 min | 1.5 min | saves the surface for Part 6 |
| | Part 6 `comp06_CO2_MD_IR`: MD and the IR spectrum | 60 min | 3 min | |
| | Project briefing (10 min): assign molecules, show an example abstract | | | |
| **Project** | Part 7 `comp07_project`: project, abstract and figures | 4–6 h of student time | 5–10 min | an office hour midway helps |

Parts 2 → 3 and 4 → 5 → 6 pass results through `comp_chem/results/`, but each part loads the reference copy from `data/` if the
student's file is missing (it prints which it used), so nobody is blocked. Part 6 refits the reference surface (2 s) if Part 5's
is missing.

**The introductory slide show.** `comp_chem/slides/intro.html` (22 slides, about 25 minutes; the "Start here" button on
`compute.html`) opens Session 1. It assumes no CHEM 3302: the question (why CO₂ and not N₂ or O₂), a one-line greenhouse
energy-balance model (Stefan–Boltzmann, albedo, forcing), the chain of ideas, the three quantum ideas students need, the
Born–Oppenheimer curve, the variational principle and the ladder of methods, normal modes, an animation of light's electric
field driving a molecular dipole, the selection rule and the greenhouse connection, ML and MD, then the seven parts and how
they run. **Slides 18–20 are the PySCF coding slides** (§2.9): three steps to an energy, one line per method, and the
property calls. Present them just before students open Part 1, or skip them if the class has coded with PySCF before. Every
slide has speaker notes (press **N**); **F** is full screen, ← / → move, and `intro.html#18` opens a given slide.

**Assign project molecules** so that the class covers several. Good pairings for discussion: N₂O vs CS₂ (both linear, with and
without an inversion centre), H₂O vs SO₂ (both bent; light vs heavy atoms). HCN and H₂O need Δt = 0.25 fs (set automatically).

## 4. Setup and distribution

### Software: installed automatically on first run
Nothing has to be installed on the hub image. Near the top of every part, the **📦 Software check** cell calls
`ensure_packages()` in `comp_chem/hub_setup.py`:

- If PySCF, scikit-learn or py3Dmol is missing or older than its minimum, the cell installs it with `pip install --user`
  into the student's home folder. The hub keeps that folder between sessions, so each student installs **once** (1–2 minutes,
  the first time they open any lab). After that, the cell only prints the versions, in about a second.
- The cell pins **PySCF 2.15.1**. If no wheel exists for that version on the hub's Python, it falls back to `pyscf>=2.4`. If
  `--user` is not allowed, as in some virtual environments, it falls back to a normal install. To change the version for
  every part, edit `REQUIRED` in `hub_setup.py`.
- If a package had already been imported at an older version in the running kernel, the cell asks the student to restart the
  kernel and run from the top.
- If the install fails, for example because the hub has no internet access, the cell prints ❌ with the end of pip's message.

**To avoid the first-run wait in class**, either ask students to open Part 1 and run the Software check before the first
session, or preinstall the packages in the hub image with `pip install -r comp_chem/requirements.txt` (pyscf, numpy, scipy,
matplotlib, scikit-learn, py3Dmol). The check then finds them and installs nothing. When 30 students install at once, the
downloads come from PyPI simultaneously; this works, but it is the slowest way to start a session.

The course's `shared-public/` must also provide `init.py`/`init_access.py` (`display_quiz`, `Table`, `json`, styling) and
`lab_submit.py`. gofer is not needed by these parts; the init files import it only if it is installed. PySCF has Linux and
macOS wheels and does not support native Windows, so students need the hub (or WSL).

### What students open
`compute.html` in the repository root (linked from the course's `index.html`) has a "Start here" button for the slide show
(§3) and one nbgitpuller button per part:
`https://temple.2i2c.cloud/hub/user-redirect/git-pull?repo=https%3A%2F%2Fgithub.com%2Flaserchemist%2Fpchem&urlpath=lab%2Ftree%2Fpchem%2Fcomp_chem%2F<lab>%2F<lab>.ipynb&branch=main`.
The first click pulls the repository into `~/pchem`; later clicks update it without overwriting the student's work
(nbgitpuller merges, keeping local changes).

### ⚠️ Keep solutions out of the students' copy
nbgitpuller copies the **whole repository** to every student, so anything in a public repository is visible to students.
`comp_chem/instructor/` (solutions, sample answers, plain answer keys) and `comp_chem/src/` (the sources, which contain the
solutions, and the plain keys) should therefore live in a separate **private** repository for staff, with the public
repository holding only the lab folders, `labkit/`, `data/`, `docs/student_handout.md` and `compute.html`. The build tool
writes both sets, so the simplest workflow is: keep the full tree in the private repository, and copy the student folders
to the public one after each build.

### Server resources
PySCF uses OpenMP and by default takes every core. On a shared hub, set `OMP_NUM_THREADS=2` in the spawner environment; the
compute times in §3 are for 2 cores. Memory stays well under 1 GB per student; the largest job is the optional
CCSD(T)/cc-pVQZ for CO (~0.5 GB).

### Before the first session
Open each part once on the hub with a **fresh** test account (so that the Software check really installs PySCF and you see how
long it takes) and run it top to bottom with the instructor notebook beside it (or run
`python tools/build_notebooks.py --execute` on the hub, about 10 minutes on 8 cores). Check that the quiz and the 3-D viewer
appear (the viewer needs JavaScript; without py3Dmol a matplotlib fallback appears), and click Submit once to confirm that
the record reaches `shared-public/submissions.json`.

## 5. The answer checks

The checks are the course's own, not gofer: `pchem_check.py` (one master copy, `src/_shared/pchem_check.py`, copied into
every lab folder by the build) reads the lab's answer key `answers_compNN.json`.

- **What students see.** `lab.check('4.1')` runs that question's tests on the notebook's variables and stops at the first
  failure. A pass shows ✅ with one sentence on why the result matters. A miss shows ❌ with feedback for *that* mistake: first
  the key's list of typical wrong answers for the test, then the lab's factor diagnoses (a missing hartree → eV conversion, a
  factor 1000, 2π, ...) and a wrong sign, then the test's hint. A leftover `...`, a missing `return` and an array index used
  as a value get their own messages. Students can retry as often as they like.
- **Written answers** (abstract, discussions, conclusions, reflection) are "open" checks: they pass when the markdown cell under
  the question holds enough of the student's own writing (60 characters for discussions, 300 for conclusions, 400 for the
  abstract; 600 for the Part 7 abstract), read from the *saved* notebook. They are checked for presence, not graded.
- **The record.** Every attempt is logged with a time stamp in `.compNN_check_log.json` next to the notebook, so it survives
  a kernel restart; `lab.score()` shows each question's status and attempts. The log is a plain file a determined student
  could edit: use it for feedback, not as the grade.
- **Submission.** `lab.submit(name, lab_id='Comp04')` calls `submit_lab` in `shared-public/lab_submit.py` with the score and
  the saved text of every written answer (`open_answers`). Records go to `shared-public/submissions.json`
  (or `~/submissions_local.json`). Students can resubmit; the latest counts.
- **Encoding.** The students' copy of each key is compressed and scrambled (format `pchem-key-1`) so it can't be read by
  opening or searching the file. This is not security: the checks run in the student's own kernel, so a determined student
  can decode the key, exactly as with gofer's test files. For grading, re-run submitted notebooks.

### The answer-key format
Each question has `tests`; each test is a Python expression in the notebook's variables, either
`{"value": "De_h2p", "answer": 2.787, "tol": 0.05, "hint": "...", "wrong": [...]}` or `{"assert": "len(E) == len(R)", ...}`.
A `wrong` entry is `{"answer": 16.39, "feedback": "You left out E(H)."}` or `{"when": "value > 100", "feedback": ...}`, where
`value` is the test's value and `answer` the key's answer. Optional fields: `needs` (names that must exist), `setup` (Python
run first, on a copy of the namespace, e.g. to build a reference from the student's own data), `show_value: false`, and `ok`
(the message on success). Parts whose numbers depend on each student's data or molecule (Part 7) use asserts on physics
(mode count, energy conservation, a finite-difference check of the gradient) rather than fixed numbers. The full format is in
the docstring of `pchem_check.py`.

**Editing a key:** edit the plain `src/<lab>/answers_compNN.json`, rebuild (`python tools/build_notebooks.py --only compNN`),
and run the lab once. The reference values in the keys came from complete runs of the instructor notebooks; every key was
also tested against simulated typical mistakes (§6), each of which gets its targeted message. By hand:
`python pchem_check.py encode KEY.json [OUT]` and `python pchem_check.py decode KEY.json [OUT]`.

## 6. Part-by-part notes

Reference values are from the executed instructor notebooks (PySCF 2.14.0, scikit-learn 1.9.1; B3LYP/def2-SVP unless
stated). The Software check installs PySCF 2.15.1 on the hub; a change of minor version should move results only in the
last digits, inside the check tolerances, but confirm it once with a test account (§4, *Before the first session*).
Students' values agree closely; the ML and MD numbers use fixed random seeds, so they are reproducible unless a student
changes the order of the random draws.

### Part 1 (`comp01_H2_O2`): from the hydrogen atom to O₂
25 checks (7 written). Abstract ≥ 400 characters, Conclusions `7c`, Reflection `8d`.

**Theory in brief.** The lab has one storyline: *start where the exact answer is known and add one difficulty at a time*,
so that students can see what each approximation costs.

- *The H atom* has the exact ground state ψ₁ₛ = e^(−r)/√π (atomic units), E = −½ hartree. Its radial distribution
  P(r) = r²R(r)² = 4r²e^(−2r) peaks at r = 1 bohr, even though ψ itself is largest at the nucleus. That contrast is the
  first discussion point. ψ has a **cusp** at the nucleus: a kink with slope −Zψ(0).
- *Gaussians vs Slater functions* (see §2.2): a Gaussian has zero slope at the nucleus, so it cannot form the cusp; a
  contraction of n Gaussians (STO-nG) approaches the Slater function, but R(0) stays too low (1.61 for STO-3G vs the
  exact 2).
- *The variational principle* turns the inability to solve the Schrödinger equation into an optimization problem: guess a
  form, minimize ⟨H⟩ over its parameters, and the minimum is an upper bound to the true energy. For one Gaussian,
  E(α) = 3α/2 − 2√(2α/π), which is lowest at α = 8/9π. For helium with both electrons in e^(−ζr),
  E(ζ) = ζ² − 27ζ/8, which is lowest at ζ = 27/16 = 1.69 < 2. Each electron screens the nucleus from the other; this is
  Hylleraas's 1929 calculation.
- *H₂⁺, the simplest bond.* The LCAO orbitals ψ± = (1s_A ± 1s_B)/√(2(1 ± S)), with S(R) = e^(−R)(1 + R + R²/3), give the
  bonding σg (constructive interference, density built up between the nuclei) and antibonding σu* (a node). Because H₂⁺
  has one electron, a large basis gives the exact answer, so the LCAO error can be measured. Letting ζ vary (ζ → 1.24 at
  R = 2 bohr) shows that the orbitals also *contract* in the bond. For strong students: the full explanation of bonding
  involves the kinetic energy as well as the potential energy (Ruedenberg). At equilibrium the virial theorem holds:
  2⟨T⟩ = −⟨V⟩.
- *H₂ adds electron–electron repulsion.* HF puts both electrons in σg, which forces the wavefunction to be 50 % ionic
  (H⁺H⁻) at every bond length. HF is good near R_e but dissociates badly. Full CI corrects this, and the difference is the
  correlation energy (§2.2), which grows as the bond breaks.
- *O₂, sixteen electrons.* The full-CI space grows combinatorially: C(28,9)·C(28,7) = 8 × 10¹² determinants for the
  triplet, against 784 for H₂ in the same 28 orbitals. That is the motivation for DFT: Kohn–Sham DFT replaces the
  many-electron wavefunction by the density and an approximate exchange–correlation functional (B3LYP mixes in 20 %
  HF exchange). O₂'s two highest electrons occupy two degenerate π* orbitals with parallel spins (Hund's rule), so the
  ground state is a triplet and O₂ is paramagnetic. As a homonuclear diatomic, it has no dipole and is IR-inactive.

**Goals, part by part**

| part | what students do | goal: what they should take away |
|---|---|---|
| 1 Born–Oppenheimer, atomic units | convert hartree → eV and bohr → Å | a PES is the electronic energy at fixed nuclei; the code works in atomic units, so every result needs a conversion |
| 2.1 H atom | code R₁ₛ and P(r); find the most probable radius | ψ² vs r²R²: probability density vs radial distribution; the exact answer is the benchmark for the rest of the lab |
| 2.2 Gaussians | code a normalized Gaussian and an STO-nG contraction; compare at r = 0 | why codes use Gaussians (fast integrals), what they get wrong (the cusp), and how contraction repairs it |
| 3.1–3.2 variational principle | minimize E(α) for one Gaussian and E(ζ) for He | the variational principle as a tool: optimizing a trial function gives an upper bound; screening in He |
| 3.3–3.4 basis sets | H-atom energy in five library basis sets | basis-set convergence toward −0.5 Eh; a basis is just a flexible trial function |
| 4.1–4.2 H₂⁺ LCAO | code S(R) and ψ±; compare LCAO with the near-exact orbitals | bonding and antibonding orbitals from interference; how good (and how limited) the textbook LCAO picture is |
| 4.3–4.5 H₂⁺ curve | potential energy curve, R_e, D_e; density and energy components | reading a PES (R_e, D_e, curvature); where the bonding density sits |
| 5.1–5.5 H₂, HF vs FCI | two curves, the correlation energy, ν̃ from the curvature | mean-field vs exact treatment of two electrons; why HF fails at dissociation; harmonic frequency from k and μ |
| 6.1–6.5 O₂ with DFT | count determinants; triplet vs singlet curves; ν̃, D_e | why exact methods cannot scale; DFT as the practical method; spin states and magnetism; IR inactivity of O₂ |

**Questions students ask**

- *"Why is P(r) zero at the nucleus if ψ is largest there?"* The volume of a shell of radius r goes as 4πr²dr, so there is
  almost no volume near r = 0.
- *"Is the DFT energy also an upper bound?"* No. With an approximate functional, DFT is not variational with respect to the
  exact energy, so its energies can be compared only with each other.
- *"Why is the singlet higher if it has paired electrons?"* Parallel spins avoid each other (exchange), which lowers their
  repulsion. The lab's closed-shell singlet is also not the true lowest singlet (see the teaching point below).

**Reference values and teaching notes.** The order builds from systems with exact answers to one without:

- **H atom, exact.** Radial functions R_nl and radial distribution functions for n = 1–3 (Atkins Table 8A.1); students
  code R_1s, P(r) and find r_mp = 1 bohr.
- **Gaussians.** Students code a normalized Gaussian and a contracted sum; STO-nG fits (ζ = 1; Hehre–Stewart–Pople 1969,
  Stewart 1970) give R(0) = 0.95, 1.38, 1.61, 1.88 for n = 1, 2, 3, 6 against the exact 2: the missing cusp.
- **Variational principle** (boxed statement, proof sketch, Hylleraas history box). One Gaussian: α = 8/9π = 0.283,
  E = −4/3π = −0.42441 Eh (STO-1G, a shape fit, is slightly higher at −0.42422: a good discussion point). Helium with
  e^{−ζ(r1+r2)}: ζ = 27/16, E = −2.84766 Eh (exact −2.903724; HF limit −2.861680). STO-nG energies with PySCF custom
  basis: −0.42422, −0.48116, −0.49491, −0.49983 Eh.
- **Library basis sets.** Errors above −0.5 Eh: STO-3G 909 meV, 6-31G 48, cc-pVDZ 20, cc-pVTZ 5.2, cc-pVQZ 1.5 meV. PySCF's
  STO-3G hydrogen uses ζ = 1.24 (molecular), so it is worse for the free atom than the ζ = 1 STO-3G (139 meV).
- **H₂⁺ LCAO.** Students code S(R) (S(2) = 0.5865) and ψ± along the axis. The plot compares LCAO with the exact-in-basis
  cc-pVTZ orbitals (diagonalizing the one-electron Hamiltonian) at R = 2 and 5 bohr: σg −0.6022 vs LCAO −0.5538 Eh,
  σu* −0.1671 vs −0.1609 at 2 bohr; −0.5221/−0.5192 and −0.4770/−0.4766 at 5 bohr. Minimal LCAO curve: R_e = 1.32 Å,
  D_e = 1.76 eV. Optimizing ζ in the LCAO at R = 2 bohr gives ζ ≈ 1.24 and D_e = 2.35 eV.
- **H₂⁺** (one electron, exact solution known): cc-pVTZ gives R_e = 1.0572 Å (exact 1.057), E = −0.602245 Eh
  (exact −0.602634), D_e = 2.787 eV (exact 2.793). The density plot shows charge built up between the nuclei; the
  energy-component plot shows the bond length as a balance between electronic attraction and 1/R.
- **H₂** (two electrons): full CI is exact in the basis and takes a fraction of a second. cc-pVTZ: HF 0.7344 Å, 3.63 eV,
  4587 cm⁻¹; FCI 0.7426 Å, 4.70 eV, 4409 cm⁻¹; exact 0.7414 Å, 4.748 eV, 4401 cm⁻¹. RHF dissociates far too high
  (half ionic); the correlation energy grows from −1.0 eV at R_e to −5.7 eV at 4 Å.
- **O₂**: 784 determinants for H₂ against 8.2 × 10¹² for O₂ in the same number (28) of orbitals, which motivates DFT.
  B3LYP/def2-SVP: triplet ground state, closed-shell singlet 1.71 eV higher; R_e 1.200 Å (expt 1.2075), 1697 cm⁻¹
  (expt 1580), D_e 5.53 eV (expt 5.21); dipole exactly zero.
- *Teaching points:* the real lowest singlet (a¹Δg, 0.98 eV) is open-shell, so the closed-shell gap overestimates it. Use
  `dft.RKS` for the closed-shell singlet; `UKS` with spin 0 breaks symmetry and gives a misleading 0.45 eV.
- *Common errors:* charge/spin for H₂⁺ (charge 1, spin 1); forgetting `[0]` after `fci.FCI(mf).kernel()`; the 10⁻²⁰
  in the force-constant conversion.
- *Setup:* the lab needs the course's `shared-public/` (`init.py` / `init_access.py`, which provide `display_quiz`, `Table`,
  `json`). PySCF does not have to be on the hub image: the Software check installs it the first time a student opens any
  lab (about a minute, once per student; see §4). gofer is no longer used by this part.

**Checks** and the typical mistakes they recognise

| check | what is tested (reference) | typical mistakes recognised |
|---|---|---|
| `abstract` | Abstract: written answer, ≥ 400 characters in the saved notebook | — |
| `1.1` | **Unit conversions.** `hartree_to_eV(1.0)` = 27.21 ± 0.001; `hartree_to_eV(-0.5)` = -13.61 ± 0.001; `bohr_to_angstrom(2.0)` = 1.058 ± 0.0001 | You divided by `HARTREE_TO_EV`; `hartree_to_eV` hands back its input unchanged; You divided by `BOHR_TO_ANG`; `bohr_to_angstrom` hands back its input unchanged |
| `2.1` | **Hydrogen 1s radial function.** `R_1s(0.0)` = 2 ± 1e-06; `R_1s(1.0)` = 0.7358 ± 1e-06; `np.allclose(P_1s, r**2 * 4 * np.exp(-2 * r))`; `r_mp` = 1 ± 0.011 | `R_1s(0)` is 1; That is the whole 1s orbital, ψ = e−r/√π; Your function grows with r; You multiplied by r, not r²; R(r) needs to be squared (a probability is \|ψ\|²); That is R² alone; The extra 4π is already included in R(r)'s normalization; `r_mp` is a whole number; r = 0 is where R(r) (and ψ) is largest, but P(r) is zero there; That is the height of the peak (the largest value of P); A peak at 2 bohr means P(r) used R instead of R² |
| `2.2` | **Gaussians and contracted Gaussians.** `gaussian_R(0.0, 1.0)` = 2.526 ± 1e-05; `gaussian_R(2.0, 0.5)` = 0.2033 ± 1e-06; `sto_ng_R(0.0, [1.0], [1.0])` = 2.526 ± 1e-05; `sto_ng_R(0.0, *STO[3])` = 1.613 ± 0.0001 | Without the normalization constant; Your exponent is −α r; The exponent is missing its minus sign; That is only the last Gaussian; The Gaussians were added without their coefficients |
| `3.1` | **Variational energy of one Gaussian.** `E_gauss(1.0)` = -0.09577 ± 1e-06; `alpha_best` = 0.2829 ± 0.003; `E_gauss_best` = -0.4244 ± 1e-05 | The square root is missing from the potential energy; That is the kinetic energy alone; That is the potential energy alone; `alpha_best` is a whole number; That is the end of the grid, where the energy is highest; That is the lowest energy, not the α where it happens; That is α, not the energy |
| `3.2` | **Helium: Hylleraas's problem.** `E_He(2.0)` = -2.75 ± 1e-06; `zeta_best` = 1.688 ± 0.002; `E_He_best` = -2.848 ± 1e-05 | That is ζ² − 4ζ; Sign; `zeta_best` is a whole number; That is the end of the grid, where the energy is highest; That is the lowest energy, not the ζ where it happens.; That is ζ, not the energy |
| `3.3` | **H atom in several basis sets.** `h_atom_energy('sto-3g')` = -0.4666 ± 1e-05; `all(b in E_H for b in ['sto-3g', '6-31g', 'cc-pvdz', 'cc-pvtz', 'cc-pvqz'])`; `E_H['cc-pvqz']` = -0.4999 ± 1e-05 | — |
| `3.4d` | Discussion: the variational principle: written answer, ≥ 60 characters in the saved notebook | — |
| `4.1` | **H₂⁺ LCAO orbitals.** `overlap_S(0.0)` = 1 ± 1e-09; `overlap_S(2.0)` = 0.5865 ± 1e-05; `psi_lcao(1.0, 2.0, -1)` = 0 ± 1e-09; `psi_lcao(1.0, 2.0, +1)` = 0.233 ± 1e-05; `psi_lcao(0.0, 2.0, -1)` = 0.5364 ± 1e-05 | The `R**2 / 3` term is missing; R² should be divided by 3; The factor `np.exp(-R)` is missing; σu* came out the same as σg; You divided by √2 only; The orbital isn't normalized; You divided by 2(1 ± S); For σu* the normalization uses 1 − S |
| `4.2` | **H₂⁺ energy function.** `h2plus_energy(1.057)` = -0.6022 ± 2e-05 | The energy is far too low for one electron; The energy is too high for H₂⁺; Close, but not the cc-pVTZ value |
| `4.3` | **H₂⁺ potential energy curve.** `len(E_h2p) == len(R_grid)`; `R_grid[np.argmin(E_h2p)]` = 1.06 ± 0.1 | `E_h2p` is a single number; Every energy is the same |
| `4.4` | **H₂⁺ bond energy.** `De_h2p` = 2.787 ± 0.05 | About 16 eV; That is E(H) on its own, in eV |
| `4.5d` | Discussion: where the bond comes from: written answer, ≥ 60 characters in the saved notebook | — |
| `5.1` | **H₂ energy: Hartree–Fock and full CI.** `h2_energy(0.7414, 'hf')` = -1.133 ± 2e-05; `np.ndim(h2_energy(0.7414, 'fci')) == 0`; `h2_energy(0.7414, 'fci')` = -1.172 ± 2e-05 | That is the Hartree–Fock energy |
| `5.2` | **H₂ curves and correlation energy.** `len(E_hf_curve) == len(R_grid2) and len(E_fci_curve) == len(R_grid2)`; `np.all(np.asarray(E_fci_curve) <= np.asarray(E_hf_curve) + 1e-8)`; `np.allclose(E_corr, np.asarray(E_fci_curve) - np.asarray(E_hf_curve))` | Right size, wrong sign |
| `5.3` | **Harmonic wavenumber.** `harmonic_wavenumber(1.18424, 1.007825, 34.968853)` = 2991 ± 3; `harmonic_wavenumber(4 * 1.18424, 1.007825, 34.968853) / harmonic_wavenumber(1.18424, 1.007825, 34.968853)` = 2 ± 0.001 | Too big by 2π; The force constant is still per Å²; You multiplied by 1e-20; The reduced mass is still in amu; Too big by 100; μ is the reduced mass, m₁m₂/(m₁ + m₂), not m₁ + m₂.; k is still in hartree/Å²; ω is the square root of k/μ |
| `5.4` | **H₂: bond energy and frequency.** `De_fci` = 4.7 ± 0.1; `De_hf` = 3.629 ± 0.1; `nu_fci` = 4409 ± 15; `nu_hf` = 4587 ± 20 | About 18 eV; `De_hf` equals `De_fci`; About 17 eV; `nu_fci` equals `nu_hf` |
| `5.5d` | Discussion: why Hartree–Fock fails: written answer, ≥ 60 characters in the saved notebook | — |
| `6.1` | **Counting determinants.** `n_det_H2` = 784 ± 0; `n_det_O2` = 8178045876000 ± 0 | You added the α and β counts; `math.comb(28, 2)` treats the two electrons as the same kind; You added the α and β counts; `math.comb(28, 16)` puts all 16 electrons in together |
| `6.2` | **O₂ energy with DFT.** `o2_energy(1.21, spin=2)` = -150.2 ± 0.0001; `o2_energy(1.21, spin=0) > o2_energy(1.21, spin=2)` | — |
| `6.3` | **O₂ triplet and singlet curves.** `len(E_trip) == len(R_grid3) and len(E_sing) == len(R_grid3)`; `np.all(np.asarray(E_sing) > np.asarray(E_trip))`; `(E_sing[np.argmin(E_trip)] - np.min(E_trip)) * 27.2114` = 1.71 ± 0.2 | — |
| `6.4` | **O₂ frequency and bond energy.** `nu_O2` = 1697 ± 30; `De_O2` = 5.53 ± 0.15 | Far too high; Far too large |
| `6.5d` | Discussion: O₂ magnetism and IR: written answer, ≥ 60 characters in the saved notebook | — |
| `7c` | Conclusions: written answer, ≥ 300 characters in the saved notebook | — |
| `8d` | Reflection: written answer, ≥ 60 characters in the saved notebook | — |

Factor diagnoses for every numeric test: ×27.2114, ×0.529177, ×1000, ×6.28319, and a sign flip.

### Part 2 (`comp02_CO_ab_initio`): ab initio theory and basis sets
13 checks (7 written). The ladder HF → MP2 → CCSD → CCSD(T) at one geometry, then curves, basis sets and the dipole.

**Theory in brief.** Part 1 used full CI where it was affordable and DFT where it was not. Part 2 introduces the methods
between those two extremes, the wavefunction ladder of §2.2, and applies them to a molecule with real chemistry: CO.

- *The ladder.* HF neglects correlation. MP2 adds it by second-order perturbation theory: cheap, usually recovers most of
  E_corr, and often overshoots. Coupled cluster writes ψ = e^T Φ_HF, where T excites one and two electrons (CCSD); "(T)" adds
  three-electron excitations by perturbation theory. CCSD(T) is the "gold standard" of small-molecule chemistry, typically
  within about 0.005 Å and 10 cm⁻¹ in a large basis. Each rung costs one more power of N (§2.2).
- *Spectroscopic constants from a curve.* Fit a polynomial to E(r) near the minimum: the position of the minimum is r_e, the
  second derivative is k (for E ≈ c₀ + c₂x², k = 2c₂), and ν̃ = √(k/μ)/2πc. Comparing methods on these constants is how
  quantum chemists judge them.
- *Basis-set convergence.* HF converges quickly with basis size. The correlation energy converges slowly (as X⁻³ for
  cc-pVXZ), because orbital products describe poorly the cusp in ψ where two electrons meet. That is why correlated
  methods need triple-zeta bases or better.
- *The dipole is a delicate property.* Oxygen is more electronegative, yet CO's dipole is tiny (0.11 D) and points the
  "wrong" way (C⁻O⁺): the carbon lone pair, which points away from the bond, nearly cancels the bond polarity. HF gets even
  the sign wrong; correlation fixes it. The IR intensity depends on the slope dμ/dr, not on μ itself: CO's dipole is almost
  zero, but its slope (−3.5 D/Å) is large, so CO absorbs strongly.

**Goals, part by part**

| part | what students do | goal: what they should take away |
|---|---|---|
| 1 the ladder at one geometry | energies with HF, MP2, CCSD, CCSD(T); correlation energies | the methods differ only in how they treat correlation; E_corr is small on the scale of E but large on the scale of chemistry |
| 2 curves and constants | write `fit_minimum` (tested on a synthetic curve first); curves for three methods in cc-pVTZ | r_e, k and ν̃ from a computed curve; correlation lengthens and weakens the bond (HF is too short and too stiff) |
| 3 basis-set convergence | the same constants in cc-pVDZ (optionally cc-pVQZ) | method and basis are two separate axes of error; *agreement is not convergence* |
| 4 dipole and IR | dipole by method; dμ/dr by finite difference | properties can be harder than energies; IR intensity ∝ (dμ/dr)², not μ² |
| 5 save | save the CCSD(T) curve and dipole curve | the computed surface becomes the input of Part 3 |

**Questions students ask**

- *"MP2 gives a lower energy than CCSD(T); isn't lower better?"* Not for non-variational methods (§2.2). MP2 overshoots for
  CO.
- *"Why not always use CCSD(T)?"* Its N⁷ cost: CO in cc-pVTZ takes seconds, but a 20-atom molecule would take days.
- *"Why is CCSD(T)/cc-pVTZ so close to experiment?"* Partly by cancellation of errors: a larger basis and core correlation
  shorten the bond and raise the frequency.

**Reference values and teaching notes**

- Correlation energy at 1.128 Å, cc-pVDZ: MP2 −7.91, CCSD −8.11, CCSD(T) −8.40 eV (each method under 0.1 s here).
- `fit_minimum` is tested on a synthetic harmonic curve (k = 120 eV/Å² → 2181.6 cm⁻¹ for CO's reduced mass), so a units error
  is caught before any expensive calculation.
- cc-pVTZ constants: HF 1.1045 Å, 148.3 eV/Å², 2425 cm⁻¹; MP2 1.1353 Å, 2138 cm⁻¹; CCSD(T) 1.1325 Å, 2171 cm⁻¹ (expt 1.1283 Å,
  2169.8 cm⁻¹). CCSD(T)/cc-pVDZ: 1.1441 Å, 2146 cm⁻¹.
- Dipole at 1.128 Å, cc-pVTZ: HF −0.245 D (wrong sign), B3LYP +0.119, CCSD +0.180 (expt +0.110, C⁻O⁺). B3LYP μ(1.10) = +0.216,
  μ(1.16) = +0.007 D, dμ/dr = −3.49 D/Å.
- The last cell saves the 29-point CCSD(T) curve and B3LYP dipole curve for Part 3 (30 s on 8 cores).
- *Teaching points:* the correlation energy is small on the scale of the total energy but as large as the chemistry; MP2 and CC
  are not variational; the near-perfect CCSD(T)/TZ frequency is partly cancellation (r_e still 0.004 Å long; QZ and core
  correlation shorten it): agreement is not convergence. HF's wrong-sign dipole shows how delicate small properties are. The
  CCSD dipole uses the unrelaxed density; the relaxed (energy-derivative) dipole differs slightly.
- *Optional:* `extra_bases = ["cc-pvqz"]` in Question 3.1 adds QZ (about 20 s per point on 2 cores).

**Checks** and the typical mistakes they recognise

| check | what is tested (reference) | typical mistakes recognised |
|---|---|---|
| `1.1` | **Energies up the ladder.** `co_energy(1.128, 'hf', 'sto-3g')` = -3027 ± 0.001; `co_energy(1.128, 'mp2', 'sto-3g')` = -3030 ± 0.001; `co_energy(1.128, 'ccsd(t)', 'sto-3g')` = -3030 ± 0.001 | Your MP2 energy equals the Hartree–Fock energy; That is just the MP2 correlation energy, or close to it; This is the CCSD energy; Far too large |
| `1.2` | **Correlation energies.** `E_corr['hf']` = 0 ± 1e-09; `E_corr['ccsd(t)']` = -8.401 ± 0.01; `E_corr['mp2']` = -7.912 ± 0.01 | That is the total CCSD(T) energy |
| `1.3d` | Discussion: correlation energy: written answer, ≥ 60 characters in the saved notebook | — |
| `2.1` | **Bond length, force constant and wavenumber from a curve.** `fm[0]` = 1.13 ± 0.0001; `fm[1]` = 120 ± 0.01; `fm[2]` = 2182 ± 0.5 | 60 is the coefficient of x², which is k/2; Zero; Off by a factor of 10.2 = 1/√ACC; Check the mass |
| `2.2` | **Curves by method (cc-pVTZ).** `all(m in results for m in ('hf', 'mp2', 'ccsd(t)'))`; `results['ccsd(t)'][0]` = 1.132 ± 0.002; `results['ccsd(t)'][2]` = 2171 ± 5; `results['hf'][2]` = 2425 ± 5; `results['mp2'][2]` = 2138 ± 5 | Close, but not the cc-pVTZ value; Your MP2 result equals Hartree–Fock |
| `2.3d` | Discussion: correlation and the bond: written answer, ≥ 60 characters in the saved notebook | — |
| `3.1` | **Basis-set convergence.** `conv['cc-pvdz'][2]` = 2146 ± 5; `conv['cc-pvdz'][0]` = 1.144 ± 0.002 | This is the cc-pVTZ result again; That looks like a Hartree–Fock frequency |
| `3.2d` | Discussion: agreement vs convergence: written answer, ≥ 60 characters in the saved notebook | — |
| `4.2` | **Dipole derivative.** `mu_plus` = 0.006794 ± 0.005; `mu_minus` = 0.2159 ± 0.005; `dmu_dr` = -3.486 ± 0.03 | You have the difference μ(1.16) − μ(1.10) but haven't divided by the step, 1.16 ; Twice too large |
| `4.3d` | Discussion: dipole and IR intensity: written answer, ≥ 60 characters in the saved notebook | — |
| `abstract` | Abstract: written answer, ≥ 400 characters in the saved notebook | — |
| `6c` | Conclusions: written answer, ≥ 300 characters in the saved notebook | — |
| `7d` | Reflection: written answer, ≥ 60 characters in the saved notebook | — |

Factor diagnoses for every numeric test: ×27.2114, ×6.28319, ×1000, and a sign flip.

### Part 3 (`comp03_CO_vibrations`): vibrational levels
10 checks (5 written). The finite-difference Hamiltonian is built by the student and tested on a harmonic oscillator first.

**Theory in brief.** Part 2 produced the CO curve; Part 3 solves the second Born–Oppenheimer problem (§2.1) on it, quantum
mechanically and without the harmonic approximation.

- *The Schrödinger equation as a matrix.* On a grid of points with spacing h, the second derivative becomes
  ψ″ᵢ ≈ (ψᵢ₊₁ − 2ψᵢ + ψᵢ₋₁)/h². The Hamiltonian −(ħ²/2μ)d²/dr² + V(r) becomes a tridiagonal matrix with ħ²/(μh²) + V(rᵢ)
  on the diagonal and −ħ²/(2μh²) beside it. Its eigenvalues are the vibrational levels and its eigenvectors the
  wavefunctions on the grid; the error falls as h². Testing it on the harmonic oscillator, where E_v = (v + ½)ħω exactly, is
  the habit of validating a method on a solvable problem before trusting it.
- *A smooth potential.* The 29 computed points are joined by a cubic spline, so V(r) can be evaluated anywhere. The bottom of
  the well is the minimum of the spline, not the lowest computed point (see the note below).
- *Anharmonicity.* The levels fit G(v) = ω_e(v + ½) − ω_e x_e(v + ½)². The fundamental is G(1) − G(0) = ω_e − 2ω_e x_e, and
  the zero-point energy is G(0) ≈ ω_e/2 − ω_e x_e/4. The wavefunctions spread outward, toward the soft side of the well, as v
  increases; this is why the average bond length grows and the rotational constant B_v falls with v. Between the classical
  turning points the wavefunction oscillates; beyond them it decays but is not zero (tunnelling).
- *Intensities.* The transition dipole is M_v = ⟨0|μ(r)|v⟩, and the absorption strength is ∝ ν̃₀ᵥ|M_v|². For a harmonic
  oscillator with a linear μ(r), only v = 1 is allowed. The overtone v = 0 → 2 appears for two reasons: the wavefunctions
  are not harmonic (*mechanical* anharmonicity), and μ(r) is not linear (*electrical* anharmonicity).
- *Isotopes.* ¹³CO has the same curve and a larger reduced mass, so the levels shift down, by approximately √(μ₁₂/μ₁₃) in
  the harmonic estimate. This is the clearest demonstration that the Born–Oppenheimer surface does not depend on mass.

**Goals, part by part**

| part | what students do | goal: what they should take away |
|---|---|---|
| 1 the matrix method | build the finite-difference H; test on a harmonic oscillator; then CO's levels and ZPE | any 1-D Schrödinger equation becomes an eigenvalue problem; validate on a known case first; the ZPE is real energy that remains at 0 K |
| 2 wavefunctions | plot ψ_v on the potential | turning points, tunnelling, nodes = v, the correspondence principle at high v, outward lean |
| 3 anharmonicity | fit ω_e and ω_e x_e to the levels | the term formula; why the fundamental lies below ω_e (the link between computed harmonic and observed frequencies) |
| 4 intensities | transition dipoles to v = 1, 2, 3 | the selection rule Δv = ±1 is a harmonic result; overtones are weak and come from anharmonicity |
| 5 isotopes | reduced mass and fundamental of ¹³C¹⁶O | one surface, different masses; the isotope shift as a check on the theory |

**Questions students ask**

- *"Why measure the ZPE from the spline minimum?"* The ZPE is measured from the bottom of the well, and the true minimum
  lies between two grid points.
- *"Why is the computed fundamental closer to experiment than the Part 2 harmonic value?"* Part 2's ν̃ is ω_e. The spectrometer
  measures the fundamental, ω_e − 2ω_e x_e, which is about 26 cm⁻¹ lower.
- *"How fine must the grid be?"* Fine enough that halving h changes nothing that matters; the harmonic test shows the
  accuracy directly.

**Reference values and teaching notes**

- Harmonic test: E_v/ħω = 0.49998, 1.4999, 2.4998, 3.4995.
- On the CCSD(T)/cc-pVTZ curve: fundamental 2145.4 cm⁻¹ (expt 2143.3); ZPE 1082.7 cm⁻¹ measured from the bottom of the spline
  (expt 1081.6); ω_e = 2171.4, ω_e x_e = 12.99 cm⁻¹ (expt 2169.8, 13.29).
- |⟨0|μ|2⟩|²/|⟨0|μ|1⟩|² = 2.35 × 10⁻³; with the factor ν̃₀₂/ν̃₀₁ the overtone is ≈ 1/210 of the fundamental (expt ≈ 1/150).
- ¹³C¹⁶O fundamental 2098.2 cm⁻¹, shift −47.3 cm⁻¹ (expt 2096.1, −47.2); harmonic estimate −47.8.
- *Teaching points:* the Schrödinger equation as a matrix eigenvalue problem; tunnelling past the turning points; the
  correspondence principle at high v; wavefunctions leaning outward (B_v decreases with v); electrical vs mechanical
  anharmonicity; Born–Oppenheimer and isotopes.
- *Note:* the ZPE must be measured from the bottom of the spline (`V_min = V(r).min()`), not from the lowest computed point,
  which lies 0.003 eV (27 cm⁻¹) higher; the check recognises that mistake.

**Checks** and the typical mistakes they recognise

| check | what is tested (reference) | typical mistakes recognised |
|---|---|---|
| `1.1` | **Finite-difference Hamiltonian.** `E_harm[0] / hw` = 0.5 ± 0.002; `E_harm[3] / hw` = 3.5 ± 0.005 | Negative energies; About 10× too small; √2 too large; √2 too small; Level 3 equals level 0 |
| `1.2` | **CO levels and zero-point energy.** `wn[1]` = 2145 ± 0.5; `zpe` = 1083 ± 0.5 | That is E₁ measured from the bottom of the well; Zero; Close |
| `2.1d` | Discussion: wavefunctions: written answer, ≥ 60 characters in the saved notebook | — |
| `3.1` | **ω_e and ω_e x_e.** `we` = 2171 ± 0.5; `wexe` = 12.99 ± 0.05; `abs((we - 2 * wexe) - wn[1]) < 3` | That is the x² coefficient; That is the constant term c0; That is ω_e |
| `4.1` | **Transition dipoles.** `abs(M[1])` = 0.1178 (rel. 0.001); `ratio_21` = 0.002351 (rel. 0.02) | Too large by 1/h; That is ⟨0\|μ\|0⟩, the average dipole in v = 0; Square the transition dipoles; Upside down |
| `4.2d` | Discussion: overtone intensity: written answer, ≥ 60 characters in the saved notebook | — |
| `5.1` | **Isotope shift.** `mu13` = 7.172 ± 1e-05; `f13` = 2098 ± 0.3 | That is the mass of ¹³C alone; That is the total mass; That is the ¹²C¹⁶O fundamental |
| `abstract` | Abstract: written answer, ≥ 400 characters in the saved notebook | — |
| `6c` | Conclusions: written answer, ≥ 300 characters in the saved notebook | — |
| `7d` | Reflection: written answer, ≥ 60 characters in the saved notebook | — |

Factor diagnoses for every numeric test: ×8065.54, ×1000, and a sign flip.

### Part 4 (`comp04_CO2_normal_modes`): normal modes and IR
12 checks (6 written).

**Theory in brief.** The step from a diatomic to a polyatomic molecule: one curve becomes a 9-dimensional surface, and one
frequency becomes a set of normal modes.

- *Geometry.* Minimize E(r) for linear CO₂ (one parameter by symmetry) with B3LYP/def2-SVP, the method used for Parts 4–7
  because it is fast enough for hundreds of points.
- *The Hessian.* Hᵢⱼ = ∂²E/∂xᵢ∂xⱼ over the 9 Cartesian coordinates. PySCF computes it analytically. Students check one
  element with a three-point finite difference of energies, [E(+h) − 2E(0) + E(−h)]/h²: the habit of verifying a
  derivative numerically.
- *Normal modes.* Newton's equations for small displacements, with the mass-weighted Hessian Fᵢⱼ = Hᵢⱼ/√(mᵢmⱼ), separate
  into independent oscillators. The eigenvalues of F are ω², and the eigenvectors are the normal modes. CO₂ has 3N − 5 = 4
  of them: the symmetric stretch ν₁, the doubly degenerate bend ν₂ (two perpendicular planes) and the antisymmetric stretch
  ν₃. The other five eigenvalues (three translations, two rotations) should be zero; they come out at ±20 cm⁻¹ because of
  DFT grid noise. In ν₃ the light carbon atom does most of the moving.
- *Intensities in the double-harmonic approximation.* The intensity of mode k is A_k ∝ |∂μ/∂Q_k|², from the dipole
  derivatives (the atomic polar tensors) projected onto the mode. The symmetric stretch preserves the centre of inversion,
  so μ stays zero and A = 0. This is a symmetry result, so it is exact, not a numerical accident (§2.4).
- *The greenhouse connection.* Planck's law written per wavenumber peaks at ν̃ = 2.821 kT/hc, which is 565 cm⁻¹ (17.7 µm) at
  288 K. Written per wavelength, it peaks at 10 µm instead; the "peak" depends on the variable, which is a good discussion
  point. The bend (667 cm⁻¹) sits under the Earth's emission; ν₃ (2349 cm⁻¹) lies far out in the tail. Because the centre of
  the CO₂ band is already saturated, added CO₂ absorbs mainly in the band wings, which is why the forcing grows as ln C
  (about 5.35 ln(C/C₀) W m⁻²) rather than linearly.

**Goals, part by part**

| part | what students do | goal: what they should take away |
|---|---|---|
| 1 geometry | `energy_of_r`, then minimize | the equilibrium geometry is the minimum of the PES; symmetry reduces the search to one coordinate |
| 2 Hessian | convert the analytic Hessian to eV/Å²; check one element by finite difference | the Hessian is the multidimensional force constant; verify derivatives numerically |
| 3 normal modes | mass-weight, diagonalize, convert to cm⁻¹; animate the modes | normal modes as independent oscillators; 3N − 5; why there are two bends; zero modes as a built-in check |
| 4 intensities | project the dipole derivatives onto the modes | IR activity = a dipole that *changes*; symmetry selection rules; mutual exclusion |
| 5 greenhouse | Planck curve per wavenumber; find its peak | why CO₂'s bend matters for climate, and N₂ and O₂ do not |
| 6 save | save geometry, modes and frequencies | the input for sampling in Part 5 |

**Questions students ask**

- *"Why are there five almost-zero frequencies, some negative?"* They are translations and rotations, which have no restoring
  force. A "negative" frequency is an imaginary one (ω² < 0), here only numerical noise of a few cm⁻¹.
- *"Why is ν₁ IR-inactive when the bonds clearly change?"* The two bond dipoles change equally and in opposite directions,
  so the net dipole stays zero. ν₁ is Raman-active instead.
- *"Why does the computed ν₁ (1389) not match the observed 1388 and 1285 lines?"* The observed pair comes from a Fermi
  resonance: ν₁ mixes with the bend overtone 2ν₂. A harmonic calculation has no such mixing.

**Reference values and teaching notes**

- r_e = 1.1631 Å (expt 1.1600). Analytic H[C_z, C_z] = 195.29 eV/Å²; the finite difference gives 196.18 eV/Å² (0.45 % higher:
  PySCF's analytic Hessian omits the motion of the DFT integration grid, which the finite difference includes). The check
  allows 1.5 eV/Å².
- Nine eigenvalues: five near zero (−21 to +23 cm⁻¹, grid noise), then 653.7 (×2), 1389.0, 2466.9 cm⁻¹ (expt 667, ≈1333, 2349).
- Intensities 2 × 32.9, 0.0, 613.5 km/mol (expt bend 2 × 24, ν₃ 548).
- Earth's 288 K emission peaks at 565 cm⁻¹ (17.7 µm) in the wavenumber representation.
- *Teaching points:* the symmetry selection rule; why two bends; the light carbon atom in ν₃; the bend under the Planck curve;
  band saturation and logarithmic forcing; the ν₁/2ν₂ Fermi resonance (1285/1388 cm⁻¹ Raman doublet) as an extension.

**Checks** and the typical mistakes they recognise

| check | what is tested (reference) | typical mistakes recognised |
|---|---|---|
| `1.1` | **Equilibrium bond length.** `energy_of_r(1.16)` = -188.4 ± 1e-06; `r_e` = 1.163 ± 0.001 | The minimiser stopped at the edge of the search range (1.10 or 1.22 Å) |
| `2.1` | **The Hessian in eV/Å².** `np.shape(H) == (9, 9)`; `H[5, 5]` = 195.3 ± 0.05; `np.allclose(H, H.T, atol=1e-6)` | The units are right, but the rows and columns are in the wrong order |
| `2.2` | **Finite-difference check.** `fd` = 196.2 ± 0.1; `abs(fd - H[5, 5]) < 1.5` | Divide by h², not h; Wrong sign |
| `3.1` | **Normal-mode wavenumbers.** `wn` = [653.7, 653.7, 1389, 2467] ± 1.0 | The frequencies are far too high; The frequencies are too low; Check the mass weighting |
| `3.2d` | Discussion: the modes: written answer, ≥ 60 characters in the saved notebook | — |
| `4.1` | **IR intensities.** `A` = [32.87, 32.87, 0.001078, 613.5] ± 2.0 | Four times too large; The units factor is missing; Four times too small; The symmetric stretch (mode 2) should have zero intensity |
| `4.2d` | Discussion: selection rules: written answer, ≥ 60 characters in the saved notebook | — |
| `5.1` | **The Earth's emission peak.** `nu_peak` = 565 ± 2 | That is an index (a position in the array); The curve peaks at the very start of the range; The curve keeps rising; Check the power |
| `5.2d` | Discussion: the greenhouse effect: written answer, ≥ 60 characters in the saved notebook | — |
| `abstract` | Abstract: written answer, ≥ 400 characters in the saved notebook | — |
| `7c` | Conclusions: written answer, ≥ 300 characters in the saved notebook | — |
| `8d` | Reflection: written answer, ≥ 60 characters in the saved notebook | — |

Factor diagnoses for every numeric test: ×27.2114, ×97.1744, ×0.529177, ×0.280028, and a sign flip.

### Part 5 (`comp05_CO2_ML_surface`): a machine-learned surface
11 checks (5 written). Students compute 100 test points (25 s on 8 cores, about a minute on 2; `N_TEST = 30` if short of time);
training uses the 320 provided points, so everyone has the same training set and an honest held-out test.

**Theory in brief.** The machine-learning ideas are in §2.5; this part makes each of them concrete.

- *Sampling.* Training geometries should cover the region the dynamics will visit. Displacing along the normal modes with
  a random energy εₖ in each mode, at amplitude Qₖ = √(2εₖ)/ωₖ, produces physically sensible distortions. A total of up to
  0.6 eV is far more than the vibrational energy at 300 K (4 modes × kT ≈ 0.1 eV), so the surface covers Part 6's 300 K runs
  comfortably. At 1500 K (≈ 0.5 eV) the dynamics approach the edge of the sampled region. Projecting a sampled
  geometry back onto the modes must return exactly the energy that was put in, and the check tests this.
- *Features.* The energy is invariant to translation, rotation and swapping the two O atoms. The features (r₁, r₂, cos θ)
  build in the first two. The third is built in by entering every training point twice, as (r₁, r₂) and (r₂, r₁). The lab
  uses cos θ rather than θ because θ has a kink at 180°, where the molecule bends through linear, while E is smooth there.
- *The Gaussian process.* The prediction at a new geometry is ŷ = k*ᵀ(K + σₙ²I)⁻¹y: a weighted sum over the training energies,
  where K is the kernel matrix between training points and k* the kernel between the new point and each training point. The
  RBF kernel k = C exp[−Σ(f_d − f′_d)²/2ℓ_d²] says that geometries closer than about ℓ in every feature have similar energies.
  C, the ℓ_d and the noise σₙ² are fitted by maximizing the marginal likelihood, so the data choose how smooth the surface
  is. The fitted length scale for cos θ is long, which reflects how smooth the bend is. The GP also predicts its own
  uncertainty σ(**f**), which is small near the data and large far from it.
- *Validation.* Three tests: the RMS error on held-out points (0.02 meV here, far below what matters for spectra); a
  learning curve (the error vs the number of training points, which shows when more data stops helping); and the physical
  test that the GP's harmonic frequencies match DFT's.
- *The dipole model.* The IR spectrum in Part 6 needs μ at every step. The lab uses a physical model with few parameters rather
  than a second GP: partial charges on the O atoms, μ = q₁**b**₁ + q₂**b**₂, where the charges depend linearly on the
  geometry. Because μ is then linear in the four coefficients **c**, ordinary least squares fits them. The geometry
  dependence of the charges is the **charge flux**. With the fitted **c**, it contributes about three-quarters of ∂μ/∂Q₃,
  which is why ν₃ is so intense even though the O charge is only −0.27 e.

**Goals, part by part**

| part | what students do | goal: what they should take away |
|---|---|---|
| 1 sampling | write the normal-mode sampler; compute 100 DFT test energies | training data must cover where the model will be used; the cost of DFT is the reason for ML |
| 2 features | write `features(X)` (r₁, r₂, cos θ) | build known symmetries into the inputs instead of making the model learn them |
| 3 GP fit | fit the GP; test RMS on unseen data | interpolation with uncertainty; test error, not training error, measures a model |
| 4 learning curve | (run) error vs training-set size | how much data is enough; diminishing returns |
| 5 extrapolation | (run) a bond-stretch cut beyond the data | ML potentials fail outside their data; σ warns you |
| 6 harmonic check | Hessian of the GP surface → frequencies vs Part 4 | validate a model on a physical quantity it was not trained on directly |
| 7 dipole model | least-squares fit of the bond-charge model | a small physical model can beat a black box; charge flux explains IR intensities |
| 8 save | save the surface and the dipole model | the input for MD in Part 6 |

**Questions students ask**

- *"Is this 'AI'?"* It is regression: a flexible fit with a principled uncertainty. Modern ML potentials (neural networks,
  GAP, MACE) follow the same steps (sampling, symmetric features, testing) on many more atoms.
- *"Why is the GP's σ eight times larger than its actual error?"* The GP is cautious: its noise and length-scale estimates
  are conservative when the data are this smooth. A model that is overconfident would be the worry.
- *"Why not just fit a polynomial?"* For CO₂ near equilibrium a polynomial would work. A GP needs no choice of functional
  form, provides an uncertainty, and scales to surfaces where no simple form exists.

**Reference values and teaching notes**

- The sampler is checked by projecting the geometry back onto the normal modes: it must hold exactly the energy it was given.
- Fitted kernel ≈ 383² RBF(ℓ = 12.6, 12.6, 228) + 10⁻⁶ white noise. Test RMS 0.022 meV (0.17 cm⁻¹); mean GP σ 0.165 meV (the
  GP is cautious, about 8× its actual error). Learning curve 0.21, 0.13, 0.038, 0.027, 0.022 meV for 20–320 points.
- GP harmonic frequencies − DFT: +0.1 (bend), −0.5 (ν₁), +4.9 cm⁻¹ (ν₃). The ν₃ difference matches the 0.45 % grid-motion term
  of Part 4: the GP was fitted to energies, so it agrees with the finite-difference Hessian, not the analytic one.
- Dipole model c = (−0.2714, −0.1549, +0.6024, +0.0340); test RMS 0.0134 D (RMS dipole 0.47 D).
- *Teaching points:* invariance and permutation symmetry in the features; cos θ rather than θ; test vs training error;
  extrapolation (the bond-stretch cut); charge flux explaining the strong ν₃.
- *Going further:* [Teaching a neural network the O–O bond](https://laserchemist.github.io/MD_MLPES/Teach_O2_NN/site/) is an interactive companion that fits the
  O₂ curve (a Morse stand-in, so the right answer is known) with a 1-16-16-1 neural network in PyTorch, gets forces by
  autograd and ωₑ from the curvature, and shows why a smooth activation (GELU) is needed: ReLU's second derivative is zero
  almost everywhere, so it gives no frequency. It pairs well with Part 5's discussion of model choice: a GP vs a neural
  network for the same job. Linked from Part 5 on `compute.html` and from slide 13.
- *Implementation note:* the WhiteKernel lower bound of 10⁻⁶ is deliberate. With a smaller bound the GP is ill-conditioned and
  its µeV round-off noise, amplified by finite-difference forces, shows up as energy drift in Part 6.

**Checks** and the typical mistakes they recognise

| check | what is tested (reference) | typical mistakes recognised |
|---|---|---|
| `1.1` | **Sampling along the normal modes.** `E_harm / E_expect` = 1 (rel. 1e-06) | The geometry holds about 100 times too much energy; Half the energy; `E_tot` should be between 0 and `E_max`; Twice the energy |
| `1.2` | **Your test set.** `E_test.min() > -1e-3`; `E_test.max() < 0.9 and 0.15 < E_test.mean() < 0.45` | These are total energies (about −5000 eV); These energies are far too large for 0.6 eV of vibrational energy |
| `2.1` | **Symmetry-adapted features.** `features(X0)` = [1.163, 1.163, -1] ± 1e-06; `features(np.array([[1.0, 0, 0], [0, 0, 0], [0, 2.0, 0]]))` = [1, 2, 0] ± 1e-09 | cos θ = +1 for the linear molecule; \|cos θ\| > 1 |
| `3.1` | **Gaussian process fit.** `_asym < 1e-5`; `rms` = 0.02153 (rel. 0.5) | Your surface gives different energies for (r₁, r₂) and (r₂, r₁); Far too small; Much larger than expected |
| `5.1d` | Discussion: learning curve and extrapolation: written answer, ≥ 60 characters in the saved notebook | — |
| `6.1` | **Harmonic frequencies of the GP surface.** `wn_gp` = [653.8, 653.8, 1388, 2472] ± 3; `np.max(np.abs(wn_gp - wn_dft)) < 10` | These are the five near-zero eigenvalues (translations and rotations); About 10× too low |
| `7.1` | **Bond-charge dipole model.** `c_dip[0]` = -0.2714 ± 0.003; `rms_mu` = 0.01339 (rel. 0.3) | √3 too small; Too small |
| `7.2d` | Discussion: charges and charge flux: written answer, ≥ 60 characters in the saved notebook | — |
| `abstract` | Abstract: written answer, ≥ 400 characters in the saved notebook | — |
| `9c` | Conclusions: written answer, ≥ 300 characters in the saved notebook | — |
| `10d` | Reflection: written answer, ≥ 60 characters in the saved notebook | — |

Factor diagnoses for every numeric test: ×1000, ×27.2114, and a sign flip.

### Part 6 (`comp06_CO2_MD_IR`): molecular dynamics and the IR spectrum
13 checks (7 written).

**Theory in brief.** The surface from Part 5 now drives classical dynamics (§2.6), and the spectrum is read from the motion
instead of computed from the Hessian.

- *Forces.* F = −∇E. The lab takes central finite differences of the GP energy: 18 energy evaluations per step, all in one
  vectorized call. A correct force has zero sum (Newton's third law, no net force on an isolated molecule) and vanishes at
  the minimum; the check tests both.
- *Velocity Verlet.* x(t+Δt) = x + vΔt + ½aΔt², then v(t+Δt) = v + ½[a(t) + a(t+Δt)]Δt. The method is time-reversible and
  symplectic, so the total energy fluctuates within a bounded band and does not drift. That band shrinks as Δt². Energy
  conservation is therefore the standard test of both the forces and the time step: a steady drift means a bug or a time
  step that is too large.
- *Thermal initial conditions.* Mode displacements and atomic velocities are drawn from the Boltzmann distribution at T
  (½kT per quadratic degree of freedom), and the centre-of-mass velocity is removed.
- *The spectrum.* Following the autocorrelation argument of §2.6, students subtract the mean dipole (removing the
  zero-frequency spike), multiply by a Hann window (so that the abrupt ends of the record do not add ripples), take the
  FFT and square it. Classical line-shape theory then multiplies by ν̃². The resolution is 1/(c·t_total): 3.3 cm⁻¹ for a
  10 ps run.
- *What the dynamics adds.* The symmetric stretch stays absent at every amplitude, because μ is odd under inversion and ν₁
  is even, so the selection rule is a symmetry result, not a harmonic one. Rotation modulates the oscillating dipole, which
  splits the band into P and R branches. In the classical estimate their separation is Δν̃ ≈ 2.36√(BT) cm⁻¹ (B in cm⁻¹).
  ν₃ is a parallel band with no Q branch; the bend is a perpendicular band and has one. Heating to 1500 K explores the
  anharmonic part of the surface: the bands broaden and shift to lower wavenumber.

**Goals, part by part**

| part | what students do | goal: what they should take away |
|---|---|---|
| 1 forces | finite-difference forces from the GP | force = −gradient of the PES; check forces by their physics (zero sum, zero at the minimum) |
| 2 velocity Verlet | write the integrator; a 200 fs test run | Newton's equations step by step; energy conservation as the test of an MD code |
| 3 time step | energy fluctuation vs Δt on a log–log plot | the error scales as Δt² (second order); choose Δt from the fastest vibration |
| 4 trajectory | (run) 10 ps at 300 K, and the 3-D movie | what a vibrating, rotating molecule actually does; energy flowing between modes |
| 5 spectrum | write `ir_spectrum`; find the band positions; compare with Part 4's sticks | the spectrum as the Fourier transform of μ(t); selection rules survive anharmonic motion |
| 6 averaging | (run) 24 trajectories; P–R separation | band shapes come from rotation and thermal averaging; connect with the rotational spectroscopy of the lecture course |
| 7 a hot molecule | (run) 1500 K | temperature effects: anharmonic shifts and broadening; the limit of the training data |

**Questions students ask**

- *"Why isn't the MD band at the experimental 2349 cm⁻¹?"* Two separate effects: the B3LYP surface itself is about 5 % too
  stiff for ν₃ (Part 4), and classical MD at 300 K gives roughly the harmonic frequency of the surface rather than the
  quantum fundamental (no zero-point energy, Part 3).
- *"Why is the energy not exactly constant?"* No finite time step is exact. Verlet's energy oscillates around the true
  value, and the oscillation shrinks as Δt².
- *"Where is the Q branch?"* For ν₃ (a Σ–Σ parallel band) ΔJ = 0 is forbidden. The bend is a perpendicular (Π–Σ) band and
  does have a Q branch; plotting the averaged spectrum from 600 to 700 cm⁻¹ should show a central peak between P and R.

**Reference values and teaching notes**

- Forces: max |F| at the minimum 9 × 10⁻⁴ eV/Å; total force ~10⁻⁵ eV/Å at a distorted geometry.
- 200 fs test of Verlet: energy constant to 0.43 meV.
- Time-step study (1 ps, 300 K): fluctuation 43, 3.6, 0.90, 0.27, 0.11 meV for Δt = 4, 2, 1, 0.5, 0.25 fs; slope over 0.5–2 fs
  1.87 (≈ 2: Verlet is second order). The flattening at the smallest step is the GP round-off floor.
- One 10 ps trajectory: bend 651 cm⁻¹, ν₃ 2481 cm⁻¹, symmetric stretch at 2 × 10⁻⁹ relative intensity (absent).
- The `ir_spectrum` check uses synthetic signals: a pure 1000 cm⁻¹ oscillation must peak at 1000 cm⁻¹, and equal oscillations
  at 500 and 1500 cm⁻¹ must give peaks in the ratio 9 (the ν̃² factor).
- 24 × 4 ps averages: ν₃ shows P and R branches about 20 cm⁻¹ apart (classical estimate 2.36√(BT) = 26 cm⁻¹). At 1500 K the bands
  broaden and red-shift strongly.
- *Teaching points:* selection rules survive anharmonic dynamics (they come from symmetry); classical MD has no zero-point energy,
  so at low T it gives near-harmonic positions, not quantum fundamentals (compare Part 3); rotation shapes bands; the 1500 K
  run approaches the edge of the 0.6 eV sampling of Part 5.
- *Extension for strong students:* the analytic GP gradient (chain rule through the features), or a Langevin thermostat.

**Checks** and the typical mistakes they recognise

| check | what is tested (reference) | typical mistakes recognised |
|---|---|---|
| `1.1` | **Forces from the surface.** `np.shape(_F) == (3, 3)`; `np.allclose(_F, _ref, atol=1e-4)`; `np.abs(_F.sum(0)).max() < 1e-3 and np.abs(forces(X0)).max() < 0.01` | Wrong sign; Twice too large; Half the right size; Close but not exact |
| `2.1` | **Velocity Verlet.** `np.ptp(_tr[:, 0, 2]) > 1e-3`; `1000 * np.ptp(_et) < 1.0` | The atoms never move; The total energy isn't conserved |
| `3.1` | **Time-step error.** `slope` = 1.866 ± 0.3 | Upside down; Take the logarithms of both |
| `3.2d` | Discussion: the time step: written answer, ≥ 60 characters in the saved notebook | — |
| `4.1d` | Discussion: the trajectory: written answer, ≥ 60 characters in the saved notebook | — |
| `5.1` | **IR spectrum from the dipole.** `peak` = 1000 ± 1.5; `ratio` = 9 (rel. 0.05) | These are frequencies in fs⁻¹, not wavenumbers; Half the right value; The two peaks are equal; The ratio is 3, not 9 |
| `5.2` | **Band positions from MD.** `peaks['bend']` = 651.3 ± 4; `peaks['asymmetric stretch']` = 2481 ± 4 | That is an index (a position in the window); That looks like an intensity, not a wavenumber |
| `5.3d` | Discussion: MD vs harmonic: written answer, ≥ 60 characters in the saved notebook | — |
| `6.1` | **P–R branch separation.** `dPR_expected` = 25.53 ± 0.1 | Take the square root of B·T |
| `7.1d` | Discussion: a hot molecule: written answer, ≥ 60 characters in the saved notebook | — |
| `abstract` | Abstract: written answer, ≥ 400 characters in the saved notebook | — |
| `9c` | Conclusions: written answer, ≥ 300 characters in the saved notebook | — |
| `10d` | Reflection: written answer, ≥ 60 characters in the saved notebook | — |

Factor diagnoses for every numeric test: ×1000, and a sign flip.

### Part 7 (`comp07_project`): the project
12 checks (5 written).

**Theory in brief.** No new theory: the project applies Parts 4–6 to a new molecule, which is what makes it a test of
understanding rather than of following steps. What changes from CO₂:

- *Lower symmetry.* N₂O, OCS and HCN have different outer atoms, so they have no centre of inversion. Every mode is then
  IR-active, ν₁ included, and the molecule has a permanent dipole. The O ↔ O swap no longer applies: the training data are
  not doubled, and the dipole model needs separate coefficients for the two ends (8 instead of 4).
- *Bent molecules.* H₂O and SO₂ have 3N − 6 = 3 modes, all IR-active (C₂ᵥ), and are nonlinear, so the geometry has an angle
  to optimize. Their features and swap symmetry are like CO₂'s.
- *Light atoms.* HCN and H₂O contain X–H stretches above 3000 cm⁻¹ (periods near 10 fs), so the MD time step drops to
  0.25 fs; anharmonicity is also much larger.
- *The geometry is optimized with analytic gradients* (BFGS) instead of the one-parameter scan of Part 4.
- *Comparison with experiment* is like with like (§2.3): harmonic DFT vs observed fundamentals differ by several percent for
  stretches. Students should say which effect they are seeing rather than calling every difference "error".

**Goals, part by part**

| part | what students do | goal: what they should take away |
|---|---|---|
| 0 choose | pick a molecule (assigned) | the workflow is general; only the inputs change |
| 1 geometry | energy, analytic gradient (checked by finite difference), BFGS optimization | a full geometry optimization; gradients verified numerically |
| 2 harmonic | Hessian, modes, intensities; count the vibrations | 3N − 5 vs 3N − 6; symmetry predicts which bands are strong or absent |
| 3 data | sample and compute DFT energies and dipoles | planning a calculation: cost, sampling energy, test set |
| 4 ML | GP surface (with or without swapped copies) and dipole model | adapting symmetry handling to the molecule; validating the model |
| 5 MD | forces, Verlet, the spectrum at 300 K | the full pipeline from electrons to a spectrum, run independently |
| 6 figures | publication-style figures with captions | communicating computational results |
| 7 results | results table and discussion | comparing harmonic, MD and experiment, and explaining the differences |

**What the checks test.** The checks test physics that holds for every molecule: the energy is in eV and the analytic gradient
matches a finite difference; the optimisation converged; the Hessian is symmetric, in the right units, and gives 3N − 5 or
3N − 6 vibrations; the sampler holds the right energy; the swapped copies are used if and only if the outer atoms are identical;
the test error and dipole model are sensible; the forces match a finite difference and MD conserves energy; Figure 1 was saved.

**Reference values and teaching notes**

- N₂O reference (the instructor notebook): r(NN) 1.130, r(NO) 1.182 Å (4 BFGS steps); 606 (×2), 1380, 2418 cm⁻¹
  (expt 589, 1285, 2224); 2 × 12, 50, 340 km/mol; 250 DFT points in 72 s (8 cores); test RMS 0.039 meV; GP harmonics within
  1 cm⁻¹; dipole RMS 0.020 D; 2 ps energy fluctuation 0.69 meV; MD 300 K peaks 607, 1380, 2404 cm⁻¹. B3LYP/def2-SVP
  overestimates ν₃ by 9 % and gives a dipole of only 0.006 D (expt 0.16 D): a known difficulty of DFT for N₂O and a good
  discussion point.
- From the earlier version of this part (2 cores): CS₂ r = 1.562 Å; 405 (×2), 683, 1585 cm⁻¹ (expt 397, 658, 1535);
  2 × 1.2, 0, 528 km/mol. H₂O r = 0.967 Å, 103.1°; 1639, 3792, 3887 cm⁻¹ (expt 1595, 3657, 3756); 56, 5, 27 km/mol.
  Compute on 2 cores: N₂O ≈ 5.5 min, H₂O ≈ 7 min, CS₂ and SO₂ ≈ 9 min.
- To run the instructor notebook for another molecule, set `LAB_SYSTEM=H2O` (etc.) in the environment before
  `python tools/build_notebooks.py --only comp07 --execute`.
- What to look for in student work is in the instructor cell at the end of the notebook.

**Checks** and the typical mistakes they recognise

| check | what is tested (reference) | typical mistakes recognised |
|---|---|---|
| `0.1` | **Your molecule.** `SYSTEM in SYSTEMS` | Check the capitals; `SYSTEM` must be a string |
| `1.1` | **Energy, gradient and geometry.** `_e / _eref` = 1 (rel. 1e-09); `_g[2] / _fd` = 1 (rel. 0.01); `np.abs(res.jac).max() < 0.01` | — |
| `2.1` | **Harmonic analysis and IR intensities.** `np.shape(H) == (9, 9) and np.allclose(H, H.T, atol=1e-6)`; `300 < wn.max() < 4500`; `n_modes == (4 if LINEAR else 3)`; `np.all(A >= 0) and A.max() > 1` | All frequencies are far too low; The frequencies are too high; Too many vibrations |
| `3.1` | **Sampling.** `E_harm / E_expect` = 1 (rel. 1e-06) | About 100 times too much energy; Half the energy |
| `4.1` | **Learned surface and dipole.** `symmetric or len(Fs) == len(F_tr)`; `(not symmetric) or _asym < 1e-5`; `rms < 2.0`; `c_dip.size == (4 if symmetric else 8) and rms_mu < 0.1` | — |
| `5.1` | **Molecular dynamics.** `np.allclose(_Fm, _ref, atol=1e-4)`; `1000 * np.ptp(et) < 5` | Wrong sign |
| `6.1` | **Figure saved.** `os.path.exists(f'{SYSTEM}_figure1.png')` | — |
| `7.1t` | Results table: written answer, ≥ 300 characters in the saved notebook | — |
| `7.2d` | Discussion: written answer, ≥ 100 characters in the saved notebook | — |
| `abstract` | Abstract: written answer, ≥ 600 characters in the saved notebook | — |
| `8c` | Conclusions: written answer, ≥ 300 characters in the saved notebook | — |
| `9d` | Reflection: written answer, ≥ 60 characters in the saved notebook | — |

Factor diagnoses for every numeric test: ×27.2114, ×0.529177, and a sign flip.

## 7. Assessment

Suggested weights (the student handout shows students the same weights and both rubrics below; change them there too if
you change them here): Parts 1–6 40 %, the project (Part 7) 25 %, the project abstract 20 %, figures 15 %.
`lab.score()` and the submission give each part's check score; the written answers arrive with the submission and in the PDF.

**Abstracts and conclusions (each part).** Look for the purpose, the methods named, the student's own numbers with the
reference beside them, and a conclusion that follows from the numbers. The sample answers in the instructor notebooks show the
expected level.

**Project abstract rubric (20 points)**

| | 4 | 2 | 0 |
|---|---|---|---|
| Question and motivation | clear in one sentence | implied | missing |
| Methods | method, basis, ML model with test error, MD conditions | partly | missing |
| Quantitative results | frequencies and intensities with units, comparison with experiment | qualitative only | missing |
| Physical explanation | IR activity from symmetry/dμ/dQ; harmonic vs MD vs experiment explained | partial | missing |
| Writing | 150–250 words, self-contained, correct units | minor issues | over length or unreadable |

**Figures rubric (15 points):** correct content (5), axis labels with units and legible text (4), a caption that can be read on
its own (4), one clear message per figure (2).

## 8. Troubleshooting

| symptom | cause and fix |
|---|---|
| Software check prints ❌ "Could not install" | the hub has no internet access, or the disk quota is full; read pip's message, then preinstall `requirements.txt` in the image |
| Software check asks for a kernel restart | an older PySCF was already imported in this kernel; Kernel → Restart, then run from the top |
| `ModuleNotFoundError: pyscf` further down | the Software check cell was skipped; run it (it is the first code cell after Initialization) |
| `ModuleNotFoundError: labkit` | the lab folder was moved out of `comp_chem/`; keep the folder structure (labkit is found one or two folders up) |
| `ModuleNotFoundError: init_access` or no quiz | `shared-public/` not found one to three folders up, or out of date on the hub |
| a check says a variable "doesn't exist yet" | the student skipped a cell, or restarted the kernel; *Run All Above* |
| a written-answer check fails although the cell is filled | the notebook isn't saved (the check reads the saved file); or the student typed into the question cell instead of the cell below |
| 3-D viewer is blank | py3Dmol not installed (the matplotlib fallback should appear), or JavaScript blocked; reload |
| SCF does not converge | a sampled geometry is too distorted; use a smaller `E_MAX`, or skip the point |
| MD energy grows steadily | time step too large for the fastest mode, or forces with the wrong sign or units (the Part 6/7 checks catch both) |
| MD spectrum empty or at the wrong frequency | dipole not mean-subtracted, frequency axis not divided by c, or the wrong saved time step |
| "using the reference copy in data/" | the earlier part's result is missing from `comp_chem/results/`; harmless, the lab continues |
| everything is slow | `OMP_NUM_THREADS` too high on a shared node, or several students on one node; stagger the sampling steps |
| GP `ConvergenceWarning`s about kernel bounds | harmless; check the test error |

## 9. Maintaining the material

Edit `src/compNN_*.py` (and the plain key and quiz in `src/compNN_*/`) and rebuild with `python tools/build_notebooks.py`
(add `--only compNN` for one lab, `--execute` to refresh the instructor outputs). Never edit the lab folders or `instructor/`
directly: they are generated.

Source markers: a line ending `# SOLUTION` becomes `x = ...` (or `return ...`) for students; `# %% [markdown] answer` cells
become `ANSWER` for students and a sample answer for instructors; `# %% [markdown] instructor` cells appear only in the
instructor notebook; the first line `# LAB` makes the source a course-format lab folder.

The fallback data in `data/` came from reference runs: `co_ccsdt_curve.npz` (Part 2's last cell), `co2_harmonic.npz` (Part 4)
and `co2_b3lyp_samples.npz` (320 sampled points, as in Part 5).

**The slide show** is built from `slides/src/` (`deck.json` for the order, `deck.css` for the shared styles, one
`slides/<id>.html` per slide with its speaker notes in an `<aside>`): edit those and run `python tools/build_slides.py`,
which writes `slides/intro.html`. Never edit `intro.html` directly. If you change a PySCF call in a part, update slides 18–20
(`pyscf1.html`–`pyscf3.html`) and §2.9 with it.

After changing a computational step, re-run the lab and update the affected answer values in its key (each test's value can be
printed from the executed notebook). A wrong answer that students make often deserves a `wrong` entry with its own feedback;
test it by making the mistake yourself in the instructor notebook and running the check.

## 10. Further reading

For instructors who want more depth than §2, in rough order of usefulness for these parts:

- **Atkins' Physical Chemistry**, Topics 8A (hydrogenic atoms), 9B–9F (MO theory from H₂⁺ to computational chemistry),
  11C–11D (vibrational spectra of diatomics, including rotation–vibration bands, and of polyatomics). The level the parts are written to.
- **C. J. Cramer, *Essentials of Computational Chemistry*** (Wiley, 2nd ed.), the chapters on Hartree–Fock, correlated
  methods, DFT and basis sets. A clear, practical account of the ladder and its costs.
- **A. Szabo and N. S. Ostlund, *Modern Quantum Chemistry*** (Dover). The classic derivation of HF and CI, including H₂ in a
  minimal basis, the same system as Part 1.
- **E. B. Wilson, J. C. Decius and P. C. Cross, *Molecular Vibrations*** (Dover). Normal modes, the mass-weighted
  Hessian and IR intensities (Part 4).
- **C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*** (MIT Press, free online), Chapter 2;
  and **V. L. Deringer et al., *Chem. Rev.* 121, 10073 (2021)**, on GP potentials in chemistry (Part 5); for the neural-network
  alternative, the interactive [Teaching a neural network the O–O bond](https://laserchemist.github.io/MD_MLPES/Teach_O2_NN/site/).
- **D. Frenkel and B. Smit, *Understanding Molecular Simulation*** (Academic Press), Chapter 4 (integrators, energy
  conservation); **D. A. McQuarrie, *Statistical Mechanics***, Chapter 21 (spectra from time-correlation functions) (Part 6).
- **PySCF:** Q. Sun et al., "PySCF: the Python-based simulations of chemistry framework," *WIREs Comput. Mol. Sci.* **8**,
  e1340 (2018); Q. Sun et al., "Recent developments in the PySCF program package," *J. Chem. Phys.* **153**, 024109 (2020).
  Documentation with a worked example for nearly every method: https://pyscf.org; source: https://github.com/pyscf/pyscf.
  Cite the two papers in any report that uses the calculations.

The **📚 References** cell at the end of each part lists the sources cited in that part.
