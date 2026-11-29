# From electrons to infrared spectra
### Computational laboratory — student handout

## What you will do

Why does CO₂ warm the planet while O₂ and N₂, which make up 99 % of the air, do not? You will answer this question from
first principles. You will start from the Schrödinger equation for the electrons and build up, one function at a
time, to a movie of a vibrating, rotating CO₂ molecule and its infrared spectrum. Then you will do the same for a molecule of
your choice and report the results as a short scientific abstract with figures.

This is **one lab**, taken in **seven short parts** (40–100 minutes each): six guided parts over two 3-hour
sessions, then the project (Part 7). Each part is one step of the same investigation.

You will write the important pieces of code yourself: the energy calculation, the frequency analysis, the machine-learned
surface, the integrator for Newton's equations, and the spectrum. Each piece is short (5–20 lines). The physics is the
point; the code is how you make the physics do something.

## Start here: the introductory slides

Before Part 1, go through the slide show **From Electrons to Infrared Spectra**: the **Start here** button at the top of the
Computational Chemistry page (`compute.html`), or <https://laserchemist.github.io/pchem/comp_chem/slides/intro.html>.
Your instructor will usually present it at the start of Session 1; it takes about 25 minutes on your own. It explains the
question and the simple greenhouse model behind it, the quantum ideas you need (no CHEM 3302 required), how light interacts
with a molecule, and how the seven parts fit together.

- **Slides 18–20 are your PySCF reference:** how to set up a molecule, the one line that requests each method (Hartree–Fock,
  MP2, CCSD(T), full CI, DFT), and how to get a dipole moment, forces or a Hessian. Keep them open while you work;
  `intro.html#18` jumps straight there.
- Press **N** for the speaker notes, which explain each slide in more detail; **F** for full screen; ← / → to move.

**New to writing Python functions?** Every part asks you to complete short functions (`def`, an indented body, `return`).
If that is new to you, or rusty, do the **🧩 Python Functions** primer first (about an hour, before Session 1): the
**Python Functions** button under **Start here** on `compute.html`, or `Functions_primer/Functions_primer.ipynb` in your
hub folder. It covers the parts of a function, `return` versus `print`, several inputs and default values, functions on whole
arrays, returning two results, and reading error messages, with answer checks like the ones in this lab.

## Schedule

| when | parts | goals |
|---|---|---|
| **Session 1** (3 h) | introductory slides · 1. From the H atom to O₂ · 2. CO ab initio · 3. Vibrational levels | the variational principle; the chemical bond in H₂⁺ and H₂; electron correlation; spin states of O₂; basis sets; quantum vibrational levels and anharmonicity |
| **Session 2** (3 h) | 4. CO₂ normal modes and IR · 5. ML surface · 6. Molecular dynamics | normal modes; IR selection rules; machine-learned surfaces; classical MD; spectra from dynamics |
| **Project** | 7. Your project | the full workflow for a new molecule; abstract and figures |

Finish anything in Parts 1–6 that you did not complete in the lab session before you start your project. Each part opens from its
button on the course's **Computational Chemistry** page (`compute.html`).

## How to work

- Each part is one notebook in its own folder (`comp_chem/comp01_H2_O2/`, `comp_chem/comp02_CO_ab_initio/`, ...). Run the
  initialization cell first, then the cells **in order** (Shift + Enter). If something seems wrong, use *Kernel → Restart & Run All*.
- Replace each `...` with your answer; most answers are one line. Stuck? Open the 💡 **Hint** under the question. For the
  PySCF calls themselves, see slides 18–20 of the introductory slides.
- After each question, run its check cell, `lab.check('…')`. A ✅ means you got it; a ❌ tells you what to fix, often naming
  the exact slip (a missing unit conversion, a sign, an index instead of a value). Try again as often as you like: there is no
  penalty for retrying, and `lab.score()` at the end shows your record.
- **Discussion questions** ask you to explain a result. Write your answers in the markdown cell under each question (complete
  sentences, with numbers), then save the notebook and run its check.
- Every part starts with an **Abstract** (write it last) and ends with **Conclusions**, a **Reflection** and the **Submit** button.
  Then export a PDF and upload it to Canvas.
- Work with your lab partner, but each of you writes and runs your own notebook.
- Each part saves its results (for example `co2_harmonic.npz`) in `comp_chem/results/` for the next part. If a part is
  missing its input, it uses a provided copy in `data/` automatically, so you can always continue.
- The 3-D viewers can be rotated with the mouse and zoomed with the scroll wheel.

## Units used in the lab

| quantity | unit | note |
|---|---|---|
| energy | eV (PySCF works in hartree) | 1 Eh = 27.2114 eV; 1 eV = 8065.5 cm⁻¹ |
| length | Å (PySCF's Hessian is per bohr²) | 1 bohr = 0.529177 Å |
| mass | amu | |
| time | fs | |
| wavenumber | cm⁻¹ | ν̃ = ω / (2πc), c = 2.9979 × 10⁻⁵ cm/fs |
| dipole | debye | 1 e·Å = 4.803 D |

The one awkward conversion is Newton's law: a [Å/fs²] = F [eV/Å] / m [amu] × 0.0096485. It is `lk.ACC` in the code.

## Your project (Part 7)

Choose **one** molecule: N₂O, OCS, HCN, CS₂, H₂O or SO₂. (Check with your instructor so that the class covers several.)
Apply the full workflow: geometry, harmonic modes and intensities, ML surface with a test-set error, MD at 300 K and one
higher temperature, the MD spectrum, and a comparison with experiment. Part 7 gives the structure, lists what to change
from your CO₂ code, and checks the physics at each step.

Budget about 4–6 hours of your own time. Most of the computer time is in the training data (1–5 minutes) and the averaged
spectra (2–4 minutes).

### What to hand in

1. **Your completed Parts 1–7**, run from top to bottom, with all questions answered and submitted.
2. **An abstract** of 150–250 words (in the Abstract cell of Part 7). It should state:
   - the question,
   - what you did (methods, in one or two sentences: B3LYP/def2-SVP, harmonic analysis, Gaussian-process surface with
     its test error, classical MD),
   - the main quantitative results (frequencies, intensities, how MD compares with harmonic and experiment),
   - the physical explanation: which vibrations absorb infrared light, and why.
3. **One or two figures**, each with a caption of 2–4 sentences. Figure 1 is usually the spectrum: MD at two temperatures,
   harmonic sticks, experimental lines. Figure 2 can show the normal modes, a trajectory film strip, or the accuracy of
   your ML surface. Label the axes with units, and make the figures readable at the size they will be printed.

A good abstract can be read without the figures, and a good figure can be read without the abstract.

### Example of the level of detail expected (for CO₂, which you may not use for your project)

> *We computed the infrared spectrum of CO₂ from first principles to identify which vibrations make it a greenhouse gas.
> B3LYP/def2-SVP harmonic analysis gives the bend at 654 cm⁻¹ (2 × 33 km mol⁻¹), the symmetric stretch at 1389 cm⁻¹ (0 km mol⁻¹)
> and the asymmetric stretch at 2467 cm⁻¹ (614 km mol⁻¹). A Gaussian-process surface trained on 320 DFT energies reproduces
> held-out energies to 0.02 meV and the harmonic frequencies to within 5 cm⁻¹. Classical molecular dynamics at 300 K on this surface ...*

## Grading (suggested; your instructor may change it)

The seven parts make up **one lab grade**, divided like this:

| component | what is graded | weight |
|---|---|---|
| Parts 1–6 | answer checks, discussion answers, each part's abstract and conclusions | 40 % |
| Project (Part 7) | correct workflow, test-set error reported, sensible time step | 25 % |
| Project abstract | the abstract in Part 7 (rubric below) | 20 % |
| Figures and captions | the one or two project figures (rubric below) | 15 % |

**How each part is recorded.** `lab.score()` at the end of every part shows which checks you passed. The **Submit** button
sends that score and your written answers; then upload the PDF to Canvas. You can retry checks and resubmit as often as
you like; the latest submission counts. Written answers are checked only for being there; your instructor grades what they
say.

**Project abstract (20 points),** 4 points for each row:

| | full credit (4) | partial (2) | none (0) |
|---|---|---|---|
| Question and motivation | clear in one sentence | implied | missing |
| Methods | method, basis, ML model with its test error, MD conditions | partly | missing |
| Quantitative results | frequencies and intensities with units, compared with experiment | qualitative only | missing |
| Physical explanation | IR activity from symmetry and dμ/dQ; harmonic vs MD vs experiment explained | partial | missing |
| Writing | 150–250 words, self-contained, correct units | minor issues | over length or unreadable |

**Figures (15 points):** correct content (5), axis labels with units and legible text (4), a caption that can be read on its
own (4), one clear message per figure (2).

## Reading

- D. A. McQuarrie and J. D. Simon, *Physical Chemistry: A Molecular Approach*, chapters on vibrational spectroscopy and
  computational chemistry (or the corresponding chapters of your course text).
- C. J. Cramer, *Essentials of Computational Chemistry*, 2nd ed. (Wiley, 2004), chapters 4–8.
- PySCF user guide: <https://pyscf.org/user.html>
- C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning* (MIT Press, 2006), chapter 2, free online at
  <https://gaussianprocess.org/gpml/>.
- J. M. Smith, *Teaching a neural network the O–O bond*, <https://laserchemist.github.io/MD_MLPES/Teach_O2_NN/site/>: an interactive companion to Part 5 that
  fits the O₂ potential curve with a neural network (PyTorch) instead of a Gaussian process, and gets forces and the
  vibrational frequency from it.
- NASA Earth Observatory, "The Carbon Cycle" and "Climate and Earth's Energy Budget", for the greenhouse background.
