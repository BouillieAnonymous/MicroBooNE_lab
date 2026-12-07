# MicroBooNE Laboratory Notebook — Weeks 1–9

**Experiment:** Study of Muon Neutrino Oscillations Using MicroBooNE Data  
**Course:** Third-Year Physics Laboratory, University of Manchester  
**Student's working repository:** [BouillieAnonymous/MicroBooNE_lab](https://github.com/BouillieAnonymous/MicroBooNE_lab)  
**Record compiled:** 17 November 2026 (Week 8). **Last updated:** 1 December 2026 (Week 10).

**Coverage:** Weeks 1–10. Week 6 was Reading Week, with no laboratory session.

**Format:** Retrospectively reconstructed laboratory notebook, based on handwritten notes, dated Git history, prior project conversations and the laboratory manual. **Revised on 17 November 2026** to correct the Week 5/6 chronology; **expanded on 17 November 2026** to include the full Exercise 1 handwritten derivation and three proposed future extensions.

> **Record-keeping convention.** A dated Git commit demonstrates that work was *saved to the repository* by that date; it does not establish exactly when the experiment was performed. Where available, the student's contemporaneous descriptions in prior project conversations are used to establish *what was done*, especially when no code was committed. Handwritten observations/calculations, the student's reported progress, Git implementation evidence and the laboratory manual's instructions are differentiated. A completed exercise or implementation is not necessarily a numerically validated physics result. The main analysis notebook has not been independently re-executed for this record.
>
> **Chronology correction:** The student has explicitly confirmed that **Week 5 included a laboratory session** and **Week 6 had no laboratory session** (Reading Week). Undated handwritten pages are grouped across plausible adjacent weeks instead of being given invented session dates.

## 1. Aim and experimental approach

The experiment investigates muon-neutrino charged-current (CC) interactions in the MicroBooNE liquid-argon time projection chamber (LArTPC), with emphasis on data exploration, machine-learning-based event classification, background-rejecting selections, energy reconstruction and a simplified neutrino oscillation analysis. The central analysis compares reconstructed-energy spectra in MicroBooNE data with a weighted Monte Carlo (MC) plus external-background prediction, then studies how a muon-neutrino survival probability changes the simulated signal.

The laboratory manual also introduces a **3+1 sterile-neutrino interpretation**, including connections among muon disappearance, electron disappearance and muon-to-electron appearance amplitudes. This extension is a theoretical and interpretation component; it does not, by itself, constitute evidence for a sterile neutrino.

**Primary files:** `MainAnalysis_template.ipynb`; `event_display.ipynb`; `Neutrino_functions.py`; `MicroBooNE_Y3_Labbook.pdf`. The separate 2021 MicroBooNE MPID/CNN paper is supporting reading, not a claim that its model was reproduced in this project.

## 2. Evidence-based chronology

Week boundaries follow the student's notes (Week 3 dated 13 October, Week 7 labelled in handwriting) and confirmation that **17 November 2026 is Week 8**. The student has also confirmed actual laboratory activity in **Week 5**, with **no laboratory session in Week 6**. Apart from these confirmations and explicit dates, calendar groupings should not be read as independently verified attendance records.

**Attribution policy for undated pages:** Introductory oscillation and detector/event-display notes are best treated as a **Weeks 1–2 foundation**; the selection-to-fitting sequence as a **Weeks 4–5 analysis block**, while the dated 25/27 October records support the more specific milestones below.

| Week | Calendar interval | Traceable evidence | Status |
| --- | --- | --- | --- |
| 1 | 28 Sep–4 Oct | Repository setup commits on 29 Sep; undated introductory theory notes | Setup documented; theory work grouped with Week 2 where dates are unclear |
| 2 | 5–11 Oct | Undated CC/NC, detector, event-display and category notes; 9 Oct project conversation reports RF stage reached | Foundation and initial analysis across Weeks 1–2; no precise session-by-session split |
| 3 | 12–18 Oct | Handwritten page explicitly headed **Week 3, 13/10/2026**; 13 Oct commit | Random forests, imbalance and energy-cut exploration |
| 4 | 19–25 Oct | 25 Oct commit and saved `docs/week-04.md` snapshot | Selection, purity/efficiency, energy spectra and first oscillation checks quantitatively documented |
| **5** | **26 Oct–1 Nov** | **27 Oct code commit; 27–28 Oct project conversations; student explicitly confirms lab attendance** | **Exercises 11–12 completed as reported by student; closure/real-data χ² scans, contour plots and exploration of minima** |
| **6** | **2–8 Nov** | **Student explicitly confirms no laboratory session (Reading Week)** | **No experiment conducted; no results assigned to this week** |
| 7 | 9–15 Nov | 10 Nov discussion of Exercise 14; 11 Nov commit; handwritten **Week 7** Exercise 13/14 pages | 3+1 model derivations and appearance/disappearance parameter conversion; comparison discussed, final plot not independently verified |
| 8 | 16–22 Nov | Student attributes the saved XGBoost work to Week 8 | Four-background Random Forest and XGBoost benchmark, focal-loss comparison and runtime investigation |
| 9 | 23–29 Nov | Student confirms on 24 Nov that Week 9 has started | XGBoost timing and focal-loss optimisation; six-category signal selection, energy dependence and closure checks |

---

## Week 1 — Project setup and neutrino oscillation theory

**Evidence:** 29 September 2026 Git commits; undated introductory handwritten notes; laboratory manual §§4–6, Exercise 1. **Week 1 versus Week 2 assignment is approximate; the theory/detector material should be read as one early project block.**

### Work recorded

- Began from the third-year MicroBooNE analysis template and organised the environment and dataset access instructions.
- Repository changes on **29 September** added pinned CPU/GPU environment configurations, later compatibility updates and a project-local Python environment. The repository documents Windows CPU, WSL2/NVIDIA GPU and Apple Silicon options; their presence does **not** prove that each was run during this lab.
- Worked through the relationship between flavour states $(\nu_e,\nu_\mu,\nu_\tau)$ and mass eigenstates $(\nu_1,\nu_2,\nu_3)$, and the two-flavour approximation relevant to Exercise 1.

### Exercise 1 — Full two-flavour oscillation derivation from the handwritten notebook

**Source:** The student's handwritten derivation on `IMG_4354.jpeg`–`IMG_4357.jpeg`, corresponding to Exercise 1 in §4.2 of the lab manual. The steps below preserve the original approach (mixing matrix → propagating mass eigenstates → relativistic phase → transition amplitude → probability) while correcting a complex-modulus algebra slip in the handwritten working. This is a **theory derivation**, not a claim that a new measurement was performed.

**Step 1. Start from flavour–mass mixing.** In the full three-flavour picture the flavour states are related to mass eigenstates by the PMNS matrix. To make the derivation tractable, restrict the problem to two flavours, $\nu_\alpha$ and $\nu_\beta$, and two mass states, $\nu_1$ and $\nu_2$:

$$
\begin{pmatrix}
|\nu_\alpha\rangle\\
|\nu_\beta\rangle
\end{pmatrix}
=
\begin{pmatrix}
\cos\theta & \sin\theta\\
-\sin\theta & \cos\theta
\end{pmatrix}
\begin{pmatrix}
|\nu_1\rangle\\
|\nu_2\rangle
\end{pmatrix}.
$$

Thus,

$$
\begin{aligned}
|\nu_\alpha\rangle &= \cos\theta\,|\nu_1\rangle + \sin\theta\,|\nu_2\rangle,\\
|\nu_\beta\rangle &= -\sin\theta\,|\nu_1\rangle + \cos\theta\,|\nu_2\rangle.
\end{aligned}
$$

Here $\theta$ is the two-flavour mixing angle. The initial state is assumed to be pure flavour $\alpha$:

$$
|\nu(0)\rangle = |\nu_\alpha\rangle.
$$

**Step 2. Propagate the two mass eigenstates.** Each mass eigenstate carries a distinct phase. Using the **positive-phase convention** written in the handwritten notebook,

$$
|\nu(t,L)\rangle
=\cos\theta\,e^{i\phi_1}|\nu_1\rangle
+\sin\theta\,e^{i\phi_2}|\nu_2\rangle,
\qquad \phi_i=q_i\cdot x=E_i t-p_i L.
$$

An overall sign change in the phase convention would not affect the final oscillation probability, because only the phase **difference** enters through a sine squared.

**Step 3. Derive the relativistic propagation phase.** With $\hbar=c=1$, neutrinos in this experiment are ultrarelativistic, so $E_i\gg m_i$, $p_i\simeq E_i\simeq E$ and $t\simeq L$. The handwritten notes use

$$
\begin{aligned}
\phi_i &= E_i t-p_i L\\
&\simeq (E_i-p_i)L.
\end{aligned}
$$

The energy–momentum relation is

$$
E_i^2=p_i^2+m_i^2.
$$

Therefore,

$$
E_i-p_i
=\frac{E_i^2-p_i^2}{E_i+p_i}
=\frac{m_i^2}{E_i+p_i}
\simeq \frac{m_i^2}{2E}.
$$

Substitution gives the propagation phase written on the next page of the notebook:

$$
\boxed{\phi_i\simeq\frac{m_i^2L}{2E}}.
$$

These are the standard leading-order ultrarelativistic approximations; the small mass-dependent differences in velocities and energies are neglected at this stage.

**Step 4. Project the evolved state onto the second flavour.** From Step 1, the corresponding bra is

$$
\langle\nu_\beta|=-\sin\theta\,\langle\nu_1|+\cos\theta\,\langle\nu_2|.
$$

The transition amplitude becomes

$$
\begin{aligned}
\mathcal A_{\alpha\to\beta}
&=\langle\nu_\beta|\nu(t,L)\rangle\\
&=\left(-\sin\theta\,\langle\nu_1|+\cos\theta\,\langle\nu_2|\right)
\left(\cos\theta\,e^{i\phi_1}|\nu_1\rangle
+\sin\theta\,e^{i\phi_2}|\nu_2\rangle\right).
\end{aligned}
$$

The mass eigenstates form an orthonormal basis, so $\langle\nu_i|\nu_j\rangle=\delta_{ij}$. All cross terms vanish, leaving

$$
\begin{aligned}
\mathcal A_{\alpha\to\beta}
&=-\sin\theta\cos\theta\,e^{i\phi_1}
+\sin\theta\cos\theta\,e^{i\phi_2}\\
&=\sin\theta\cos\theta\left(e^{i\phi_2}-e^{i\phi_1}\right).
\end{aligned}
$$

**Step 5. Take the complex modulus squared and simplify.** The measurable probability is the **absolute square**, not the ordinary square, of this generally complex amplitude:

$$
\begin{aligned}
P(\nu_\alpha\to\nu_\beta)
&=|\mathcal A_{\alpha\to\beta}|^2\\
&=\sin^2\theta\cos^2\theta\,
\left|e^{i\phi_2}-e^{i\phi_1}\right|^2.
\end{aligned}
$$

Explicitly multiply by the complex conjugate:

$$
\begin{aligned}
\left|e^{i\phi_2}-e^{i\phi_1}\right|^2
&=\left(e^{i\phi_2}-e^{i\phi_1}\right)
\left(e^{-i\phi_2}-e^{-i\phi_1}\right)\\
&=2-e^{i(\phi_2-\phi_1)}-e^{-i(\phi_2-\phi_1)}\\
&=2-2\cos(\phi_2-\phi_1)\\
&=4\sin^2\left(\frac{\phi_2-\phi_1}{2}\right).
\end{aligned}
$$

Using $\sin(2\theta)=2\sin\theta\cos\theta$,

$$
P(\nu_\alpha\to\nu_\beta)
=\sin^2(2\theta)\sin^2\left(\frac{\phi_2-\phi_1}{2}\right).
$$

From Step 3, with $\Delta m_{21}^2\equiv m_2^2-m_1^2$,

$$
\phi_2-\phi_1\simeq\frac{\Delta m_{21}^2L}{2E}.
$$

Hence the result requested in Exercise 1 is

$$
\boxed{
P(\nu_\alpha\to\nu_\beta)
=\sin^2(2\theta)\,
\sin^2\left(\frac{\Delta m_{21}^2L}{4E}\right)
}.
$$

In practical neutrino-oscillation units, with $\Delta m_{21}^2$ in $\mathrm{eV}^2$, baseline $L$ in km and neutrino energy $E$ in GeV,

$$
\boxed{
P(\nu_\alpha\to\nu_\beta)
=\sin^2(2\theta)\,
\sin^2\left(1.27\,\frac{\Delta m_{21}^2\,[\mathrm{eV}^2]\;L\,[\mathrm{km}]}{E\,[\mathrm{GeV}]}\right)
}.
$$

**Step 6. Interpret the variables (as written below the derivation in the notebook).**

| Variable / factor | Physical role | Effect on the predicted probability |
| --- | --- | --- |
| $\theta$ and $\sin^2(2\theta)$ | Mixing angle / oscillation amplitude | Sets the maximum possible appearance probability; zero mixing gives zero appearance in this approximation. |
| $\Delta m_{21}^2$ | Squared mass difference, $m_2^2-m_1^2$ | Sets the phase scale: increasing $|\Delta m^2|$ produces more oscillations over a fixed scanned $L/E$ range. |
| $L$ | Source-to-detector propagation distance (baseline) | Increasing $L$ at fixed $E$ advances the phase. |
| $E$ | Neutrino energy | Increasing $E$ at fixed $L$ reduces the phase. |
| $L/E$ | Baseline-to-energy ratio | Governs the oscillatory argument together with $\Delta m^2$. |

The notebook labels the first sine-squared factor **“oscillation amplitude”** and the second **“oscillation phase.”** More precisely, the second factor is the *squared sine of the phase*, whereas the phase itself is the argument $\Delta m^2L/(4E)$. The empty $P$-versus-$\theta$ axes sketched on `IMG_4357.jpeg` do **not** constitute a recorded numerical parameter scan; plots for variations in $\theta$, $\Delta m_{21}^2$, $L$ and $E$ remain to be attached if generated.

> **Correction to original handwritten algebra:** One intermediate line in `IMG_4356.jpeg` effectively expands $\left(e^{i\phi_2}-e^{i\phi_1}\right)^2$. This is not the transition probability. The correct expression is $\left|e^{i\phi_2}-e^{i\phi_1}\right|^2$, expanded with the **complex conjugate** as above. The handwritten final physical formula is correct; this transcription repairs the intermediate step and clarifies the approximation $t\simeq L$ in natural units.

**Git evidence:** [Organise lab data setup — `79cb3a0`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/79cb3a0aa5247a4f972e26fb94e7d8b0abaf78b3), [add CPU/GPU environments — `02d3821`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/02d3821cd3200e63a3ce5014468a5ec5aa266bb6), [upgrade compatibility — `5b5efe1`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/5b5efe12e67a6fab1835d90181e69918e78494cc), [project-local environment — `b07a647`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/b07a647da95e536ea22b8162ea9304c5013b8911).

## Week 2 — MicroBooNE detector, interaction topology and data variables

**Evidence:** Handwritten Exercises 2–5; laboratory manual §§5, 7–10.1; 9 October 2026 project conversation reporting progress to the Random Forest stage. The precise dates of the handwritten pages are not given, so this section overlaps the broader Weeks 1–2 foundation rather than establishing an exact Week 2 attendance record.

### Detector and physics observations

- MicroBooNE uses a LArTPC. A neutrino is inferred from its secondary **charged particles**, not observed directly as a charged track.
- For the target charged-current quasi-elastic topology, the notes draw $\nu_\mu+n\rightarrow\mu^-+p$, mediated by a $W$ boson. Neutral-current interactions are mediated by a $Z^0$ and leave a neutrino in the final state.
- Charged particles ionise argon; electrons drift towards readout wire planes. Three differently oriented wire planes provide complementary 2D projections used for reconstruction of spatial event topology. The handwritten diagrams label the views **A, B and C**.
- Cosmic-ray muons are a significant background because the detector is located near the surface. Long, approximately straight track-like signals are especially conspicuous in event displays, although topology alone is not a unique particle identifier.

### Data structure / reconstruction quantities noted

The handwritten variable list includes track length and distance to the reconstructed vertex, a topological score, track score, reconstructed energy, particle-ID score and space-charge-effect (SCE) corrected track coordinates. The laboratory manual provides the underlying field names, including:

| Physical quantity | Representative field in the supplied analysis |
| --- | --- |
| Reconstructed interaction vertex | `reco_nu_vtx_sce_x`, `_y`, `_z` |
| Track start/end coordinates | `trk_sce_start_x_v`, `trk_sce_end_x_v` (and y/z) |
| Track length | `trk_len_v` |
| Track-to-vertex distance | `trk_distance_v` |
| Track/particle ID | `trk_score_v`, `trk_llr_pid_score_v` |
| Topological score | `topological_score` |
| Reconstructed track energy | `trk_energy_tot` |
| Muon momentum estimates | `trk_range_muon_mom_v`, `trk_mcs_muon_mom_v` |

For MC category labels, the recorded interpretation is:

| Category | Interpretation |
| ---: | --- |
| 4 | Cosmic event misidentified as a neutrino interaction |
| 5 | Out-of-fiducial-volume event |
| 7 | External / beam-off background (EXT) |
| 10 | $\nu_e$ charged-current interaction |
| **21** | **$\nu_\mu$ charged-current signal** |
| 31 | Neutrino neutral-current interaction |

The notes identify **category 21 as the dominant signal class** in the examined sample and describe its topological-score distribution as concentrating more strongly towards the high-score side than the backgrounds. This is a qualitative observation; no count or discrimination threshold is read from that handwritten comparison.

### Fiducial-volume and EXT interpretation

The notes explain that events near detector boundaries may have incomplete tracks or energy deposition and are susceptible to reconstruction errors. A contained fiducial volume is therefore used for better-quality event selection. **EXT** describes activity measured with the neutrino beam off, notably cosmogenic backgrounds, and is not itself an oscillated neutrino signal.

**Status:** Concepts and exercise responses recorded. By **9 October**, the student reported having reached the Random Forest code and preparing to train/tune it, which is a progress marker but does not date every preceding detector/event-display exercise. No independently dated Week 2 event-display run or measured count is asserted.

## Week 3 — Random forests, data visualisation and first selections

**Date written on notes:** 13 October 2026; **Git commit:** 13 October 2026.  
**Evidence:** Handwritten Exercises 5–7; 9 October contemporaneous report of reaching the RF stage; commit `fc0a270`; laboratory manual §§10–11.

### Aim and method

Investigate whether machine-learning classification and exploratory distributions can discriminate backgrounds from the $\nu_\mu$ CC signal.

The notes sketch how a **decision tree** separates observations by sequential feature thresholds, and how a **random forest** aggregates predictions from multiple trees. They record Gini impurity,

$$
G=1-\sum_k p_k^2,
$$

and note overfitting when partitions become too specialised to training data.

The exercise protocol calls for training on non-signal classes $\{4,5,7,31\}$, an 80:20 train/test split, and a random forest with **1,000 trees**, maximum depth **8**, and the Gini criterion. These are the manual's prescribed settings; the handwritten theory notes alone do not establish every setting of the saved model.

### Work evidenced by Git

The **13 October** commit explicitly reports **balanced training** and **energy-cut scans** in `MainAnalysis_template.ipynb`. This supports that these analyses were added to the repository, although the commit description does not provide final hyperparameters or measured validation metrics.

### Findings and questions noted

- Class imbalance matters: a classifier can show misleading aggregate accuracy when one class dominates.
- Increasing tree depth can improve training fit but also increase variance/overfitting. More trees generally stabilise an ensemble rather than guaranteeing that its classifications become correct.
- The notes list the need to **explain the confusion chart** and why particular classes are confused. Class-specific precision/recall and a confusion matrix are more informative than accuracy alone.
- Exercise 7 was framed as: first plot distributions, then choose effective cuts, and justify the physical relevance of each chosen variable.

**Open question at the time:** How do the distributions support each candidate threshold, and how much signal is sacrificed for each improvement in background rejection?

**Git evidence:** [Update analysis with balanced training and energy cut scans — `fc0a270`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/fc0a2702f35d0bb103e22845df9acafa141c86df).

## Week 4 — Selection cuts, sample quality and initial oscillation checks

**Dated snapshot:** 25 October 2026.  
**Evidence:** Saved [`docs/week-04.md`](https://github.com/BouillieAnonymous/MicroBooNE_lab/blob/main/docs/week-04.md) and commit `a3fb7e5`; these results were transcribed from saved notebook outputs and **were not freshly re-run** for this reconstruction.

### Exercise 7 — Inspect distributions and apply cuts

The analysis inspected **18 variables** and applied the same selection definition to simulated MC+EXT and observed data:

| Quantity | Cut recorded in the saved snapshot |
| --- | --- |
| Reconstructed energy | `trk_energy_tot < 2 GeV` |
| Reconstructed vertex x | `20 < x < 235 cm` |
| Reconstructed vertex y | `-100 < y < 100 cm` |
| Reconstructed vertex z | `20 < z < 1000 cm` |
| Topological score | `topological_score > 0.20` |

Fresh, uncut input copies were used on section reruns to prevent unintended accumulation of selections. This is important because repeated in-place cuts can otherwise change the denominator of later efficiency calculations.

**Selected row counts:** **88,703 MC+EXT rows** and **16,895 data rows**. These are row counts from the saved analysis, not guaranteed counts of unique neutrino interactions.

### Exercise 8 — Purity and signal efficiency

The analysis added a weighted signal/background cutflow with cumulative signal efficiency, step-wise signal loss and step-wise background rejection. For a selected sample $S$, the conceptual definitions are

$$
\mathrm{Efficiency}=\frac{N_{\mathrm{signal,selected}}}{N_{\mathrm{signal,initial}}},\qquad
\mathrm{Purity}=\frac{N_{\mathrm{signal,selected}}}{N_{\mathrm{all,selected}}}.
$$

The saved notebook reports **weighted-row** results:

| Metric | Recorded value | Qualification |
| --- | ---: | --- |
| Final signal purity | **86.1%** | Weighted-row estimate |
| Signal efficiency relative to uncut MC | **32.4%** | Weighted-row estimate |
| Signal efficiency relative to energy-selected MC | **72.4%** | Different denominator |
| Optional post-selection four-background random-forest test accuracy | **56.7%** | Row-based split; not independent validation |

These figures describe the recorded selection configuration, **not** a final optimised or independently validated event selection. In particular, multiple rows may correspond to the same physical event; a row-level train/test split may leak information between sets.

### Exercise 9 — Weighted reconstructed-energy spectra

MC and real-data reconstructed-energy histograms were compared using shared **0–2 GeV** bins. The notebook used MC event weights, estimated MC statistical uncertainty from $\sum w_i^2$, added a flat **15% systematic component**, and used approximate Poisson errors for data. This follows the manual's intended MC-versus-data comparison while keeping simulation and observation conceptually distinct.

### Exercise 10 — First muon-survival reweighting and χ² comparison

For a two-flavour disappearance model, the survival probability is

$$
P_{\mu\mu}(E)=1-\sin^2(2\theta)\sin^2\!\left(1.27\frac{\Delta m^2[\mathrm{eV}^2]\,L[\mathrm{km}]}{E[\mathrm{GeV}]}\right),
\qquad L\simeq0.47\ \mathrm{km}.
$$

The saved analysis applied this probability to **signal MC weights using true neutrino energy**, before histogramming in reconstructed energy. Non-signal backgrounds should not be suppressed by the muon-neutrino signal survival probability. Using true energy for the propagation model avoids confusing detector reconstruction errors with the underlying oscillation phase.

An **illustrative**, not fitted, comparison is recorded:

| Scenario | Saved χ² | Conditions |
| --- | ---: | --- |
| No oscillation | **14.55** | 19 bins; fixed 15% MC uncertainty |
| Example oscillation | **44.37** | $\Delta m^2=1\ \mathrm{eV}^2$, $\sin^2(2\theta)=0.5$; same 19 bins/uncertainty model |

The example oscillation makes this particular comparison *worse*, not better. It does not establish that oscillations in general are excluded. The χ² uncertainty definition here differs from the uncertainty display in Exercise 9, so comparisons beyond the stated example need a consistent objective.

### Week 4 conclusions / limitations

The documented workflow progressed from feature histograms to explicit cuts, weighted efficiency/purity, spectrum comparison and initial oscillation reweighting. The saved report still lists closure-sample validation, parameter fitting and independent selection-threshold validation as **pending on 25 October**.

**Evidence:** [25 October commit — `a3fb7e5`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/a3fb7e56695cb32fbfe698628a3f82ef07279ba5) and [Week 4 progress snapshot](https://github.com/BouillieAnonymous/MicroBooNE_lab/blob/main/docs/week-04.md).

## Week 5 — Laboratory session: closure test, parameter fitting and confidence regions

**Calendar interval:** 26 October–1 November 2026. **Laboratory activity: explicitly confirmed by the student.**  
**Direct contemporary evidence:** project discussions on **27–28 October 2026**; **27 October** Git commit `f62fff7`; undated handwritten Exercises 10–11 and χ²/contour sketches. The timing of every handwritten line cannot be independently determined.

### What was actually done (Exercises 11–12)

On **28 October**, the student specifically reported **having completed Exercise 12**, rather than merely planning it. Together with the commit from 27 October and the 27 October discussion of Exercises 11a/11b, this establishes the following Week 5 progress:

- **Exercise 11a — closure test:** implemented a χ² objective that compares reweighted MC with the provided `oscillated_data.pkl` reference sample, designed to check whether injected oscillation parameters can be recovered. The actual injected values and quality of closure were **not independently checked** during this retrospective write-up.
- **Exercise 11b — comparison with MicroBooNE data:** scanned the two free oscillation parameters, $\Delta m^2$ and $A=\sin^2(2\theta)$, constructed a **two-dimensional χ² grid/heatmap** and investigated the minima. The 27 October repository commit explicitly records separate closure and real-data parameter grids and bounded numerical minimisation.
- **Exercise 12 — confidence regions:** explored the fit in two dimensions and analysed confidence contours, including disconnected **1σ/2σ** regions seen for some scanning ranges. The student reported the exercise as completed on **28 October**, though the exact contour figure and numerical best-fit coordinates are not independently available here.
- **Physical interpretation:** discussed the meaning of the best-fitting regions and the possibility that a restricted scan or a single optimisation run would not find the global minimum.

A representative chi-squared objective is

$$
\chi^2(\Delta m^2,A)=\sum_i\frac{\left[N_i^{\mathrm{MC}}(\Delta m^2,A)-N_i^{\mathrm{target}}\right]^2}{\sigma_i^2},
\qquad A=\sin^2(2\theta).
$$

The **closure target** is `oscillated_data.pkl`; the **physics comparison target** is real MicroBooNE beam data. These must remain distinct analyses. Oscillation reweighting is applied to the appropriate $\nu_\mu$ CC signal component using true neutrino energy, while background categories remain present in the prediction but are not given the signal disappearance weight.

### Exercise 11 — Closure scan and candidate minima

![Exercise 11 closure scan with the minimum on the scanned grid](week-01-08-figures/ex11-closure.png)

*Closure scan. The colour shows the $\chi^2$ for each trial parameter pair against the supplied oscillated sample. The star marks the lowest sampled point, and the lines show the nominal 1σ, 2σ and 3σ contours.*

![Exercise 11 closure diagnostic showing the candidate grid minima](presentation-and-script-figures/script-closure-minima.png)

*Candidate grid minima. The gold star marks the lowest point on this diagnostic scan. The red circles mark other candidate local minima used to select starting points for the continuous fit. The dated scan above and this diagnostic have different grid minima and colour scales.*

### Investigation of multiple local minima

An important part of the Week 5 investigation was **not obvious from the commit title alone**. As the student explained in the **28 October** conversation, the idea came from a **discussion with friends**: choosing different parameter ranges exposed multiple separated 1σ/2σ confidence regions. That suggested investigating **multiple local minima**, rather than trusting one contour window or one optimiser starting point.

The subsequent work explored minima in different regions of parameter space. Scientifically, disconnected low-χ² regions may arise from the periodic oscillation phase and limited energy/baseline information, but the existence and locations of the particular regions in this analysis still depend on the saved data, binning, error model and scan bounds. This record **does not invent** the number of minima or their coordinates.

### Grid search and continuous minimisation

The grid scan evaluates $\chi^2$ at fixed pairs of mass-squared splitting $\Delta m^2$ and disappearance amplitude $A=\sin^2(2\theta)$. Continuous minimisation evaluates the same weighted MC+EXT prediction at parameter values between the grid points. The searches use the scanned mass-splitting range and allow $0\le A\le1$.

- **Single starting point for the beam-on fit.** Find the lowest $\chi^2$ on the real-data grid with `argmin`. Start `L-BFGS-B` at that parameter pair and vary both parameters continuously to refine the fit to `data_flattened.pkl`.
- **Multiple starting points for the closure fit.** Compare each point with its neighbours in a $3\times3$ grid window. A point with $\chi^2$ no higher than its neighbours is a candidate local minimum. Sort the candidates by their grid $\chi^2$, run `L-BFGS-B` independently from up to ten of the lowest candidates, and keep the converged fit with the lowest $\chi^2$ against the spectrum from `oscillated_data.pkl`.

A coarse grid can sample a narrow minimum off-centre, giving it a higher sampled $\chi^2$ than a broader minimum. Refining several candidates reduces dependence on the initial grid point. The best fit is the lowest value found from those starts, and a result on a parameter boundary needs separate interpretation.

In the later Week 10 fit, the best amplitude was found at each mass splitting to form a one-dimensional $\chi^2$ profile. Each resolved interior minimum was then refined between its immediate left and right grid neighbours. The fit compared those refinements with the best grid point and both endpoints. [Analysis notebook](../MainAnalysis_template.ipynb)

### Interpretation and validation limitations

The handwritten sketch of a χ² valley and the $A\to0$ limit remain relevant: when the oscillation amplitude approaches zero, predicted counts become insensitive to $\Delta m^2$, which can cause weak identifiability. For joint two-parameter contours, common nominal reference increments are $\Delta\chi^2\approx2.30,6.18,11.83$ for 1σ/2σ/3σ and $4.61,5.99,9.21$ for 90%/95%/99% confidence, subject to the objective's statistical assumptions and parameter-boundary effects.

**Completed-work assessment:** **Exercises 11–12 were completed according to the student's dated account**, supported by an implementation commit. This is stronger evidence than the previous version's generic wording, “scans implemented.” It still should **not** be turned into an unsupported claim that a numerically exact injected parameter pair was recovered, that all confidence regions have validated coverage, or that a final physical exclusion was established.

**Next steps noted at that time:** Exercises 13–14 were anticipated for the following teaching week; replacing or improving the relatively weak Random Forest was considered as a **possible later task**, not an accomplished Week 5 model improvement.

**Evidence:** [27 October fitting commit — `f62fff7`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/f62fff799ee41f2cf17b2e5bfef811507822756e); student's dated project conversations on **27–28 October 2026**.

## Week 6 — Reading Week: no laboratory experiment

**Calendar interval:** 2–8 November 2026.  
**Laboratory attendance:** **No experimental session took place**, as explicitly confirmed by the student. Week 6 was Reading Week.

**No laboratory experiment, data-taking session, or new MicroBooNE analysis result is attributed to this week.** The absence of a commit is only secondary evidence: the primary reason for marking the week as inactive is the student's direct confirmation. Any undated handwritten material discussing the fitting or sterile-neutrino theory is assigned to the surrounding **Weeks 4–5 or Week 7 blocks according to content and dated evidence**, not automatically to Week 6.

This is a scheduled break in the laboratory chronology, **not a missing or failed experimental session**.

## Week 7 — Oscillation analysis update and the 3+1 neutrino framework

**Evidence:** Handwritten pages headed **Week 7 — Exercise 13/14**; project discussion on **10 November 2026** about the Exercise 14 comparison; 11 November 2026 commit `9100966`. This is the week after the laboratory-free Reading Week.

### Git milestone

On **11 November**, the main notebook was committed with the message **“Complete week 7 MicroBooNE oscillation analysis.”** This establishes an updated analysis snapshot. Because the notebook's full saved cell outputs were not directly accessible for this reconstruction, the wording of the commit is not treated as independent confirmation of a numerical physics conclusion.

### Exercise 13 — 3+1 mixing and oscillation amplitudes

The notes extend the three active flavours with a hypothetical sterile state $\nu_s$ and a fourth mass eigenstate $\nu_4$, using a 4×4 mixing matrix. The key elements written in the notes/manual are

$$
|U_{e4}|^2=\sin^2\theta_{14},\qquad
|U_{\mu4}|^2=\sin^2\theta_{24}\cos^2\theta_{14}.
$$

Define $\Phi=1.27\,\Delta m_{41}^2L/E$, with $\Delta m_{41}^2$ in $\mathrm{eV}^2$, $L$ in km and $E$ in GeV. In the short-baseline 3+1 approximation,

$$
P_{\mu\mu}=1-4|U_{\mu4}|^2(1-|U_{\mu4}|^2)\sin^2\Phi,
$$

$$
P_{ee}=1-4|U_{e4}|^2(1-|U_{e4}|^2)\sin^2\Phi,
$$

$$
P_{\mu e}=4|U_{\mu4}|^2|U_{e4}|^2\sin^2\Phi.
$$

Consequently,

$$
\sin^2(2\theta_{\mu\mu})=4|U_{\mu4}|^2(1-|U_{\mu4}|^2),
\quad
\sin^2(2\theta_{ee})=4|U_{e4}|^2(1-|U_{e4}|^2)
=\sin^2(2\theta_{14}),
$$

$$
\sin^2(2\theta_{\mu e})=4|U_{\mu4}|^2|U_{e4}|^2.
$$

The handwritten derivation works through the first two disappearance amplitudes and the appearance amplitude. This section records the scientifically interpreted equations, rather than reproducing every crossed-out line.

### Exercise 14 — Relating disappearance and appearance parameters

Writing $A_{\mu\mu}=\sin^2(2\theta_{\mu\mu})$ and $A_{ee}=\sin^2(2\theta_{ee})$, the quadratic relations imply

$$
|U_{\mu4}|^2=\frac{1\pm\sqrt{1-A_{\mu\mu}}}{2},\qquad
|U_{e4}|^2=\frac{1\pm\sqrt{1-A_{ee}}}{2}.
$$

The **sign choice is a physical branch assumption**, not a trivial algebraic detail. For the often-used small-mixing branch (both minus signs),

$$
A_{\mu e}=\left(1-\sqrt{1-A_{\mu\mu}}\right)
\left(1-\sqrt{1-A_{ee}}\right).
$$

The notebook explicitly writes down the lab's comparison value $A_{ee}=\sin^2(2\theta_{14})=0.24$. The intended next step is to map the muon-disappearance constraint into a muon-to-electron appearance parameter space and compare it with the supplied LSND/MiniBooNE reference regions.

**Contemporaneous progress note (10 November):** The student discussed converting MicroBooNE's $A_{\mu\mu}$ constraint into $A_{\mu e}$ for comparison with `LSNDdata.csv` and `MiniBooNEdata.csv`, rather than treating this as a new raw-event analysis. For the small-mixing branch with $A_{ee}=0.24$,

$$
A_{\mu e}=(1-\sqrt{1-0.24})(1-\sqrt{1-A_{\mu\mu}})
\approx 0.12822(1-\sqrt{1-A_{\mu\mu}}).
$$

The transformation changes the displayed appearance-amplitude coordinate while retaining the relevant mass-splitting parameter; the χ² surface is not independently refitted by an axis change. The conversation and handwritten derivation support **work on the conversion and its interpretation**. They do **not** independently verify a final numerical overlay or an experimental exclusion.

**Limitations:** An overlap or non-overlap of plotted contours depends on the actual likelihood construction, dataset, conventions, parameter branch and confidence-level calibration. The handwritten equations alone do not establish that LSND or MiniBooNE is excluded or supported.

### Supporting paper

The provided 2021 MicroBooNE CNN/MPID paper describes a separate particle-identification approach using LArTPC images and five output scores (electron, photon, muon, charged pion and proton). Its relevance here is background on ML-assisted track/shower recognition and signal/background separation. No evidence in the current record shows that the paper's 512×512 CNN was trained or evaluated as part of this student's analysis.

**Git evidence:** [Complete week 7 MicroBooNE oscillation analysis — `9100966`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/9100966ca0936684017d3ae31cae8215a11d9f52).

## Week 8 — Four-background classification with XGBoost

**Week of 16–22 November 2026.** The student confirmed the week attribution on 24 November. The results below come from the saved Extension A1 and A2 cells in [`MainAnalysis_template.ipynb`](../MainAnalysis_template.ipynb).

### Status at the beginning of this week

- [x] Two-flavour oscillation derivation recorded in handwritten notes.
- [x] Detector topology, signal/background categories and selection-variable definitions recorded.
- [x] Weighted selection cutflow, energy plots and preliminary reweighting documented in the Week 4 snapshot.
- [x] **Week 5 laboratory session**: student reported **Exercises 11–12 completed by 28 October**, including 2D parameter-space plots, confidence regions and exploration of local minima; Git confirms fitting machinery.
- [x] **Week 6 Reading Week**: no laboratory experiment (intentional break).
- [x] Week 7 notebook update committed and handwritten 3+1 derivations present; Exercise 14 transformation discussed on 10 November.
- [ ] Independently verify that the saved closure test recovers the reference sample's injected parameters.
- [ ] Record numerical best fit(s), minimiser status and objective definition from a fresh run.
- [ ] Check that confidence contours use the intended $\Delta\chi^2$, degrees of freedom and branch conventions.
- [ ] Verify any conversion from $A_{\mu\mu}$ to $A_{\mu e}$ before comparison with MiniBooNE/LSND.
- [ ] Document event-level versus row-level counting and investigate potential train/test event leakage.
- [ ] Export final figures, code version, parameter settings and numerical results for the final report.
- [ ] Extend the classifier study to a signal-selection comparison and pursue the detector/reconstruction and systematic-uncertainty studies in §3.

### Extension A1 — Random Forest and XGBoost benchmark

Used **319,216 uncut MC + EXT rows** from background categories 4 (Mis-ID), 5 (out of fiducial volume), 7 (EXT) and 31 (neutrino NC). Both models used the same 16 reconstructed features and the natural class mix. Physics weights were audited and all were finite. Training and evaluation gave each row equal weight.

The split used **228,010 training**, **45,603 validation** and **45,603 test** rows. It grouped rows by the fingerprint of their model inputs. **12,249 rows** shared their inputs with at least one other row, and the split check found zero shared fingerprints across partitions. The flattened input lacks a reliable run/subrun/event key, so physical event overlap remains unverified.

### Extension A2 — Focal loss versus cross-entropy

Reused the features and partitions from A1. Both XGBoost models use histogram trees, a maximum depth of 8, a learning rate of 0.05 and early stopping after 30 rounds without validation log-loss improvement. The focal model uses equal class weights and $\gamma=2$, with an exact gradient and a positive diagonal Hessian approximation. The cross-entropy baseline is configured for CUDA and the focal model inherits that setting.

| Model | Test accuracy | Balanced accuracy | Macro F1 | Best boosting round |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 64.85% | 54.81% | 51.53% | — |
| XGBoost, cross-entropy | 72.35% | 65.05% | 64.78% | 1,582 |
| XGBoost, focal loss | 72.36% | 65.48% | 66.08% | 2,943 |

The first CPU-only XGBoost run reached 69.58% accuracy, 60.94% balanced accuracy and 59.15% macro F1 at round 500. The table uses the later cross-entropy baseline recorded alongside focal loss. In that comparison, focal loss gained **1.31 percentage points in macro F1** according to the saved output. Mis-ID recall rose from **19.00% to 25.64%**, while its precision fell from **47.05% to 46.24%**. EXT recall fell from **85.38% to 83.86%** and NC recall from **74.24% to 70.92%**. These are single-split background-classification results. The benchmark excludes category 21 signal, so signal efficiency, purity and effects on the oscillation fit remain open.

### Runtime investigation

- Prediction through the best round uses four trees per round, giving 6,328 trees for cross-entropy and 11,772 for focal loss. The focal model traverses about 1.86 times as many trees per row. The full comparison cell has no separate timings for prediction, metrics and plotting.
- A local XGBoost 3.4.1 smoke test reproduced the `DMatrix` prediction fallback with a CUDA model and a CPU pandas DataFrame. The saved focal training output also warns that `devicae` is ignored. The valid `device="cuda"` setting is inherited from the baseline.
- The Python focal objective runs during training. A standalone test of the callback on a synthetic margin array of shape $228{,}010 \times 4$ took about 87 ms per call at the median. A real-data training and inference timing breakdown remains open.

## Week 9 — XGBoost optimisation and muon-neutrino signal selection

**24 November 2026.** Saved the Week 8 notebook, results and XGBoost dependency in commit `66d960f`.

### XGBoost runtime on the original data split

Timed XGBoost 3.4.1 on the RTX 5060 Laptop GPU. Both models trained on `cuda:0`, using the same 228,010 training rows and 45,603 validation rows as Week 8.

| Week 8 implementation | Fit time | Best boosting round | Median prediction time, 45,603 test rows |
| --- | ---: | ---: | ---: |
| Cross-entropy | 43.79 s | 1,582 | 92.0 ms |
| Focal loss | 270.82 s | 2,943 | 161.4 ms |

Prediction timings include the pandas input and label output of `model.predict()`; they exclude the metrics and plots. With a reused `DMatrix`, the first prediction still took about 85 ms for cross-entropy and 156 ms for focal loss. Later calls on the same matrix benefited from XGBoost's prediction cache. The largest measured cost was focal training.

Optimised the CPU focal callback in the [analysis notebook](../MainAnalysis_template.ipynb). It now stores each class column contiguously for the softmax reductions and writes the true-class gradient directly, avoiding a copy of the probability matrix. The focal model still inherits the CUDA tree-training settings from the baseline. The synthetic 228,010-row, four-class check gave identical gradients and Hessians and reduced median callback time from 60.7 to 40.2 ms.

A second full focal training run on `cuda:0` took **198.56 s**, down from **270.82 s** (27% less wall time in these two runs). Validation again selected round **2,943**. On the same test split, accuracy was **72.36%**, balanced accuracy **65.48%** and macro F1 **66.08%**, matching the saved Week 8 values at the reported precision. On the trained model's margins for all 228,010 training rows, both callbacks produced identical gradients and Hessians. The median callback time on those margins fell from **48.7 ms to 32.1 ms**.

### Muon-neutrino recognition and cosmic-background rejection

[Extension A3](../MainAnalysis_template.ipynb) trains new cross-entropy and focal-loss XGBoost models on all six categories using the same 16 reconstructed features and grouped split. It uses 396,874 training rows, 79,375 validation rows and 79,375 held-out rows. The held-out sample includes 33,454 category-21 muon-neutrino CC rows. A predicted category of 21 defines signal selection. The tables use unweighted row counts.

| Metric | Cross-entropy | Focal Loss |
| --- | ---: | ---: |
| Signal recall | 90.53% (30,287/33,454) | 90.44% (30,256/33,454) |
| Signal purity | 80.23% (30,287/37,749) | 80.57% (30,256/37,554) |
| Category 4 cosmic mis-ID selected as signal | 21.12% (1,536/7,274) | 20.21% (1,470/7,274) |
| Category 7 beam-off EXT selected as signal | 10.59% (2,049/19,348) | 10.16% (1,966/19,348) |
| Validation-selected round | 2,045 | 4,621 |
| Training time on `cuda:0` | 100 s | 786 s |

Focal loss selected 164 fewer background rows and 31 fewer true signal rows under the default decision rule.

### Selection efficiency by energy and oscillation closure

[Extension A4](../MainAnalysis_template.ipynb) uses the existing A3 models. Within the original 0–2 GeV reconstructed-energy window, it replaces the fiducial and topology cuts with a threshold on the category-21 score. The two thresholds were fixed on the validation set to match the original cuts' 32.42% inclusive weighted signal efficiency. The approximate thresholds were 0.8457 for cross-entropy and 0.7961 for focal loss.

| Held-out MC+EXT result | Original cuts | Cross-entropy | Focal Loss |
| --- | ---: | ---: | ---: |
| Weighted signal efficiency | 32.13% | 32.08% | 32.29% |
| Weighted signal purity | 85.85% | 93.39% | 93.58% |
| Residual background weight | 319.72 | 137.07 | 133.61 |
| Signal efficiency below 0.4 GeV true energy | 27.68% | 3.21% | 10.09% |
| Signal efficiency at 0.4–0.6 GeV true energy | 35.45% | 21.33% | 24.50% |

The classifiers retain similar overall weighted signal and less than half the background weight, while retaining substantially less low-energy signal. The notebook compares selected reconstructed-energy spectra for real data and held-out MC+EXT scaled to full exposure by category. It also compares classifier-score distributions and reconstructed energy below the frozen threshold. The predicted signal share below the threshold was 42.62% for cross-entropy and 42.11% for focal loss, so that region contains substantial signal.

All three selections recovered the deterministic injection of $\Delta m^2=1\,\mathrm{eV}^2$ and $\sin^2(2\theta)=0.5$ on held-out rows. With the supplied oscillated weights, the best fits were approximately (11.07 eV², 0.631) for the original cuts, (11.10 eV², 0.594) for cross-entropy, and (10.99 eV², 0.594) for focal loss. The supplied file shares the event records with MC+EXT and changes the weights. Its injection parameters are unspecified. This verifies the code on a known injection and shows how the supplied-weight fit changes with selection. Independent event-level validation and detector-modelling uncertainties remain open.

The notebook stores the rendered results. The fitted models, split indices, frozen thresholds, scores, selection masks and result tables are saved locally under `data/a4_run/`; the notebook contains model-reload instructions.

---

## Week 10 — Real-data oscillation scans after classifier selection

**1 December 2026.** Extension A5 applies the Exercise 12 oscillation grid and fixed 15% bin uncertainty to the three frozen A4 selections. The prediction for each selection uses the same held-out MC+EXT split and its category exposure scales. Its observed spectrum uses the matching selection on real data.

| Selection | Populated prediction bins | Minimum grid χ² | No-oscillation χ² |
| --- | ---: | ---: | ---: |
| Original cuts | 36 | 49.50 | 49.50 |
| Cross-entropy | 34 | 294.49 | 294.49 |
| Focal Loss | 35 | 61.37 | 61.37 |

All minima occur at the grid's lower corner ($\Delta m^2=0.0001\,\mathrm{eV}^2$, amplitude 0.1), where the predicted spectrum is effectively the no-oscillation spectrum. Cross-entropy shows substantially greater data–prediction disagreement under this uncertainty model. The selections have different event samples and populated bins, so the raw χ² values serve as diagnostics. The heatmaps and summary table are saved in the analysis notebook.

The continuous fit extended the amplitude range to [0, 1] and refined the resolved minima over $0\leq\Delta m^2\leq50\,\mathrm{eV}^2$. Original cuts gave (4.24099 eV², 0.01568), improving χ² by 0.12762 over no oscillation. Focal Loss gave (4.45298 eV², 0.02487), improving χ² by 0.33959. Cross-entropy preferred zero amplitude, where the mass splitting is unconstrained. Both nonzero amplitudes lie below the original heatmap's lower bound of 0.1.

The controlled A5 comparison supersedes the selection-specific bin scans above. All three selections use the same 34 reconstructed-energy bins with positive predictions in every branch. Continuous minimum χ² values are 46.23 (original cuts), 294.49 (cross-entropy) and 44.44 (Focal Loss). Original cuts favour an amplitude of 0.016 at 4.30 eV², improving χ² by 0.13 over no oscillation. Both classifiers minimise at zero amplitude. At 1 eV², the approximate expected 95% contour crosses amplitudes 0.218, 0.192 and 0.189 respectively. This expected comparison uses no-oscillation pseudo-data and the same fixed 15% error prescription. It provides a sensitivity diagnostic with approximate contours.

## 3. Research extensions and remaining work

The student identified three directions during Week 8 planning on 17 November 2026. Week 8 produced the exploratory tabular benchmark for Extension A. Week 9 added a comparison at the default decision rule and at matched inclusive signal efficiency, plus energy-dependence and closure checks. Event-level validation and detector-modelling checks remain open, along with Extensions B and C.

### Extension A — Improved machine-learning models for event classification and selection

**Research question:** Can a more capable or better-calibrated classifier improve the separation of signal and backgrounds without excessively reducing the muon-neutrino CC sample or biasing the reconstructed-energy distribution?

**Existing baseline:** Exercise 6 uses a tabular Random Forest trained on the **four non-signal categories** $\{4,5,7,31\}$, rather than directly distinguishing category 21 signal from all backgrounds. A saved post-selection diagnostic reported **56.7% accuracy** using a row-based split; this is not a reliable event-level benchmark and is not itself evidence that replacing the model will improve the downstream oscillation fit.

**Proposed approach:**

1. **Reproduce and audit the baseline.** Identify the exact label set, feature list, event identifiers, sample weights and train/test split. Where multiple rows belong to a single physical event, split or group by event to avoid leakage; use a held-out test set.
2. **Compare tabular classifiers first.** Consider a tuned Random Forest, histogram-based gradient boosting and, if available, XGBoost or LightGBM. Keep training data, splits and evaluation criteria consistent; check class imbalance and use appropriate weighting.
3. **Measure class-wise performance.** Compare confusion matrices, precision/recall, macro-F1, class-weighted scores and (for a signal-vs-background classifier) ROC/precision–recall curves, particularly at the signal-efficiency operating points of interest.
4. **Connect the classifier to physics selection.** If the aim is to improve category-21 purity/efficiency, explicitly formulate a signal-versus-background task or derive a signal score; the existing four-background classifier cannot simply be substituted for the selection cuts without changing the target.
5. **Perform a controlled selection comparison.** At fixed signal efficiency, measure changes in background rejection, sample purity, selected-energy spectrum and, only if statistically justified, downstream oscillation sensitivity. Avoid optimising and evaluating on the same data.

**Possible longer-term option — image CNN:** The supplied 2021 MicroBooNE MPID paper uses **512 × 512 LArTPC images** and predicts the presence of five particle species. Reproducing or adapting this approach would require a suitable image dataset, particle-level target definitions and substantially more effort. Its multi-label particle-content task is **not equivalent** to the current event-category classification task; therefore a CNN is not necessarily the most practical first improvement.

**Week 8 outputs:** A Random Forest/boosted-tree comparison, confusion matrices and class-specific metrics on a grouped row-level split. **Week 9 outputs:** Signal recall, purity and per-background misidentification rates at the default predicted-class operating point, followed by a matched-efficiency comparison and the effect on the energy spectrum. **Remaining deliverables:** An event-level validation protocol, purity–efficiency curves and an assessment of detector-modelling uncertainties.

### Extension B — MicroBooNE detector physics, readout and event reconstruction

**Research question:** How does a physical interaction in liquid argon become the reconstructed observables used by the analysis, and what detector/reconstruction effects can cause apparent event misidentification or distorted energies and positions?

This is an **instrumentation and reconstruction** project in its own right; it is related to uncertainty modelling, but is not merely an attempt to explain the 15% uncertainty assumption.

**Proposed approach:**

1. **Trace the signal chain:** neutrino–argon interaction $\rightarrow$ outgoing charged particles $\rightarrow$ ionisation charge and scintillation light $\rightarrow$ drifting electrons in the electric field $\rightarrow$ wire/time measurements and photomultiplier signals $\rightarrow$ reconstructed vertex, tracks, showers and particle-ID scores.
2. **Study the geometry and readout:** the MicroBooNE TPC has **three wire planes: two induction planes and one collection plane**, oriented differently. Explain how wire position, drift time and scintillation timing constrain the 3D reconstruction, rather than describing all three as collection planes.
3. **Link detector physics to features already used:** `reco_nu_vtx_sce_*` and space-charge corrections, `trk_len_v`, `trk_distance_v`, `trk_score_v`, `trk_llr_pid_score_v`, `topological_score`, `trk_energy_tot` and the different muon momentum estimates.
4. **Investigate reconstruction failure modes:** incomplete tracks at fiducial boundaries, overlapping cosmic tracks, imperfect vertex association, wire/noise response, electron attenuation and space-charge distortions. Explain how these could impact both topology-based classification and reconstructed energy.
5. **Use concrete examples:** select a small number of available event displays and annotate which features appear track-like, shower-like or ambiguous, ideally comparing the three wire views of the same event.

**Suggested deliverables:** A detector-to-data signal-flow diagram, an annotated event-display set and a feature-to-physical-mechanism table. If time permits, quantify one reconstruction effect using existing variables or simulated samples. **Not yet performed.**

### Extension C — Origin and treatment of the nominal 15% systematic uncertainty

**Research question:** What physical and analysis assumptions contribute to systematic uncertainty in the predicted reconstructed-energy spectrum, and how do different uncertainty models change the $\chi^2$ surface and oscillation-parameter confidence regions?

**Essential distinction:** The lab manual says the systematic uncertainty **may be approximated as 15% in each energy bin** for this teaching exercise. That is a *simplified analysis prescription*, **not** proof that the MicroBooNE instrument has a universal 15% measurement error, or that the uncertainty has been derived solely from detector geometry.

**Potential sources to investigate:** beam/neutrino-flux prediction, neutrino–argon cross-section and nuclear modelling, detector response (charge drift, recombination, calibration, noise and space-charge effects), event reconstruction, background normalisation and selection efficiency. Not all contributions are independent, constant with energy or the same for signal and backgrounds.

**Proposed comparison of uncertainty models:**

- **Current approximation:** Independent-bin treatment with $\sigma_{\mathrm{sys},i}=0.15\,\mu_i$, if that is indeed how the existing $\chi^2$ was implemented.
- **Statistical + diagonal systematic model:** Incorporate data counting errors and finite weighted-MC statistics; for weighted MC a common approximation to the per-bin variance is $\sum_{j\in i}w_j^2$.
- **Correlated systematic model:** As a sensitivity study, compare a common 15% normalisation nuisance with independent 15% bin errors. A fully correlated normalisation covariance has the schematic form $V_{ij}^{\mathrm{norm}}=(0.15)^2\mu_i\mu_j$; it is not invertible without additional statistical/uncorrelated contributions or a nuisance-parameter formulation.
- **If response information is available:** Explore energy-dependent errors or a physically motivated covariance. Do not present guessed component sizes as measured MicroBooNE uncertainties.

The general correlated quadratic statistic is

$$
\chi^2(\boldsymbol\vartheta)
=\bigl[\boldsymbol d-\boldsymbol\mu(\boldsymbol\vartheta)\bigr]^{\!T}
V(\boldsymbol\vartheta)^{-1}
\bigl[\boldsymbol d-\boldsymbol\mu(\boldsymbol\vartheta)\bigr],
$$

where $\boldsymbol d$ is the observed binned spectrum, $\boldsymbol\mu(\boldsymbol\vartheta)$ the prediction for oscillation parameters $\boldsymbol\vartheta$, and $V$ a documented statistical-plus-systematic covariance. This formula requires a suitable positive-definite covariance (or a statistically equivalent nuisance-parameter treatment). If the uncertainty model or its parameter dependence is changed, the validity of simple $\Delta\chi^2$ confidence thresholds should be reconsidered.

**Suggested deliverables:** An uncertainty-source inventory with references, explicit comparison of at least two defensible error prescriptions, before/after $\chi^2$ maps, best-fit locations and confidence contours, and a discussion of what does or does not change. **Not yet performed.**

### Relationship and scope of the three extensions

| Direction | Primary question | Quantifiable output | Scope caution |
| --- | --- | --- | --- |
| A. Improved ML | Can a classifier make better event selections? | Per-class metrics; purity vs. efficiency; downstream selection comparison | Avoid leakage and confusing four-background classification with signal selection |
| B. Detector/reconstruction | Why do the observed features and failure modes arise? | Annotated detector/event displays; feature–mechanism mapping | Detector study is independent of the fixed 15% assumption |
| C. Systematic uncertainties | How do uncertainty assumptions affect oscillation inference? | Covariance/error-model comparison; $\chi^2$ and CL contour stability | Do not treat the illustrative 15% as a calibrated detector-only uncertainty |

**Suggested sequence:** Start with **A (a tabular boosted-tree benchmark)** and **C (an auditable error-model comparison)** for concrete quantitative extensions. Run **B in parallel as the physical explanation** needed to interpret the feature selection and detector-related uncertainty sources. Any additional model performance or new contours must be labelled as results only after execution and validation.

---

## 4. Scientific and technical checks to retain in the final report

1. **Baseline units:** MicroBooNE's approximate baseline is **470 m = 0.47 km**, not 0.47 m. Use 0.47 km with the coefficient 1.27 and $E$ measured in GeV. One handwritten annotation appears to use “0.47 m”; this record adopts the physically consistent conversion given in the manual.
2. **Transition probabilities:** The observable probability is $|\langle\nu_\beta|\nu(t)\rangle|^2$, not the ordinary square of a complex amplitude. Sign conventions for individual phases do not change the final $\sin^2$ probability.
3. **Signal versus backgrounds:** Apply $P_{\mu\mu}(E_{\mathrm{true}})$ to the appropriate simulated $\nu_\mu$ signal weights; do not indiscriminately oscillate the cosmic, EXT, mis-ID or other backgrounds.
4. **Row versus event counts:** The Week 4 cutflow values are explicitly **weighted-row** metrics. If rows are not unique interactions, do not present them as independent event-level efficiency measurements.
5. **Selection optimisation:** The recorded cuts are physically motivated initial values, not an established global optimum. Numerical optimisation on the same evaluation sample can bias downstream inference.
6. **χ² interpretation:** Report bin edges, weights, treatment of empty bins, MC statistical/systematic variance, any correlations and whether the covariance changes with oscillation parameters. Avoid comparing χ² values from different variance prescriptions.
7. **Closure before inference:** A parameter-recovery test against injected oscillations is a numerical-validation step, not an experimental detection of oscillation.
8. **Degeneracies and confidence contours:** A best-fit point can be poorly identified if the amplitude approaches zero. Two-dimensional joint regions require the appropriate Δχ² levels and regularity checks.
9. **3+1 branches:** Quadratic inversion introduces $\pm$ solutions. Specify the chosen physically allowed/mixing branch rather than suppressing alternatives without explanation.
10. **Reproducibility:** For each numerical claim, link the figure/output and record dataset, software environment, notebook revision, random state, binning, thresholds and fitted parameter bounds.

## 5. Reproducibility record

| Item | Record / caveat |
| --- | --- |
| Main notebook | [`MainAnalysis_template.ipynb`](https://github.com/BouillieAnonymous/MicroBooNE_lab/blob/main/MainAnalysis_template.ipynb) |
| Additional chronological evidence | Student's prior MicroBooNE project conversations on **9 Oct, 27–28 Oct and 10 Nov 2026**; present-day clarification confirms Week 5 attendance and no Week 6 session |
| Repository branch | `main` |
| Week 7 analysis commit | [`9100966` (11 Nov 2026)](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/9100966ca0936684017d3ae31cae8215a11d9f52) |
| Sample classes | Oscillation analysis uses signal category 21 and backgrounds 4, 5, 7, 10, 31. The Week 8 benchmark uses background categories 4, 5, 7 and 31. |
| Main observations used | 18 supplied photographs, `IMG_4354.jpeg` through `IMG_4371.jpeg` |
| Saved quantitative snapshot | [`docs/week-04.md`](https://github.com/BouillieAnonymous/MicroBooNE_lab/blob/main/docs/week-04.md), dated 25 Oct 2026 |
| Input data | MicroBooNE real data; MC+EXT, event-display data and closure sample described in repository README; large data files not included in this notebook package |
| External reference | *A Convolutional Neural Network for Multiple Particle Identification in the MicroBooNE Liquid Argon Time Projection Chamber* (MicroBooNE Collaboration, 2021) |
| Week 8 environment | `xgboost==3.4.1` added to [`requirements.txt`](../requirements.txt). |
| Numerical evidence | Week 4 and Week 8 numerical results are from saved notebook outputs. Independent full-notebook re-execution remains open. |

### Selected 2026 Git log (chronological)

| Commit date (UTC) | Commit | Recorded change |
| --- | --- | --- |
| 29 Sep | [`79cb3a0`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/79cb3a0aa5247a4f972e26fb94e7d8b0abaf78b3) | Organise lab data setup |
| 29 Sep | [`02d3821`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/02d3821cd3200e63a3ce5014468a5ec5aa266bb6) | Add pinned CPU and GPU environments |
| 29 Sep | [`5b5efe1`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/5b5efe12e67a6fab1835d90181e69918e78494cc) | Upgrade environments to compatible releases |
| 29 Sep | [`b07a647`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/b07a647da95e536ea22b8162ea9304c5013b8911) | Set up project-local Python environment |
| 13 Oct | [`fc0a270`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/fc0a2702f35d0bb103e22845df9acafa141c86df) | Balanced training and energy-cut scans |
| 25 Oct | [`a3fb7e5`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/a3fb7e56695cb32fbfe698628a3f82ef07279ba5) | Week 4 selection, efficiency/purity and initial oscillation checks |
| 27 Oct | [`f62fff7`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/f62fff799ee41f2cf17b2e5bfef811507822756e) | Closure-test χ², parameter scans, contours and bounded fit |
| 11 Nov | [`9100966`](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/9100966ca0936684017d3ae31cae8215a11d9f52) | Week 7 oscillation-analysis update |

> The repository also contains historical commits preceding 2026, apparently associated with the original lab materials. Those commits are **not attributed to the student's 2026 experimental work**.

## 6. Sources and provenance

1. **Handwritten notebook:** 18 supplied photographs, covering oscillation theory, LArTPC detector and interactions, Exercises 1–14, Week 3 (13 October 2026) and Week 7 annotations. Undated introductory pages are treated as a Weeks 1–2 block and undated selection/fitting notes as a Weeks 4–5 block; no Week 6 work is inferred from page order.
2. **Laboratory instructions:** `MicroBooNE_Y3_Labbook.pdf`, especially §§4–5 (theory and detector), §§7–10 (events, variables and ML), §§11–14 (selection and oscillation analysis) and §15 (3+1 sterile-neutrino model).
3. **Contemporaneous project conversations:** 9 October (RF implementation stage), 27–28 October (Exercises 11–12, χ² scans, disconnected confidence regions and local minima) and 10 November (Exercise 14 disappearance-to-appearance conversion). The 17 November clarification establishes Week 5 attendance and Week 6 Reading Week. The 24 November clarification attributes the XGBoost benchmark to Week 8 and marks the start of Week 9.
4. **User's GitHub repository:** [MicroBooNE_lab](https://github.com/BouillieAnonymous/MicroBooNE_lab), including dated 2026 commit messages, filenames and the saved Week 4 progress note.
5. **Supporting literature:** `MicroBooNE_CNN_particle_identification_2021.pdf` (MicroBooNE Collaboration), for context on ML-based particle identification. This is **reference material**, not evidence of an implemented MPID reproduction.
