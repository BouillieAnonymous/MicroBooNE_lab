# MicroBooNE Laboratory Notebook — Weeks 1–10

**Review draft** · University of Manchester Third-Year Physics Laboratory

## Contents

The week-by-week timeline records when each stage of the analysis began and links to the later revisions that extended it.

| Section | Dates (2026) | What it covers |
| --- | --- | --- |
| [Week 1](#week-01) | 28 September–4 October | Project setup and the two-flavour transition and survival probabilities. |
| [Week 2](#week-02) | 5–11 October | Weak interactions, MicroBooNE wire planes, event displays and reconstructed variables. |
| [Week 3](#week-03) | 12–18 October | Data and simulation samples, exploratory distributions, Random Forest background classification and threshold scans. |
| [Week 4](#week-04) | 19–25 October | Weighted selection cuts, signal purity and efficiency, selected energy spectra and the first survival-weighting check. |
| [Week 5](#week-05) | 26 October–1 November | Closure on supplied oscillated data, the real-data fit, confidence contours and continuous minimisation. The [7 December revision](#week-05-december-revision) adds points below the original amplitude cut-off and includes zero disappearance. |
| [Week 6](#week-06) | 2–8 November | Reading Week. |
| [Week 7](#week-07) | 9–15 November | Updated oscillation contours and the $3+1$ conversion from disappearance to appearance. The [7 December revision](#week-07-december-revision) updates the plots and the LSND and MiniBooNE comparison using the expanded scan. |
| [Week 8](#week-08) | 16–22 November | Four-background Random Forest and XGBoost benchmark, including cross-entropy and focal loss. |
| [Week 9](#week-09) | 23–29 November | Focal-loss timing, six-category signal selection, matched-efficiency energy spectra and oscillation closure. |
| [Week 10](#week-10) | 30 November–6 December | Shared-bin real-data fits, expected disappearance sensitivity and the LSND and MiniBooNE appearance comparison. |

[Research Logic & Discussion Notes](#research-logic-and-discussion) brings the results across the ten weeks together.

- **Physics:** [Motivation](#research-motivation), [$3+1$ hypothesis test](#research-hypothesis-test), [comparison with LSND and MiniBooNE](#research-experiment-comparison) and [why the fit barely improves](#research-fit-improvement).
- **Simulation and selection:** [Monte Carlo accuracy](#research-monte-carlo), [why use machine learning](#research-why-machine-learning), [its effect on the oscillation results](#research-machine-learning-results) and [its limitations](#research-machine-learning-limitations).
- **Where the analysis stands:** [Future work](#research-future-work), [overall research logic](#research-logic-map) and [final assessment](#research-final-assessment).

The project studies muon-neutrino charged-current interactions and short-baseline disappearance with MicroBooNE data. The first half develops the detector interpretation, event cuts and oscillation fit. The second half tests whether machine-learning selections change the energy acceptance, real-data fit and expected sensitivity.

Dates attached to Git commits identify when work was saved. The Week 1–2 division is approximate because the early handwritten pages are undated. The figures come from saved notebook outputs unless a caption identifies a theoretical illustration or a plot reconstructed from recorded results. [Analysis notebook](../MainAnalysis_template.ipynb) · [Handwritten notes](MicroBooNE_Handwritten_Notes_Ordered.pdf) · [Detailed original record](MicroBooNE_Lab_Notebook.md)

<a name="week-01"></a>

## Week 1 — Project setup and two-flavour oscillations

**28 September–4 October 2026.** On 29 September I organised the data setup and added pinned CPU and GPU environments and a project-local Python setup. I began the two-flavour calculation in Exercise 1. [Environment setup commit](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/b07a647)

### Exercise 1 — Transition and survival probabilities

I start with the three active flavours $(\nu_e,\nu_\mu,\nu_\tau)$ and the three mass eigenstates $(\nu_1,\nu_2,\nu_3)$ linked by the PMNS matrix. Restricting the calculation to two flavours, I take $|\nu(0)\rangle=|\nu_\alpha\rangle$ and write the flavour rotation as
$$
\begin{pmatrix}|\nu_\alpha\rangle\\|\nu_\beta\rangle\end{pmatrix}
=\begin{pmatrix}\cos\theta&\sin\theta\\-\sin\theta&\cos\theta\end{pmatrix}
\begin{pmatrix}|\nu_1\rangle\\|\nu_2\rangle\end{pmatrix}.
$$
**Flavour mixing.** Write the two flavour states as orthonormal combinations of the two mass states,

$$
\begin{aligned}
|\nu_\alpha\rangle &= \cos\theta\,|\nu_1\rangle+\sin\theta\,|\nu_2\rangle,\\
|\nu_\beta\rangle &= -\sin\theta\,|\nu_1\rangle+\cos\theta\,|\nu_2\rangle.
\end{aligned}
$$

**Propagation.** Mass eigenstate $i$ acquires the phase $e^{i\phi_i}$, with $\phi_i=q_i\cdot x=E_i t-\mathbf p_i\cdot\mathbf x$. Along the propagation direction and in natural units, $E_i\gg m_i$ gives $v\simeq c$ and $t\simeq L$. Using $E_i^2-p_i^2=m_i^2$,

$$
\phi_i\simeq(E_i-p_i)L
=\frac{(E_i^2-p_i^2)L}{E_i+p_i}
=\frac{m_i^2L}{E_i+p_i}\simeq\frac{m_i^2L}{2E}.
$$

**Projection.** The propagated state and its overlap with the orthogonal flavour are

$$
\begin{aligned}
|\nu(L)\rangle
&=\cos\theta\, e^{i\phi_1}|\nu_1\rangle
 +\sin\theta\, e^{i\phi_2}|\nu_2\rangle,\\
\mathcal A_{\alpha\to\beta}
&=\langle\nu_\beta|\nu(L)\rangle
 =\sin\theta\cos\theta\,(e^{i\phi_2}-e^{i\phi_1}).
\end{aligned}
$$

The cross terms vanish because the mass states are orthogonal. Factoring out the mean phase gives

$$
e^{i\phi_2}-e^{i\phi_1}
=e^{i(\phi_2+\phi_1)/2}\,2i\sin\!\left(\frac{\phi_2-\phi_1}{2}\right).
$$

The mean phase has unit modulus and cancels in the probability.

**Probability.** Multiply the phase difference by its complex conjugate and use the half-angle identity,

$$
\begin{aligned}
|e^{i\phi_2}-e^{i\phi_1}|^2
&=(e^{i\phi_2}-e^{i\phi_1})(e^{-i\phi_2}-e^{-i\phi_1})\\
&=2-2\cos(\phi_2-\phi_1)
 =4\sin^2\!\left(\frac{\phi_2-\phi_1}{2}\right).
\end{aligned}
$$

With $\Delta m^2=m_2^2-m_1^2$ and $4\sin^2\theta\cos^2\theta=\sin^2(2\theta)$, this gives

$$
P_{\alpha\to\beta}=\sin^2(2\theta)\sin^2\!\left(\frac{\Delta m^2L}{4E}\right),
\qquad
P_{\alpha\to\alpha}=1-P_{\alpha\to\beta}.
$$

For the numerical phase, use $\hbar c\simeq1.97327\times10^{-7}\,\mathrm{eV\,m}$. Converting kilometres to metres and GeV to eV gives

$$
\frac{\Delta m^2 L}{4 E\hbar c}
\simeq
\frac{10^3}{4\times 10^9\times1.97327\times10^{-7}}\,
\frac{\Delta m^2[\mathrm{eV}^2]\,L[\mathrm{km}]}{E[\mathrm{GeV}]}
\simeq
1.27\,\frac{\Delta m^2[\mathrm{eV}^2]\,L[\mathrm{km}]}{E[\mathrm{GeV}]}.
$$

The amplitude fixes the maximum transition probability. At zero amplitude, the mass splitting has no effect on the survival probability.

The mixing angle $\theta$ sets the amplitude. The mass splitting $\Delta m^2$ sets the oscillation scale, and $L/E$ sets how far the phase advances. Increasing $|\Delta m^2|$ shortens the oscillation period in $L/E$.

![Two-flavour transition probability as a function of phase](week-01-08-figures/ex1-probability.png)

*Figure 1.1. Theoretical curves for three values of $\sin^2(2\theta)$, drawn from the derived probability for this draft.*

<a name="week-02"></a>

## Week 2 — Detector, event displays and analysis variables

**5–11 October 2026.** I reviewed how the liquid-argon time projection chamber records charge from secondary particles. A representative $\nu_\mu$ charged-current quasi-elastic interaction produces a muon and a proton. The three differently oriented wire planes provide complementary projections. Long, straight tracks can suggest a cosmic muon, while a candidate interaction vertex and associated tracks help characterise a neutrino event.

### Exercises 2–3 — Weak interactions and wire planes

The charged-current drawings show a neutrino converting into its corresponding charged lepton through exchange of a $W$ boson, with both electron and muon examples. The quasielastic example is $\nu_\mu+n\to\mu^-+p$. The generic diagram uses $X$ for the hadronic final state. The neutral-current drawings show $Z^0$ exchange, with an outgoing neutrino and either a generic hadronic state or the proton example.

![Handwritten sketch H2: Charged-current diagrams, including the muon and electron examples](handwritten-sketches/h02-charged-current.png)

*Sketch H2 · Charged-current diagrams, including the muon and electron examples (p. 5).*

![Handwritten sketch H3: Neutral-current diagrams, including the generic and proton examples](handwritten-sketches/h03-neutral-current.png)

*Sketch H3 · Neutral-current diagrams, including the generic and proton examples (p. 5).*

![Charged-current and neutral-current interaction diagrams from the slides](presentation-and-script-figures/ppt-weak-interactions.png)

*Presentation companion to H2 and H3. The three panels compare muon charged current, electron charged current and neutral current (slide 3).*

The chamber contains a large liquid-argon volume and three wire layers, labelled A, B and C in the sketch. Each layer has a different wire orientation. The complementary projections help reconstruct particle positions in three dimensions.

![Handwritten sketch H4: Chamber, stacked wire planes and individual A, B and C orientations](handwritten-sketches/h04-wire-planes.png)

*Sketch H4 · Chamber, stacked wire planes and individual A, B and C orientations (p. 6).*

![Liquid-argon drift and readout wire planes from the slides](presentation-and-script-figures/ppt-wire-planes.png)

*Presentation companion to H4. It shows the cathode, drift direction, three wire planes and their projected signals (slide 4).*

![Event-display output for the U wire plane](week-01-08-figures/event-u.png)

![Event-display output for the V wire plane](week-01-08-figures/event-v.png)

![Event-display output for the W wire plane](week-01-08-figures/event-w.png)

*Figure 2.1. Three wire-plane projections of the same event.* [Event-display notebook](../event_display.ipynb)

![Track and shower topologies from the slides](presentation-and-script-figures/ppt-event-topologies.png)

*Presentation illustration of muon charged-current, electron charged-current and neutral-current candidate topologies (slide 4).*

I recorded the reconstructed vertex, track length, distance to the vertex, track and particle-ID scores, topological score and energy. Category 21 is the $\nu_\mu$ CC signal. Categories 4, 5, 7, 10 and 31 denote cosmic misidentification, events outside the fiducial volume, beam-off EXT, $\nu_e$ CC and neutrino NC, respectively. The early notes describe category 21 as having a stronger concentration at high topological scores. Tracks near detector boundaries can be incomplete, motivating a fiducial-volume requirement. By 9 October I had reached the Random Forest stage.

### Exercises 4–5 — Data-frame key and early comparisons

I checked how each track is described in the data frame. Track length is stored in trk_len_v and distance to the reconstructed vertex in trk_distance_v. The category and topological score describe the sample and candidate interaction. The track-end fields trk_sce_end_x_v, trk_sce_end_y_v and trk_sce_end_z_v give the three coordinates after space-charge correction. The subevent field identifies the event associated with the track.

The fiducial sketch marks an inner region within the detector. A particle produced near the boundary may leave the detector, so only part of its track or energy is measured. Reconstruction errors can move an outside event into the selected region. The beam-off EXT sample measures cosmic activity, especially cosmic muons and the secondary particles they produce.

![Handwritten sketch H5: Detector volume and inner fiducial region](handwritten-sketches/h05-fiducial-volume.png)

*Sketch H5 · Detector volume and inner fiducial region (p. 8).*

I checked what the plots looked like after removing category 21, the most common category in the initial sample. In the topological-score versus reconstructed track-energy plot, category 21 was more concentrated on the high-score side than the other tracks. I also flagged **Bethe–Bloch** for follow-up.

<a name="week-03"></a>

## Week 3 — Exploratory distributions, Random Forest and threshold scans

**12–18 October 2026.** On 13 October I worked on balanced training and exploratory cuts. [13 October commit](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/fc0a270)

### Data sources and sample composition

The three tables were supplied in the University of Manchester lab data package. They share reconstructed variables such as track length, interaction vertex and reconstructed neutrino energy. [Course data README](https://github.com/jwaiton/uboone_lab_student_copy#data)

| File | Where the data came from | What it contains | How we use it |
|---|---|---|---|
| `data_flattened.pkl` | **One measured sample.** MicroBooNE detector records collected during beam spills at Fermilab. | **119,970 rows.** The sample contains neutrino candidates and backgrounds. All rows have `category = 0` and their physical identities are unknown. | Count selected rows in each reconstructed-energy bin to make the **observed spectrum**. |
| `MC_EXT_flattened.pkl` | **Two sources.** The Monte Carlo portion comes from simulation. The EXT portion was measured by the same MicroBooNE detector outside beam spills and consists mainly of cosmic-ray activity. | **555,624 rows across six categories.** The MC portion has five categories covering cosmic misidentification (4), events outside the fiducial volume (5), electron-neutrino charged-current interactions (10), muon-neutrino charged-current signal (21), and neutral-current interactions (31). The sixth category is measured beam-off EXT (7), with **135,438 rows**. | Use the labels to compare signal and background in Week 3. Later, sum `weight` in each energy bin to make the **predicted spectrum**. |
| `oscillated_data.pkl` | **One course-generated pseudo-data sample.** It reuses the rows from `MC_EXT_flattened.pkl` with a different set of supplied weights. | **555,624 rows with the same six categories.** The reconstructed values and category labels are carried over. | Use its weighted spectrum as the **target for the closure test** in Exercise 11. |

For the oscillation analysis, `true_E` from the simulated muon-neutrino signal is used to calculate the survival probability. The observed, predicted and pseudo-data spectra are all binned by reconstructed energy, `trk_energy_tot`, so they can be compared on the same energy axis.

### Exercise 5 — Visualising the samples

I compared reconstructed variables by category, then used a balanced visualisation sample so that the large categories would obscure fewer of the small-category patterns. Additional plots explored track length, track-like score and particle ID. Category overlap in these plots motivated comparing classifier errors class by class.

![Initial reconstructed-variable distributions](week-01-08-figures/ex5-variables.png)

![Background-only variable distributions](week-01-08-figures/ex5-backgrounds.png)

*Figure 3.1. Initial distributions for the analysis sample and the background-only comparison.*

![Category pair-plot preview](presentation-and-script-figures/workspace-category-plot.png)

*Workspace copy of the category pair-plot for the early exploratory comparison.*

![Variable distributions on a class-balanced visualisation sample](week-01-08-figures/ex5-balanced.png)

![Additional track and particle-identification distributions](week-01-08-figures/ex5-extra.png)

*Figure 3.2. Balanced display and additional track-variable views from Exercise 5. The balanced display aids comparison of shapes.*

### Exercises 6–7 — Classifying backgrounds and testing cuts

The four-background task used categories 4, 5, 7 and 31. I used the confusion matrix to see which backgrounds the forest confused and the feature-importance plot to see which inputs the model used. Gini impurity measures how mixed the labels are at a node. Highly specialised splits can overfit the training sample.

The decision-tree example uses a root split on $a>100$, followed by illustrative tests on $b$ and $c$. The Random Forest sketch sends the same input to numerous trees and combines their votes. It illustrates true/false decisions, while the exercise model assigns one of four background labels.

![Handwritten sketch H6: Decision tree with illustrative feature thresholds](handwritten-sketches/h06-decision-tree.png)

*Sketch H6 · Decision tree with illustrative feature thresholds (p. 10).*

![Handwritten sketch H7: Random Forest with several trees voting](handwritten-sketches/h07-random-forest.png)

*Sketch H7 · Random Forest with several trees voting (p. 10).*

![Random Forest ensemble voting schematic from the slides](presentation-and-script-figures/random-forest-diagram.png)

*Presentation companion to H6 and H7. The Random Forest diagram shows trees voting or averaging their outputs (slide 5).*

For a node with class fractions $p_k$, an independent draw differs from a label $k$ with probability $1-p_k$. Summing over the label of the first draw gives $G=\sum_k p_k(1-p_k)=1-\sum_k p_k^2$. A candidate split is evaluated by the decrease

$$
\Delta G=G_{\mathrm{parent}}
-\frac{n_{\mathrm{left}}G_{\mathrm{left}}+n_{\mathrm{right}}G_{\mathrm{right}}}
       {n_{\mathrm{left}}+n_{\mathrm{right}}}.
$$

![Random Forest confusion matrix](week-01-08-figures/ex6-confusion.png)

![Random Forest feature importance](week-01-08-figures/ex6-importance.png)

*Figure 3.3. Saved background classification and feature importance before the energy-cut diagnostic.*

![Slide version of the initial Random Forest confusion matrix](presentation-and-script-figures/ppt-rf-confusion.png)

*The Exercise 6 matrix shown in the presentation (slide 6). Its row-normalised entries differ from the 13 October notebook figure above, so each is retained with its own source.*

![Additional Random Forest feature-importance preview](presentation-and-script-figures/workspace-feature-importance.png)

*Feature-importance preview saved in the workspace. The historical notebook figures above provide the dated reference.*

I expected that deeper trees might improve accuracy. The test is whether any gain carries over to held-out data. For Exercise 7, I started by plotting the histograms, then looked for effective cuts, considered why each chosen feature mattered physically and flagged the confusion matrix for further interpretation.

In the saved Exercise 6 matrix, the cosmic row is spread across predicted classes, whereas the NC row is more concentrated on its diagonal. The cause of the class overlap remains a discussion point.

I retrained the diagnostic forest after an energy cut and scanned individual thresholds in physical units. For each feature I evaluated the two cut directions using weighted purity and efficiency. A threshold suggested by a single-variable scan still had to be checked in combination with the other cuts.

![Random Forest feature importance after the early energy cut](week-01-08-figures/ex7-early-importance.png)

![Independent threshold scans of purity and efficiency](week-01-08-figures/ex7-thresholds.png)

*Figure 3.4. Post-energy-cut Random Forest feature importance and independent threshold scans from the 13 October snapshot.*

<a name="week-04"></a>

## Week 4 — Weighted selection, energy spectrum and first oscillation check

**19–25 October 2026.** The 25 October snapshot records Exercises 7–10. [Week 4 progress snapshot](week-04.md) · [25 October commit](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/a3fb7e5)

### Exercise 7 — Selection cuts

I inspected 18 reconstructed variables with physical MC weights. I applied the same selection to MC+EXT and real data: reconstructed energy below 2 GeV, vertex coordinates within 20–235 cm in $x$, −100–100 cm in $y$ and 20–1000 cm in $z$, and topological score above 0.20. The selected samples contained 88,703 MC+EXT rows and 16,895 data rows.

![Full-range weighted reconstructed-energy distribution](week-01-08-figures/ex7-energy-full.png)

![Weighted reconstructed-energy distribution near the 2 GeV cut](week-01-08-figures/ex7-energy-zoom.png)

*Figure 4.1. Full-range and zoomed views of reconstructed energy used to inspect the high-energy tail.*

![Weighted input distributions after the energy cut, first panel](week-01-08-figures/ex7-inputs-1.png)

![Weighted input distributions after the energy cut, second panel](week-01-08-figures/ex7-inputs-2.png)

![Weighted input distributions after the energy cut, third panel](week-01-08-figures/ex7-inputs-3.png)

*Figure 4.2. The three saved panels of reconstructed-variable distributions used to examine the candidate cuts.*

![Energy before additional cuts](week-01-08-figures/ex7-before.png)

![Energy after vertex and topology cuts](week-01-08-figures/ex7-after.png)

*Figure 4.3. The energy-selected MC+EXT sample before and after vertex and topology cuts.*

An optional four-background forest trained after selection gave 56.7% saved test accuracy. Its row-based split could share events between partitions.

![Four-background Random Forest after Week 4 selections](week-01-08-figures/ex7-confusion.png)

*Figure 4.4. Optional post-selection background-classification diagnostic.*

### Exercise 8 — Purity and efficiency

The final weighted signal purity was **86.1%**. The weighted signal efficiency was **32.4%** relative to uncut MC and **72.4%** relative to the energy-selected MC. These denominators track how much signal was removed by the energy requirement and how much was removed by the following cuts. The metrics use weighted rows.

For each cut stage $j$, I summed the physical weights of selected category-21 rows to get $S_j$ and those of the selected backgrounds to get $B_j$. The cutflow follows from dividing the surviving yield by the relevant reference yield,

$$
\mathrm{purity}_j=\frac{S_j}{S_j+B_j},\qquad
\epsilon_j=\frac{S_j}{S_0}
           =\prod_{k=1}^j\frac{S_k}{S_{k-1}},\qquad
\mathrm{background\ rejection}_j=1-\frac{B_j}{B_{j-1}}.
$$

Signal loss in a single step is $1-S_j/S_{j-1}$. For efficiency relative to the energy-selected sample I use its signal yield as the denominator.

![Weighted signal purity and efficiency through the cuts](week-01-08-figures/ex8-cutflow.png)

*Figure 4.5. Weighted signal purity and cumulative signal efficiency through the cut sequence.*

### Exercises 9–10 — Measured spectra and initial survival weighting

I compared real data with weighted MC+EXT on common 0–2 GeV reconstructed-energy bins. The spectrum used MC counting variance from the sum of squared weights, a 15% systematic contribution and approximate Poisson data errors.

In reconstructed-energy bin $b$, the MC+EXT yield is $M_b=\sum_{i\in b}w_i$. Treating each entry's counting fluctuation as independent with unit Poisson variance contributes $w_i^2$ to the weighted variance. Adding the 15% term in quadrature for the displayed band gives

$$
\sigma_{M,b}=\sqrt{\sum_{i\in b}w_i^2+(0.15M_b)^2},
\qquad
\sigma_{D,b}\simeq\sqrt{D_b}.
$$

This is the displayed uncertainty model for Exercise 9. The fixed-denominator fit uses the prescription below.

![Weighted MC plus EXT and data energy spectra](week-01-08-figures/ex9-spectrum.png)

*Figure 4.6. Reconstructed-energy spectra after cuts with the Exercise 9 uncertainty treatment.*

I then applied the survival probability to the true-energy signal and plotted the resulting reconstructed spectrum. Using 19 bins and a fixed 15% MC uncertainty, the saved $\chi^2$ was **14.55** for no oscillation and **44.37** at the illustrative point $\Delta m^2=1\,\mathrm{eV}^2$, $\sin^2(2\theta)=0.5$. This single trial point increased $\chi^2$ and motivated a scan of the two parameters.

In the two-flavour model, a produced muon-flavour state $\nu_\mu$ propagates as two mass components and is projected onto a flavour at detection. Survival and appearance sum to one, $P_{\mu\mu}+P_{\mu\beta}=1$. I first calculate $P_{\mu\mu}(E_i)$, then multiply each signal weight by it, $w_i'=w_iP_{\mu\mu}(E_i)$.

![Handwritten sketch H9: Flavour production, two propagating mass components and detection](handwritten-sketches/h09-oscillation-propagation.png)

*Sketch H9 · Flavour production, two propagating mass components and detection (p. 13).*

For a mass splitting $d=\Delta m^2$ and amplitude $A=\sin^2(2\theta)$, each selected signal row loses weight $Aw_i\sin^2(1.27dL/E_i^{\mathrm{true}})$. The analysis uses $L=0.47\,\mathrm{km}$. Summing the lost weights in the bin determined by **reconstructed** energy gives

$$
Q_b(d)=\sum_{i\in b,\ \mathrm{category}=21}
w_i\sin^2(1.27dL/E_i^{\mathrm{true}}),
\qquad M_b(A,d)=M_b^0-AQ_b(d).
$$

Here $M_b^0$ includes the unchanged backgrounds. For the initial comparison $\sigma_b=0.15M_b^0$ is held fixed on the bins used in the calculation, and the objective is

$$
\chi^2(A,d)=\sum_b\frac{[D_b-M_b(A,d)]^2}{\sigma_b^2}.
$$

![Reconstructed-energy spectra before and after illustrative oscillation weighting](week-01-08-figures/ex10-spectrum.png)

*Figure 4.7. Illustrative signal-only reweighting at the stated oscillation parameters.*

![Saved script preview of the Exercise 10 spectrum](presentation-and-script-figures/script-ex10-spectrum.png)

*Workspace Exercise 10 preview of the reconstructed-energy comparison at the illustrative oscillation point.*

<a name="week-05"></a>

## Week 5 — Closure sample, real data and confidence contours

**26 October–1 November 2026.** I attended the Week 5 lab and worked through Exercises 11–12. The 27 October commit contains separate parameter grids for the supplied closure sample and real data, plus bounded minimisation code. [27 October commit](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/f62fff7)

### Exercise 11 — Scan against the supplied oscillated sample

I compared the prediction, reweighted at each point in $(\Delta m^2,\sin^2(2\theta))$, with the supplied oscillated sample. The saved grid minimum was $\chi^2=1.313$ at approximately $29.42\,\mathrm{eV}^2$ and amplitude 0.651. The input parameters of the supplied sample were unspecified, so this is the best grid point for that target under the Week 5 setup.

I fit the mass splitting and mixing amplitude by comparing the reweighted yield with the target in each energy bin. Each squared residual is divided by the squared bin uncertainty. At zero mass splitting or zero amplitude, $P_{\mu\mu}=1$ and the yield returns to its unoscillated value. At a single energy, this also holds whenever the phase is an integer multiple of $\pi$.

![Handwritten sketch H10: Exercise 11 curve, threshold and axis marks](handwritten-sketches/h10-exercise-11-curve.png)

*Sketch H10 · Exercise 11 curve, threshold and axis marks (p. 14).*

![Closure chi-squared scan using the supplied oscillated sample](week-01-08-figures/ex11-closure-labelled.png)

*Figure 5.1. Direct grid scan of the supplied oscillated sample. The colours show $\chi^2$ at the sampled parameter pairs, the star marks the lowest point on that grid, and the lines show the nominal 1σ, 2σ and 3σ contours. Week 9 adds a deterministic check with specified injection parameters.*

![Closure-scan diagnostic marking candidate grid minima](presentation-and-script-figures/script-closure-minima-labelled.png)

*Closure diagnostic for the multi-start search. The gold star marks the lowest point on this diagnostic grid, and the red circles mark other candidate local minima. The figures come from separate saved scans and have different grid minima and colour scales. The dated scan in Figure 5.1 gives the numerical grid minimum quoted above.*

A coarse grid can miss the bottom of a narrow minimum between sampled points. For the multi-start fit, I used several of the marked grid minima as starting points for separate continuous searches with `L-BFGS-B`. I then compared the converged $\chi^2$ values and took the lowest as the best estimate found within the scan bounds. This lets a candidate that looks slightly worse on the grid give a better fit after refinement.

### Exercise 12 — Real-data scan

The saved real-data grid minimum was $\chi^2=14.553$ at the lower grid corner, $\Delta m^2=0.0001\,\mathrm{eV}^2$ and amplitude 0.1. I explored the possibility of disconnected low-$\chi^2$ regions and used nominal two-parameter contour increments of approximately 2.30, 6.18 and 11.83 for the plotted 1σ, 2σ and 3σ levels. A boundary solution and the disappearance of mass-splitting dependence as the amplitude tends to zero limit interpretation of the grid minimum.

For the closure scan the target $D_b$ is the binned yield of the supplied oscillated sample. For the real-data scan it is the selected data count. At each grid point the same prescription gives $\chi^2(A,d)$, and the contour surface is $\Delta\chi^2(A,d)=\chi^2(A,d)-\chi^2_{\min}$. If the usual two-parameter chi-squared approximation applies, its cumulative distribution is $1-e^{-q/2}$, so a nominal enclosed probability $p$ gives $q=-2\ln(1-p)$. Taking $p=0.6827,\ 0.9545,\ 0.9973$ yields the three displayed increments.

![Original real-data chi-squared scan and contours](week-01-08-figures/ex12-real-data-labelled.png)

*Figure 5.2. Saved 27 October real-data grid. The scan started at $A=0.1$, and the lowest sampled point was on that boundary.*

<a name="week-05-december-revision"></a>

#### 7 December revision — Extending the real-data amplitude grid

I first applied the multi-start search to the original grid. It found five candidate minima. Start 2 led to $\chi^2=43.2993$ at $\Delta m^2=4.3963\,\mathrm{eV}^2$ and $A=0.0356$. The optimiser reached this point because it could search below the grid's lower bound of $A=0.1$.

![Exercise 12 multi-start diagnostic on the original amplitude grid](week-01-08-figures/ex12-real-data-multistart.png)

*Figure 5.3. Original-grid multi-start diagnostic. The grey strip marks amplitudes below $0.1$, where the continuous fit could search. The blue diamond marks the best refined point.*

I then calculated the beam-on $\chi^2$ throughout that strip, in steps of 0.001 below $A=0.1$. I retained the original grid points and included $A=0$ as the no-disappearance reference. The expanded grid's lowest point was $\chi^2=43.3225$ at $\Delta m^2=4.6004\,\mathrm{eV}^2$ and $A=0.036$. All five starts on the expanded grid converged. The best refined fit was $\chi^2=43.2993$ at $\Delta m^2=4.3925\,\mathrm{eV}^2$ and $A=0.0356$. The improvement over zero disappearance remained $\Delta\chi^2=0.6355$ under the fixed 15% uncertainty model. [Saved scan and fit tables](../MainAnalysis_template.ipynb)

![Exercise 12 real-data chi-squared scan from amplitude zero to one](week-01-08-figures/ex12-extended-grid.png)

*Figure 5.4. Expanded real-data grid. The dashed line marks the previous lower bound at $A=0.1$. The gold star marks the lowest sampled point.*

![Exercise 12 candidate minima and refined fit on the expanded amplitude grid](week-01-08-figures/ex12-extended-multistart.png)

*Figure 5.5. Multi-start diagnostic on the expanded grid. The numbers match the starting points in this fit's table. The inset separates the lowest sampled point (gold star) and the best refined fit (blue diamond).*

The labels rank the candidates by $\chi^2$ within each grid. The region near $\Delta m^2=4.60\,\mathrm{eV}^2$ moved from start 2 to start 1 once the grid sampled it at $A=0.036$. Start 5 remained at the upper mass-splitting boundary, $\Delta m^2=50\,\mathrm{eV}^2$. Its starting amplitude moved from 0.1 to 0.001, and both refinements reached zero disappearance.

### Grid search and continuous minimisation

The grid scan evaluates $\chi^2$ at fixed pairs of mass-squared splitting $\Delta m^2$ and disappearance amplitude $A=\sin^2(2\theta)$. Continuous minimisation evaluates the same weighted MC+EXT prediction at parameter values between the grid points. The searches use the scanned mass-splitting range and allow $0\le A\le1$.

- **Single starting point for the beam-on fit.** Find the lowest $\chi^2$ on the real-data grid with `argmin`. Start `L-BFGS-B` at that parameter pair and vary both parameters continuously to refine the fit to `data_flattened.pkl`.
- **Multiple starting points for the closure fit.** Compare each point with its neighbours in a $3\times3$ grid window. A point with $\chi^2$ no higher than its neighbours is a candidate local minimum. Sort the candidates by their grid $\chi^2$, run `L-BFGS-B` independently from up to ten of the lowest candidates, and keep the converged fit with the lowest $\chi^2$ against the spectrum from `oscillated_data.pkl`.

A coarse grid can sample a narrow minimum off-centre, giving it a higher sampled $\chi^2$ than a broader minimum. Refining several candidates reduces dependence on the initial grid point. The best fit is the lowest value found from those starts, and a result on a parameter boundary needs separate interpretation.

In the later Week 10 fit, the best amplitude was found at each mass splitting to form a one-dimensional $\chi^2$ profile. Each resolved interior minimum was then refined between its immediate left and right grid neighbours. The fit compared those refinements with the best grid point and both endpoints. [Analysis notebook](../MainAnalysis_template.ipynb)

<a name="week-06"></a>

## Week 6 — Reading Week

**2–8 November 2026.** No laboratory session took place during Reading Week.

<a name="week-07"></a>

## Week 7 — Updated oscillation plots and the 3+1 interpretation

**9–15 November 2026.** I revisited the real-data contours and worked through Exercises 13–14 using one additional mass eigenstate. The update was saved on 11 November. [11 November commit](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/9100966)

![Week 7 updated real-data confidence contours](week-01-08-figures/ex12-updated-contours.png)

![Week 7 plot locating minima in the real-data scan](week-01-08-figures/ex12-updated-minimum-labelled.png)

*Figure 7.1. Updated contours and minimum display saved in the Week 7 notebook.*

### Exercises 13–14 — Translating disappearance to appearance

I extend the flavour basis by a hypothetical sterile state $\nu_s$ and the mass basis by a fourth eigenstate $\nu_4$. The sterile flavour has no direct Standard Model weak interaction in the detector. In the flavour-ket convention used here, the four-state mixing relation is
$$
\begin{pmatrix}|\nu_e\rangle\\|\nu_\mu\rangle\\|\nu_\tau\rangle\\|\nu_s\rangle\end{pmatrix}
=
\begin{pmatrix}
U_{e1}^{*}&U_{e2}^{*}&U_{e3}^{*}&U_{e4}^{*}\\
U_{\mu1}^{*}&U_{\mu2}^{*}&U_{\mu3}^{*}&U_{\mu4}^{*}\\
U_{\tau1}^{*}&U_{\tau2}^{*}&U_{\tau3}^{*}&U_{\tau4}^{*}\\
U_{s1}^{*}&U_{s2}^{*}&U_{s3}^{*}&U_{s4}^{*}
\end{pmatrix}
\begin{pmatrix}|\nu_1\rangle\\|\nu_2\rangle\\|\nu_3\rangle\\|\nu_4\rangle\end{pmatrix}.
$$
![Short-baseline 3+1 mass-eigenstate diagram](presentation-and-script-figures/ppt-mass-eigenstates.png)

*The 3+1 mass spectrum illustrates the separation between the fourth mass state and the lighter states (slide 9).*

**Exercise 13.** Extend the mixing matrix to four flavours. With the convention $|\nu_\alpha\rangle=\sum_i U_{\alpha i}^{*}|\nu_i\rangle$, the propagation amplitude is $\sum_i U_{\beta i}U_{\alpha i}^{*}e^{-im_i^2L/(2E)}$. At short baseline, take the phases of states 1–3 to be equal and remove that common phase. Unitarity then gives

$$
\begin{aligned}
\mathcal A_{\alpha\to\beta}
&\simeq \sum_{i=1}^{3}U_{\beta i}U_{\alpha i}^{*}
   +U_{\beta4}U_{\alpha4}^{*}e^{-2i\Phi_{41}}\\
&=\delta_{\alpha\beta}
 +U_{\beta4}U_{\alpha4}^{*}(e^{-2i\Phi_{41}}-1),
\qquad
\Phi_{41}=\frac{\Delta m_{41}^{2}L}{4E}.
\end{aligned}
$$

In laboratory units, $\Phi_{41}=1.27\,\Delta m_{41}^2 L/E$ with $\Delta m_{41}^2$ in $\mathrm{eV}^2$, $L$ in km and $E$ in GeV. Let $x_\alpha=|U_{\alpha4}|^2$. Squaring the amplitude gives the first form of Eq. (12) in the lab manual,

$$
P_{\alpha\beta}
=\delta_{\alpha\beta}
-4(\delta_{\alpha\beta}-x_\alpha)x_\beta\sin^2\Phi_{41}.
$$

The Kronecker delta $\delta_{\alpha\beta}$ is one when the initial and final flavours are the same and zero otherwise. I substitute the flavours channel by channel in the order of the [handwritten derivation (pp. 15–17)](MicroBooNE_Handwritten_Notes_Ordered.pdf#page=15).

**(i) Muon-neutrino disappearance, $\nu_\mu\to\nu_\mu$.** Set $\alpha=\beta=\mu$, so $\delta_{\mu\mu}=1$ and both mixing factors are $x_\mu$.

$$
\begin{aligned}
P_{\mu\mu}
&=1-4(1-x_\mu)x_\mu\sin^2\Phi_{41}\\
&=1-A_{\mu\mu}\sin^2\Phi_{41}.
\end{aligned}
$$

Reading off the coefficient and substituting $x_\mu=\sin^2\theta_{24}\cos^2\theta_{14}$ gives

$$
\begin{aligned}
A_{\mu\mu}=\sin^2(2\theta_{\mu\mu})
&=4(1-x_\mu)x_\mu\\
&=4\left(1-\sin^2\theta_{24}\cos^2\theta_{14}\right)
  \sin^2\theta_{24}\cos^2\theta_{14}.
\end{aligned}
$$

**(ii) Electron-neutrino disappearance, $\nu_e\to\nu_e$.** Set $\alpha=\beta=e$, so $\delta_{ee}=1$. This gives

$$
\begin{aligned}
P_{ee}
&=1-4(1-x_e)x_e\sin^2\Phi_{41}\\
&=1-A_{ee}\sin^2\Phi_{41}.
\end{aligned}
$$

With $x_e=\sin^2\theta_{14}$, the complement is $1-x_e=\cos^2\theta_{14}$. The double-angle identity then gives

$$
\begin{aligned}
A_{ee}=\sin^2(2\theta_{ee})
&=4(1-x_e)x_e\\
&=4\cos^2\theta_{14}\sin^2\theta_{14}
=\sin^2(2\theta_{14}).
\end{aligned}
$$

**(iii) Electron-neutrino appearance, $\nu_\mu\to\nu_e$.** Set $\alpha=\mu$ and $\beta=e$. Now $\delta_{\mu e}=0$, so the two minus signs in the mixing term give a positive probability.

$$
\begin{aligned}
P_{\mu e}
&=0-4(0-x_\mu)x_e\sin^2\Phi_{41}\\
&=4x_\mu x_e\sin^2\Phi_{41}
=A_{\mu e}\sin^2\Phi_{41}.
\end{aligned}
$$

Substituting both mixing factors and using the same double-angle identity gives

$$
\begin{aligned}
A_{\mu e}=\sin^2(2\theta_{\mu e})
&=4x_\mu x_e\\
&=4\sin^2\theta_{24}\cos^2\theta_{14}\sin^2\theta_{14}\\
&=\sin^2\theta_{24}\sin^2(2\theta_{14}).
\end{aligned}
$$

**Exercise 14.** To express the appearance amplitude in terms of the two disappearance amplitudes, rearrange $A_{\alpha\alpha}=4x_\alpha(1-x_\alpha)$,

$$
x_\alpha^2-x_\alpha+\frac{A_{\alpha\alpha}}{4}=0,
\qquad
x_\alpha=\frac{1\pm\sqrt{1-A_{\alpha\alpha}}}{2}.
$$

Substitute the two roots back into the electron and muon disappearance amplitudes as an algebra check. Define $s_\alpha=\sqrt{1-A_{\alpha\alpha}}$. Both signs reproduce the amplitude,
$$
4x_\alpha(1-x_\alpha)
=(1\pm s_\alpha)(1\mp s_\alpha)
=1-s_\alpha^2=A_{\alpha\alpha}.
$$
The appearance product retains the sign choice for each flavour. For the comparison I fix $\sin^2(2\theta_{14})=A_{ee}=0.24$.

The small-mixing branch uses both minus signs. Substituting the two roots gives

$$
\begin{aligned}
A_{\mu e}
&=(1-\sqrt{1-A_{\mu\mu}})(1-\sqrt{1-A_{ee}}),\\
A_{ee}=0.24
&\quad\Longrightarrow\quad
x_e\simeq0.06411,\qquad
A_{\mu e}\simeq0.12822(1-\sqrt{1-A_{\mu\mu}}).
\end{aligned}
$$

The conversion preserves $\Delta m_{41}^2$ and the scan statistic at each mapped point. The upper appearance amplitude on this branch for the adopted $A_{ee}$ is approximately 0.12822.

![Week 7 appearance-plane comparison with supplied LSND and MiniBooNE points](week-01-08-figures/ex14-overlay.png)

*Figure 7.2. Early Exercise 14 overlay saved on 11 November. The comparison depends on the fixed electron mixing, the scan domain and the nominal threshold. Week 10 repeats the comparison with the three frozen selections.*

<a name="week-07-december-revision"></a>

#### 7 December revision — Extending the Week 7 plots

I repeated the Week 7 displays with the expanded Exercise 12 real-data grid. Both disappearance plots now show the calculated region from $A_{\mu\mu}=0$ to $0.1$. I kept the original nominal 90%, 95% and 99% joint contours. Figure 7.3 uses the lowest sampled grid point ($\chi^2=43.3225$) as the reference. Figure 7.4 uses the best continuous fit ($\chi^2=43.2993$) and shows the candidate minima. These are the same real-data fits recorded in the Week 5 revision, displayed using the Week 7 contour method.

The nominal 90%, 95% and 99% contours use $\Delta\chi^2$ thresholds of 4.61, 5.99 and 9.21, respectively. These are the $m=2$ values in [PDG 2020, Table 40.2 (p. 637)](../references/PDG_Review_of_Particle_Physics_2020.pdf), because the contours jointly constrain $A_{\mu\mu}$ and $\Delta m^2$. The notebook computes the same thresholds with `chi2.ppf([0.90, 0.95, 0.99], df=2)`.

![Week 7 revised confidence contours on the expanded disappearance grid](week-01-08-figures/week7-expanded-confidence-contours.png)

*Figure 7.3. Revised real-data confidence contours, measured from the expanded grid minimum. The dashed line marks the former lower bound at $A_{\mu\mu}=0.1$.*

![Week 7 revised confidence contours with candidate minima and the refined fit](week-01-08-figures/week7-expanded-minimum.png)

*Figure 7.4. Revised contours referenced to the continuous minimum. Candidate numbers match the Week 5 revision table. The inset separates the lowest grid point (gold star) and best refined fit (blue diamond).*

I also applied the Exercise 14 small-mixing conversion to the expanded grid at the same fixed $A_{ee}=0.24$. The positive-amplitude rows map onto the logarithmic appearance axis. The no-disappearance row remains visible in Figures 7.3 and 7.4. The expanded overlay covers 1384 supplied LSND points and 382 supplied MiniBooNE points. Of those, 1325 LSND points and 382 MiniBooNE points lie within the nominal 95% contour. These counts describe the supplied point sets under the fixed-mixing assumption and the nominal threshold. [Executed Week 7 revision](../MainAnalysis_template.ipynb)

![Exercise 14 revised appearance-plane overlay with LSND and MiniBooNE points](week-01-08-figures/week7-expanded-appearance-overlay.png)

*Figure 7.5. Revised appearance-plane overlay. The dashed line marks the mapped lower edge of the original disappearance grid, and the diamond marks the mapped best fit.*

<a name="week-08"></a>

## Week 8 — Four-background XGBoost benchmark

**16–22 November 2026.** The Week 8 benchmark was saved on 24 November, when Week 9 began. [24 November commit](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/66d960f)

### A1 — Random Forest versus XGBoost

![Sequential tree boosting schematic from the slides](presentation-and-script-figures/xgboost-diagram.png)

*XGBoost presentation schematic (slide 5). It illustrates trees added sequentially and combined into a final prediction. The Random Forest voting diagram appears beside H7 in Week 3.*

I used 319,216 uncut rows in categories 4, 5, 7 and 31, with 16 reconstructed features and the natural class proportions. Training, validation and test partitions contained 228,010, 45,603 and 45,603 rows. Grouping by the feature fingerprint kept identical feature rows in the same partition. The flattened input lacked a reliable physical event key.

Using equal row weights, the Random Forest gave **64.85% accuracy** and **51.53% macro F1**. The saved XGBoost cross-entropy baseline reached **72.35% accuracy** and **64.78% macro F1**. Cosmic misidentification recall increased from **0.11%** to **19.00%**, while beam-off EXT recall fell from **90.05%** to **85.38%**.

![Random Forest and XGBoost confusion matrices](week-01-08-figures/a1-confusion.png)

*Figure 8.1. Held-out confusion matrices for the four-background benchmark.*

![Random Forest and XGBoost feature importance](week-01-08-figures/a1-importance.png)

*Figure 8.2. Feature importance reported by the two fitted models.*

### A2 — Focal loss versus cross-entropy

I kept the A1 features and split, and fitted XGBoost with focal loss at $\gamma=2$. Both boosted models used histogram trees, a maximum depth of 8, a learning rate of 0.05 and early stopping on validation log-loss.

| XGBoost objective | Test accuracy | Balanced accuracy | Macro F1 | Best boosting round |
| --- | ---: | ---: | ---: | ---: |
| Cross-entropy | 72.35% | 65.05% | 64.78% | 1,582 |
| Focal loss | 72.36% | 65.48% | 66.08% | 2,943 |

Focal loss increased cosmic misidentification recall from 19.00% to 25.64%, with lower recall for EXT and NC. Its higher boosting round and CPU callback motivated the separate runtime measurements in Week 9. This benchmark used background categories only, so the effect on $\nu_\mu$ CC selection remained to be measured.

Let $z_j$ be the class margins, $p_j=e^{z_j}/\sum_k e^{z_k}$, and $p_t$ the probability of the true class. Cross-entropy is $-\ln p_t$. Focal loss multiplies it by $(1-p_t)^\gamma$. Differentiating the product and then the softmax gives

$$
\begin{aligned}
\mathcal L_{\mathrm{focal}}&=-(1-p_t)^\gamma\ln p_t,\\
\frac{\partial\mathcal L_{\mathrm{focal}}}{\partial p_t}
&=\gamma(1-p_t)^{\gamma-1}\ln p_t-\frac{(1-p_t)^\gamma}{p_t},\\
\frac{\partial p_t}{\partial z_j}&=p_t(\delta_{jt}-p_j),\\
\frac{\partial\mathcal L_{\mathrm{focal}}}{\partial z_j}
&=K(p_j-\delta_{jt}),\quad
K=(1-p_t)^\gamma\!\left[1-\frac{\gamma p_t\ln p_t}{1-p_t}\right].
\end{aligned}
$$

At $\gamma=0$, $K=1$ and the gradient reduces to the cross-entropy gradient. The notebook supplies XGBoost with the exact gradient and the positive diagonal approximation $\max(2Kp_j(1-p_j),10^{-6})$ for curvature.

![Cross-entropy and focal-loss background confusion matrices](week-01-08-figures/a2-confusion.png)

*Figure 8.3. Held-out comparison of the two XGBoost objectives for the four background categories.*

<a name="week-09"></a>

## Week 9 — XGBoost timing, signal selection and closure

**23–29 November 2026.** The Week 8 benchmark was saved on 24 November and the Week 9 signal-selection study on 28 November. [24 November commit](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/66d960f) · [28 November commit](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/b26da57)

### Focal-loss timing on the four-class benchmark

On the RTX 5060 Laptop GPU, the original cross-entropy fit took 43.79 s and the original focal-loss fit took 270.82 s. Both used the same four-class split, with 228,010 training rows and 45,603 validation rows. I optimised the CPU focal-loss callback by using contiguous class arrays for the softmax reductions and writing the true-class gradient directly. Tree training still ran on the GPU.

The second focal-loss fit took 198.56 s, a 27% reduction in wall time across these two runs. The callback produced identical gradients and Hessians on the saved model's training margins. Validation selected the same boosting round, 2,943, and held-out accuracy, balanced accuracy and macro F1 matched to the reported precision (72.36%, 65.48% and 66.08%).

![Full focal-loss fit time before and after callback optimisation](week-09-10-figures/a2-runtime.png)

*Figure 9.1. Two full focal-loss fit timings on the same four-class split. Replotted from the saved timings.*

### A3 — Six-category muon-neutrino selection

I trained cross-entropy and focal-loss XGBoost models on the same six-category grouped split and 16 reconstructed features. The held-out sample contained 79,375 rows, including 33,454 category-21 muon-neutrino CC rows. For this check, I selected rows whose predicted category was 21 and calculated unweighted row-level metrics.

Both models recalled about 90% of signal rows at about 80% purity. Focal loss selected 164 fewer background rows and 31 fewer true signal rows. This included 66 fewer category-4 cosmic rows and 83 fewer beam-off EXT rows. The six-category focal-loss fit took 786 s, compared with 100 s for cross-entropy.

![Held-out signal recall, purity and cosmic selection rates](week-09-10-figures/a3-classification.png)

*Figure 9.2. The signal metrics and cosmic-background selection rates use the default predicted-category rule. Replotted from the A3 output table.*

### A4 — Matched-efficiency selection and energy spectra

Within the 0–2 GeV reconstructed-energy window, I replaced the fiducial and topological cuts with thresholds on the category-21 score. I fixed the thresholds on validation data to match the original cuts' 32.42% inclusive weighted signal efficiency. The frozen thresholds were approximately 0.8457 for cross-entropy and 0.7961 for focal loss.

| Held-out MC+EXT result | Original cuts | Cross-entropy | Focal loss |
| --- | ---: | ---: | ---: |
| Weighted signal efficiency | 32.13% | 32.08% | 32.29% |
| Weighted signal purity | 85.85% | 93.39% | 93.58% |
| Residual background weight | 319.72 | 137.07 | 133.61 |

The classifiers retained similar total signal weight and less than half the original background weight. The gain in purity came with a change in the true-energy acceptance. Below 0.4 GeV, signal efficiency fell from 27.68% with the original cuts to 3.21% with cross-entropy and 10.09% with focal loss. This motivated testing how the change in acceptance affected the reconstructed-energy fits.

For each classifier, a candidate threshold $t$ keeps validation rows in the energy window with score $s_i\ge t$. Among thresholds at distinct scores and the empty selection, I chose the one whose selected signal weight was closest to that of the original cuts,

$$
t_*=\arg\min_{t}\left|
\sum_{i\in\mathrm{validation\ signal}}
w_i\,\mathbf{1}_{0\le E_{i,\mathrm{reco}}<2\,\mathrm{GeV}}\,
\mathbf{1}_{s_i\ge t}-S_{\mathrm{cuts,val}}
\right|.
$$

Dividing the selected yield by the total validation signal weight gives the corresponding inclusive efficiency. On held-out MC+EXT the same efficiency ratio can be computed within each true-energy interval by restricting both sums to that interval.

![Weighted signal efficiency overall and in the two lowest true-energy intervals](week-09-10-figures/a4-efficiency.png)

*Figure 9.3. Overall weighted signal efficiency and efficiency in the two lowest true-energy intervals. Replotted from the saved A4 results.*

![Reconstructed-energy spectra after each frozen selection](week-09-10-figures/a4-spectra.png)

*Figure 9.4. Selected reconstructed-energy spectra in real data and held-out MC+EXT scaled by category. Data error bars show counting statistics.*

![Classifier scores and reconstructed energies below the frozen thresholds](week-09-10-figures/a4-rejected.png)

*Figure 9.5. Classifier-score distributions and reconstructed-energy spectra below the frozen thresholds. The rejected regions still contained predicted signal shares of 42.62% for cross-entropy and 42.11% for focal loss.*

### A4 — Oscillation closure

I applied a deterministic oscillation weight to the held-out signal at $\Delta m^2=1\,\mathrm{eV}^2$ and $\sin^2(2\theta)=0.5$. All three selections recovered the injected point to the saved precision. With the supplied oscillated weights, the best-fit mass splittings for the original, cross-entropy and focal-loss selections were 11.07, 11.10 and 10.99 $\mathrm{eV}^2$, with amplitudes near 0.631, 0.594 and 0.594.

For a fixed mass splitting define $r_b=(M_b^0-D_b)/\sigma_b$ and $q_b=Q_b(d)/\sigma_b$ on the active bins. Then $\chi^2(A,d)=\sum_b(r_b-Aq_b)^2$. Setting the derivative in $A$ to zero gives $\sum_b q_b(r_b-Aq_b)=0$. The fitted amplitude at each splitting is therefore

$$
\hat A(d)=\min\!\left(1,\max\!\left(0,\frac{\sum_b r_b q_b}{\sum_b q_b^2}\right)\right).
$$

If the denominator vanishes, the prediction is independent of amplitude and zero is a valid choice. Substituting $\hat A(d)$ profiles the objective in mass splitting. For deterministic pseudo-data $D_b=M_b^0-A_{\mathrm{inj}}Q_b(d_{\mathrm{inj}})$, so $r_b=A_{\mathrm{inj}}q_b$ at the injected splitting and the residual vanishes there.

![Known-injection and supplied-weight closure fit points](week-09-10-figures/a4-closure.png)

*Figure 9.6. The three known-injection fits coincide at the star. The other markers show the fits to the supplied oscillated weights, with amplitudes rounded as in the saved Week 9 record.*

The known-injection check tested the reweighting and fit on reused held-out rows. The supplied oscillated file also reweighted existing event records, and its input parameters were unspecified. The spread of those fits records selection dependence for that sample.

<a name="week-10"></a>

## Week 10 — Real-data fits and oscillation sensitivity

**30 November–6 December 2026.** The initial comparison was saved on 1 December. The shared-bin analysis and appearance comparison were saved on 5 December. [1 December commit](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/ff8ace9) · [5 December commit](https://github.com/BouillieAnonymous/MicroBooNE_lab/commit/0c2cb8a)

### A5 — Real-data oscillation fits

I applied the three frozen selections to real data and to predictions from the same held-out MC+EXT split, using category exposure scales. The oscillation weight acted on the true category-21 MC signal. The initial scans used the populated bins of each selection and sampled amplitudes from 0.1 upwards. To compare fits over the same energy range and resolve the low-amplitude region, I adopted the 34 reconstructed-energy bins with positive unoscillated predictions in all three selections, sampled amplitudes down to zero and refined the minima over the continuous scan domain. The objective used the fixed 15% bin uncertainty from the exercise.

| Selection | Selected data rows | Minimum $\chi^2$ | Best amplitude | Improvement over no oscillation |
| --- | ---: | ---: | ---: | ---: |
| Original cuts | 16,895 | 46.23 | 0.01601 | 0.12942 |
| Cross-entropy | 15,323 | 294.49 | 0 | 0 |
| Focal loss | 15,397 | 44.44 | 0 | 0 |

The original cuts had a shallow minimum at $\Delta m^2=4.30\,\mathrm{eV}^2$. For both classifier selections the minimum occurred at zero amplitude, where the mass splitting is unconstrained. Cross-entropy gave the largest data–prediction discrepancy under the adopted uncertainty model. The real-data samples overlap, and the fitted minima describe the spectra under their respective selections.

![Real-data scan heatmaps for the three selections](week-09-10-figures/a5-heatmaps.png)

*Figure 10.1. Real-data scan surfaces relative to the continuous minimum for each selection.*

![Reconstructed-energy spectra with excluded bins shaded](week-09-10-figures/a5-spectra.png)

*Figure 10.2. Real-data spectra and unoscillated MC+EXT predictions for the A5 selections. Shading marks bins excluded by the common mask.*

### A5 — Expected disappearance sensitivity

I used each selection's unoscillated MC+EXT prediction as pseudo-data and applied the same nominal two-parameter threshold. At $1\,\mathrm{eV}^2$, the expected 95% contour crossed disappearance amplitudes 0.218, 0.192 and 0.189 for the original, cross-entropy and focal-loss selections, respectively. At $10\,\mathrm{eV}^2$, the corresponding values were 0.145, 0.134 and 0.134. The two classifier selections reached similar expected thresholds at these mass splittings despite their different levels of agreement with real data.

With $D_b=M_b^0$ for no-oscillation pseudo-data, $r_b=0$. The expected minimum is zero at $A=0$ and the statistic simplifies to

$$
\Delta\chi^2_{\mathrm{exp}}(A,d)
 =A^2\sum_b\left[\frac{Q_b(d)}{0.15M_b^0}\right]^2.
$$

Solving for a contour at a fixed $d$ gives $A_{95}(d)=\sqrt{q_{95}/\sum_b[Q_b(d)/(0.15M_b^0)]^2}$ with $q_{95}\simeq5.99$. A zero sum or a crossing above one means there is no crossing within the scanned amplitude range.

![Observed and expected disappearance contours for the three selections](week-09-10-figures/a5-contours.png)

*Figure 10.3. Observed contours and expected sensitivity from no-oscillation pseudo-data. The confidence levels are nominal under the fixed 15% model.*

### A6 — Appearance-plane comparison with LSND and MiniBooNE

Using the small-mixing branch and fixing the electron-disappearance amplitude at $A_{ee}=0.24$, I mapped the muon-disappearance amplitude $A_{\mu\mu}$ to $A_{\mu e}=(1-\sqrt{1-A_{\mu\mu}})(1-\sqrt{1-A_{ee}})$ at the same mass splitting. I overlaid the supplied LSND and MiniBooNE point sets on the observed MicroBooNE contours, and mapped the expected A5 curves separately.

![Observed MicroBooNE contours with the supplied LSND and MiniBooNE points](week-09-10-figures/a6-observed.png)

*Figure 10.4. Observed appearance-plane contours with the same supplied point sets in all three panels. Fractions of points inside the contours depend on how each CSV was sampled. The nominal coverage at zero amplitude has not been calibrated.*

To place the same expected contour on the appearance axis, substitute $A_{95}(d)$ into the Week 7 conversion,

$$
A_{\mu e,95}(d)
 =(1-\sqrt{1-A_{95}(d)})(1-\sqrt{1-0.24}).
$$

The function increases with $A_{95}$ over the physical range, preserving the ordering of the thresholds at a fixed mass splitting.

![Expected appearance-plane sensitivity under the no-oscillation hypothesis](week-09-10-figures/a6-expected.png)

*Figure 10.5. Nominal expected 95% sensitivity in the appearance plane. At the same mass splitting, a smaller amplitude on the curve indicates sensitivity to weaker mixing under the fixed-$A_{ee}$ assumption and the A5 uncertainty model.*

<a name="research-logic-and-discussion"></a>

## MicroBooNE — Research Logic & Discussion Notes

This section records our discussion in the order in which the research questions arose. Revisiting the analysis notebook clarified four points.

- The test found no significant evidence for additional oscillations in the $3+1$ model. The model remains a hypothesis that the analysis can constrain.
- The nominal 95% contour contained 95.74% of the supplied LSND points and 100% of the supplied MiniBooNE points within the scan range. This comparison assesses compatibility under the adopted assumptions.
- Machine learning increased the signal purity. We deliberately matched the overall signal efficiency to that of the original cuts.
- Machine learning left the qualitative result of the hypothesis test unchanged. The expected sensitivity improved in parts of the parameter space, which gives us a reason to examine the selection further.

<a name="research-motivation"></a>

### 1. Why this experiment?

The standard three-flavour oscillation model struggles to explain the short-baseline anomalies reported by LSND and MiniBooNE. A $3+1$ oscillation model extends it with a fourth mass eigenstate and a sterile neutrino flavour.

The laboratory analysis had four aims.

- Test whether the MicroBooNE data support additional muon-neutrino disappearance.
- Determine whether the $3+1$ hypothesis describes the observed data better than the hypothesis of no additional oscillations.
- Constrain the possible oscillation parameters.
- Compare our result with the regions reported by LSND and MiniBooNE.

<a name="research-hypothesis-test"></a>

### 2. Hypothesis testing — $3+1$ model

We considered two hypotheses.

- $H_0$ assumes no observable additional short-baseline oscillations.
- $H_1$ allows the fourth mass eigenstate to participate in additional oscillations.

The muon-neutrino survival probability is

$$
P_{\mu\mu}
=1-\sin^2(2\theta_{\mu\mu})
 \sin^2\left(\frac{1.27\,\Delta m^2_{41}L}{E}\right).
$$

We used this probability to reweight the simulated signal events, calculated the predicted reconstructed-energy spectrum, and compared it with the measured spectrum.

#### Experimental results — Exercise 12

| Quantity | Value |
| --- | ---: |
| $\chi^2$ under $H_0$ (no additional oscillations) | 43.9348 |
| Minimum $\chi^2$ under $H_1$ (additional oscillations) | 43.2993 |
| Best-fit $\Delta m^2_{41}$ | $4.3925\,\mathrm{eV}^2$ |
| Best-fit $\sin^2(2\theta_{\mu\mu})$ | 0.03558 |

$$
\Delta\chi^2=\chi^2_{H_0}-\chi^2_{H_1,\min}=0.6355.
$$

Allowing two additional oscillation parameters produced only a small improvement. The data provide no significant evidence for additional muon-neutrino disappearance. The result leaves sterile-neutrino mixing possible within the parameter space compatible with the data.

<a name="research-experiment-comparison"></a>

### 3. Comparison with other experiments

The $\chi^2$ scan lets us assess which oscillation parameter combinations are compatible with the data even when the fit gives little support to an additional signal.

#### What is a confidence level?

CL stands for **confidence level**. In a frequentist construction with 95% coverage, approximately 95% of the regions constructed in repeated experiments under the same conditions would contain the true parameter values. The parameter values are held fixed in this interpretation, while the region changes from one repetition to another. A point inside the observed contour is compatible with the data under the adopted test.

The laboratory script uses the following asymptotic thresholds for a two-parameter fit.

| Confidence level | $\Delta\chi^2$ threshold |
| --- | ---: |
| 90% CL | 4.605 |
| 95% CL | 5.991 |
| 99% CL | 9.210 |

Zero amplitude lies at the boundary of the parameter space, where the mass-squared splitting becomes unidentifiable. We therefore describe these confidence levels as **nominal** because the coverage of this construction has yet to be calibrated.

#### Comparison results — Exercise 14

The expanded scan for the original cuts gave the following fractions inside the nominal 95% contour.

| Supplied appearance data | Points inside the contour / points in the scan range | Fraction |
| --- | ---: | ---: |
| LSND | 1,325 / 1,384 | 95.74% |
| MiniBooNE | 382 / 382 | 100.00% |

The $3+1$ conversion from muon-neutrino disappearance to the appearance plane uses a fixed electron-neutrino disappearance amplitude,

$$
A_{ee}=0.24.
$$

The comparison rests on the overlap across the contour, even when the individual best-fit points differ. Most of the supplied LSND points and all of the supplied MiniBooNE points in the scan range remain compatible with our result under the adopted assumptions. The percentages describe the supplied point sets. Limited sensitivity can leave broad regions compatible with the data, so this overlap alone provides no independent confirmation of either appearance result.

<a name="research-fit-improvement"></a>

### 4. Why does the oscillation model improve the fit so little?

In several reconstructed-energy bins, we observed more events than the unoscillated prediction,

$$
N_i^{\mathrm{data}}>N_i^{\mathrm{MC}}.
$$

The disappearance model obeys

$$
0\leq P_{\mu\mu}\leq1.
$$

Reweighting the muon-neutrino component can only reduce its predicted yield. This mechanism therefore cannot account for those positive data–MC residuals. The residuals leave several lines of investigation open.

```mermaid
flowchart TD
    A["Data–MC discrepancy"] --> B["Is the physics model sufficient?"]
    A --> C["How accurate is the Monte Carlo prediction?"]
    A --> H["Statistical fluctuations"]
    B --> D["Experimental design and sensitivity"]
    B --> E["Other physics mechanisms"]
    C --> F["Event selection and backgrounds"]
    C --> G["Simulation systematics"]
    classDef future fill:#fff0e4,stroke:#ad6536,color:#3e2517
    classDef studied fill:#e8f2fb,stroke:#4478a1,color:#18374f
    class D,E,G future
    class F studied
```

#### Branch A — Physical model and experimental limitations

Several possibilities remain open.

1. The additional muon-neutrino disappearance signal may be absent.
2. An additional oscillation may occur with an amplitude below the experimental sensitivity.
3. The current baseline and energy range may give limited sensitivity to some oscillation parameters.
4. The disappearance model may omit the physics responsible for the data–MC residuals.
5. Other physical mechanisms may contribute.

We also considered whether electron neutrinos could oscillate into muon neutrinos,

$$
\nu_e\rightarrow\nu_\mu.
$$

Unitarity of the mixing matrix in the short-baseline $3+1$ model implies

$$
P_{e\mu}\leq1-P_{\mu\mu}.
$$

The Booster Neutrino Beam (BNB) is predominantly muon neutrinos. The small initial electron-neutrino component and the probability bound limit how much this appearance mechanism could contribute to a muon-neutrino excess.

Alternative physics mechanisms and experimental configurations remain open for future study.

<a name="research-monte-carlo"></a>

### 5. Branch B — Is Monte Carlo accurate?

The predicted number of selected events in a reconstructed-energy bin can be written schematically as

$$
N_i^{\mathrm{pred}}
=N_T\int\Phi(E)P(E)\sigma(E)R_i(E)\,\mathrm{d}E+B_i.
$$

Several inputs could contribute to differences between data and prediction.

| Potential source | What could be mismodelled |
| --- | --- |
| Neutrino flux $\Phi(E)$ | The total beam flux or its energy spectrum |
| Interaction cross section $\sigma(E)$ | The rate of neutrino interactions |
| Detector response $R_i(E)$ | Detection efficiency, energy reconstruction or event selection |
| Background $B_i$ | Background yields or the distributions of selection variables |
| Normalisation | Exposure, effective target mass or event-weight scaling |
| Uncertainty model | The fixed 15% bin uncertainty gives a simplified description of systematic effects and their correlations |

#### Can imperfect cuts explain the discrepancy?

The same cuts can retain background in both real data and simulation. An accurate prediction should reproduce the distributions of the retained signal and background within statistical uncertainty. If background features differ between the two samples, the same cuts can retain different fractions. This motivates checking whether simulated background distributions and selection efficiencies describe the data.

<a name="research-why-machine-learning"></a>

### 6. Why machine learning?

We used machine learning to investigate four related objectives.

- Increase signal purity.
- Reduce background contamination.
- Retain a comparable signal yield while making a physical effect easier to distinguish.
- Test whether improved classification translates into greater oscillation sensitivity.

Background events add statistical fluctuations even when they are modelled accurately. In a simple counting experiment, a signal change $\Delta S$ has an approximate statistical significance

$$
Z\approx\frac{\Delta S}{\sqrt{S+B}},
$$

where $S$ and $B$ are the selected signal and background yields. Reducing $B$ while holding $S$ fixed makes a change of the same size easier to distinguish. This is the statistical motivation for testing the classifiers.

#### A4 — Classification performance

![Signal purity, overall signal efficiency and low-energy signal efficiency for the original cuts, cross-entropy and focal loss](week-09-10-figures/a4-classification-performance.png)

*Performance on held-out MC+EXT. Low-energy efficiency refers to true neutrino energies below $0.4\,\mathrm{GeV}$.*

| Performance measure | Result |
| --- | --- |
| Weighted signal purity | Increased from 85.9% to 93.4% with cross-entropy and 93.6% with focal loss |
| Overall weighted signal efficiency | Stayed close to 32% for all three selections |
| Low-energy signal efficiency | Fell from 27.7% to 3.2% with cross-entropy and 10.1% with focal loss |
| Classification accuracy on real data | Remains to be validated independently |

The classifiers changed the energy dependence of the signal acceptance. Losing low-energy events can remove information relevant to the oscillation fit.

<a name="research-machine-learning-results"></a>

### 7. Does machine learning improve the physics results?

#### A5 — Oscillation fitting

We applied the same oscillation-analysis procedure to the spectra obtained from both the original cuts and the machine-learning selections.

```mermaid
flowchart TD
    A["Monte Carlo and real data"] --> B["Original cuts"]
    A --> C["Machine-learning event selection"]
    B --> D["Reconstructed-energy spectrum"]
    C --> E["Reconstructed-energy spectrum"]
    D --> F["Same oscillation analysis"]
    E --> F
    F --> G["Compare the physics results"]
```

| Selection | Minimum $\chi^2$ | Improvement over $H_0$ |
| --- | ---: | ---: |
| Original cuts | 46.2325 | 0.1294 |
| Cross-entropy | 294.4866 | 0 |
| Focal loss | 44.4437 | 0 |

A5 used common reconstructed-energy bins and a held-out MC+EXT prediction. Exercise 12 was a separate fit using the full sample.

- The classifiers increased signal purity on held-out MC+EXT.
- The qualitative conclusion about additional oscillations was the same for all three selections.
- Cross-entropy gave substantially poorer agreement between data and prediction.
- Focal loss gave an overall fit quality close to that of the original cuts.
- Both machine-learning selections reached their minimum $\chi^2$ at zero disappearance amplitude.

The no-oscillation Asimov pseudo-data gave lower expected amplitude thresholds at some mass-squared splittings.

| $\Delta m^2_{41}$ | Original cuts | Cross-entropy | Focal loss |
| --- | ---: | ---: | ---: |
| $1\,\mathrm{eV}^2$ | 0.218 | 0.192 | 0.189 |
| $10\,\mathrm{eV}^2$ | 0.145 | 0.134 | 0.134 |

These thresholds give the expected constraints on the disappearance amplitude at nominal 95% CL. A lower threshold indicates sensitivity to weaker mixing under the assumptions used to construct the pseudo-data. The real-data fits show why gains in classification and gains in physics sensitivity require separate checks.

<a name="research-machine-learning-limitations"></a>

### 8. The fundamental limitation of machine learning

We trained and evaluated both classifiers on MC+EXT. If important feature distributions differ between the simulated and real samples, the classifiers can learn patterns that carry those biases into the analysis. This is **simulation-to-data domain shift**.

Machine learning uses the information already present in the training samples. Independent checks on data are needed to establish whether the classifier transfers to real events.

- The classifiers can improve separation of signal and background.
- Biases in the physical model used to generate the training sample can carry through to the selected sample.
- A gain in simulated purity leaves the reliability of the real-data inference to be established.
- Final oscillation sensitivity should guide the choice of classifier and operating point, alongside classification metrics.

<a name="research-future-work"></a>

### 9. Future work

| Research direction | Current status |
| --- | --- |
| Test for additional muon-neutrino disappearance | Completed |
| Compare with LSND and MiniBooNE | Completed |
| Improve classification performance on MC+EXT | Completed |
| Compare oscillation sensitivity for machine learning and the original cuts | Preliminary comparison completed |
| Validate how the classifiers generalise to real data | Pending |
| Investigate the sources of Monte Carlo systematic uncertainties | Open |
| Use a full covariance matrix and account for nuisance parameters | Open |
| Investigate other physics models | Open |
| Study alternative experimental configurations and baselines | Open |
| Optimise machine-learning selection directly for oscillation sensitivity | Open |

<a name="research-logic-map"></a>

### Overall research logic

```mermaid
flowchart TD
    A["Why this experiment?"] --> B["Test the short-baseline 3+1 model"]
    B --> C["Compare H₀ and H₁"]
    C --> D["Exercise 12: Δχ² ≈ 0.636"]
    D --> E["No significant evidence for additional disappearance"]
    E --> F["Compare with LSND and MiniBooNE"]
    E --> G["Why did the fit improve so little?"]
    F --> H["Broad compatibility"]
    G --> I["Physics model and experimental setup"]
    G --> J["Monte Carlo modelling"]
    G --> K["Statistical fluctuations"]
    I --> L["Investigate alternative models and configurations"]
    J --> M["Improve event selection"]
    J --> N["Investigate systematic uncertainties"]
    M --> O["Machine learning"]
    O --> P["Higher purity on held-out MC+EXT"]
    P --> Q["Repeat the oscillation analysis"]
    Q --> R["Same qualitative conclusion on real data"]
    Q --> S["Modest gains in expected sensitivity"]
    R --> T["Investigate domain shift and energy-dependent efficiency"]
    S --> T
    classDef result fill:#e8f2fb,stroke:#4478a1,color:#18374f
    classDef outcome fill:#e7f5ea,stroke:#4c8459,color:#24452c
    classDef future fill:#fff0e4,stroke:#ad6536,color:#3e2517
    class D,E result
    class H,P,R,S outcome
    class L,N,T future
```

*Blue marks the core experimental result. Green marks findings from the comparison and the selection study. Orange marks open research directions.*

<a name="research-final-assessment"></a>

### Final assessment

**Physics question.** Why do the current data give little support to additional muon-neutrino disappearance? How much of the result is set by the experiment's sensitivity, and what role might the Monte Carlo modelling play?

**Methodological question.** Why did the gain in classification performance fail to produce a comparable improvement in the real-data physics inference?

These questions connect the sterile-neutrino test to the purpose of the machine-learning extension. We completed an initial hypothesis test and compared the three selections. Identifying the origin of the data–MC residuals would help establish how far the physics inference can be improved. [Saved results for Exercises 12–14 and Extensions A4–A6](../MainAnalysis_template.ipynb)
