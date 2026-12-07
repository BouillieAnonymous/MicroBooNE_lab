# MicroBooNE Laboratory Notebook — Weeks 9 and 10

**Review draft** · University of Manchester Third-Year Physics Laboratory

This work tested how XGBoost signal selection affects the muon-neutrino disappearance analysis. Week 9 compared background rejection and signal efficiency as a function of energy. Week 10 used the same selections to fit real data and estimate the expected sensitivity under a no-oscillation hypothesis.

The dates below identify saved Git milestones. Figures come from saved notebook outputs unless the caption identifies a plot reconstructed from a results table. [Analysis notebook](../MainAnalysis_template.ipynb)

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
