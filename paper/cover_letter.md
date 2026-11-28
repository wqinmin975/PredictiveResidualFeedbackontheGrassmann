November 28, 2026

Editor-in-Chief
Physical Communication
Elsevier

Dear Editor-in-Chief:

We submit for your consideration the manuscript entitled "Predictive Residual
Feedback on the Grassmann Manifold for Low-Rate FDD Massive MIMO CSI under
Moderate User Mobility" for publication in Physical Communication.

Massive MIMO downlink capacity in FDD is limited not by the radio link but by
the uplink cost of acquiring channel state information (CSI). Reported CSI
scales linearly with antenna count, so at typical vehicular base-station
arrays the feedback payload, not the channel, sets the achievable rate. Existing
two remedies each carry a cost that grows with the array: full-subspace
quantization consumes bits in proportion to $2N_t r$, while zero-feedback
subspace prediction pays no bits but accumulates uncorrected drift. This work
occupies the gap between them.

We contribute a predictive residual feedback architecture built on the Grassmann
manifold. Both terminals run an identical one-step predictor over a shared
subspace history, and the UE returns only the Riemannian residual between the
predicted and current subspaces, quantized by a per-rate Lloyd-Max codebook and
entropy coded. Because the residual is small in magnitude but diffuse in
direction, its dynamic range contracts by roughly two orders of magnitude
relative to the full subspace, and this range contraction, not an assumption of
sparsity, is what pays for the overhead reduction. In a 3GPP-like clustered
channel with $N_t = 32$ and $r = 4$, the 1-bit-per-entry variant attains a
subspace NMSE between $6.6 \times 10^{-6}$ and $2.3 \times 10^{-4}$ at
10-30 km/h using 203-219 bits per slot. Against a 1536-bit full-subspace
baseline this is 3.6-124x lower NMSE for a 7.2x payload reduction, and the
proposed frontier dominates all six full-subspace operating points in 90/90
comparisons across five channel realizations and three mobility levels.

We believe three results are of particular interest to readers working on
physical-layer design and wireless signal processing. First, a predictive audit
shows that a simple persistence predictor is the most accurate of four
candidates, including a PatchTST transformer, on the short and slowly evolving
geodesic sequences characteristic of moderate vehicular mobility; the savings
therefore follow from the architecture rather than from learned forecasting, and
the design is predictor-agnostic. Second, a causal statistics-driven threshold
keeps the drift-guard firing rate at 1.3-2.0% across 10-50 km/h, where a fixed
threshold spans 0.00-5.85% and is effectively disabled below 30 km/h, which
removes a manually tuned parameter and makes the reported accuracy invariant to
speed. Third, because the rate of a single-user link is only second-order
sensitive to the subspace error at the SNR and array size we study, we
demonstrate the feedback link in a two-user zero-forcing downlink, where the
inter-user null is first-order sensitive to CSI error. There the proposed link
stays within 0.51% of the perfect-CSI sum-rate at 30 km/h and 20 dB SNR, while
the zero-feedback Hold baseline loses 2.9% because its drift leaks inter-user
interference, and the 6-bit/entry full-subspace scheme loses 2.1% because its
quantization error does. Neither extreme is reliable on its own.

We are deliberate about the limits of the claim. The evaluation assumes the UE
knows its subspace exactly and reports rates at zero feedback delay, so the
quoted rates are upper bounds; 50 km/h is treated as a boundary case and the
headline claims are restricted to 10-40 km/h. The re-synchronization payload
saving is likewise an idealized upper bound pending closed-loop validation, and
noisy UE estimates, non-zero latency, hardware front-ends, and scheduling
beyond two users remain future work. All limitations are stated explicitly in
the manuscript rather than being left to the reader.

This manuscript is original, has not been published previously, and is not
under consideration elsewhere. All authors have approved the submission and
declare no competing financial interests. The simulation code and data are
available from the corresponding author on reasonable request.

We thank you for considering our manuscript and look forward to your response.

Sincerely,

Zhenzhen Hu, corresponding author
Chengdu University of Information Technology
Chengdu, China
Email: hzzuestc@163.com

On behalf of Qinmin Wang, Peipei Li, and Fenggui Pei (Guangdong University of
Science and Technology), and Zixin Wang (Tianjin Normal University)
