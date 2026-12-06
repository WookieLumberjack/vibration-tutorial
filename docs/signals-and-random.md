← [Continuous systems](continuous-systems.md) · [Contents](../README.md#contents) · [Rotating machines](rotating-machines.md) →

# Signals and random

Sampling and spectra, then random vibration: the power spectral density, RMS and peaks.

The pages in the order the app's tabs take them.

- [Signals & spectra](#signals--spectra): sampling, aliasing, leakage, windows and averaging, and the transducers that make the signals
- [Random vibration](#random-vibration): a random force or base: the response's spectrum, RMS and peaks

## Signals & spectra

Before the measuring pages, the signal processing they use, on one channel. A body (a mass on its spring
and damper, an accelerometer on it) runs live: a shaker drives it with two tones, a chirp or a random force,
and a hammer strikes it (click the mass, or at each block's start, as a triggered test does); m, k and c
change as it runs, on its grips and in the boxes. Both channels (the acceleration and the force) are sampled
as it runs, through an anti-alias filter or not, and the analyzer builds the spectrum by hand: the samples
fall as dots on the block filling now with its window drawn over it, and each full block joins the average,
read as a peak amplitude or a PSD against the truth (each tone's true value where it should show, folded if
it's above Nyquist; a random force's or a triggered blow's true spectrum through the body; the measurement
noise's expected level). Its tabs compare the windows' spectra (rectangular, Hann, flat top: main lobe,
sidelobes, scalloping loss, noise bandwidth), fill a spectrogram as the blocks land, and show the
accelerometer as a base-excited oscillator (true below its resonance; a seismometer above it) whose mass
lowers the mode it measures. The two channels' ratio, an FRF, is the [Virtual modal test](testing.md#virtual-modal-test)'s.

![Signals & spectra page: the body jiggled by a random force of RMS 1 N, its accelerometer sampled at 1024 Hz in blocks of 256 through a Hann window; 63 blocks averaged, the PSD lies on the dashed truth with its peak at the body's 30 Hz mode and falls away past 400 Hz, where the anti-alias filter cuts in](images/signals_spectra.png)

## Random vibration

The **Random vibration** page shakes the chain live with a stationary random input, its power spectral
density flat over a band with Butterworth edges: a force on one mass or on every mass (N²/Hz), or the
base's acceleration, as on a shaker table (g²/Hz; its band starts above 0 Hz, or the base would wander
off). It follows the chain on the Simulation page, without its friction. On this page the chain can be
changed as it runs, by the handles on its masses, springs and dampers or in the boxes, and that change
stays on this page (Defaults puts back the chain it opened with). The run goes up to 100× real time,
because a lightly damped mode takes minutes of record to resolve.

- **The response as it runs**: a mass's displacement (relative to the base), its acceleration
  (absolute, in g) or a spring's force, between ±σ and ±3σ of the exact RMS. Below it is the RMS so
  far, settling toward the exact one within the scatter a record that long is expected to have,
  1/(2√(BT)).
- **The PSD** (*PSD* tab): the input's PSD, its band's edges dragged on the plot, and the response's,
  exact (G<sub>y</sub> = H G<sub>u</sub> H<sup>H</sup>). Welch's estimate fills in on top of it block by
  block. The cumulative RMS √∫G df climbs a step at each mode, showing each mode's share, beside
  Miles' estimate.
- **Statistics** (*Statistics* tab): the run's values against the Gaussian (the fraction beyond ±1, 2
  and 3σ, skewness and kurtosis), and its peaks against Rice's distribution for the response's
  irregularity α = ν₀/ν<sub>p</sub>. Rice's rates come from the PSD's spectral moments: ν₀ = √(m₂/m₀)
  upward zero crossings and ν<sub>p</sub> = √(m₄/m₂) peaks a second, beside the counts. Then each
  stretch's largest value against the expected largest peak, Davenport's (independent crossings) and
  Vanmarcke's (crossings clumped on a narrow band's envelope).
- **Miles' equation** (*Miles* tab): each mode as a single oscillator under the input at its frequency,
  its RMS √((π/2) f<sub>n</sub> Q G) through the mode shape, and the modes combined by SRSS, beside the
  exact RMS. It misses what isn't resonant, such as a forced mass's acceleration above the modes (the
  mass line).
- **Things to try**: a base shake, a force on the last mass, forces on every mass, the base spring's
  force, coarse lines (the peak comes out low but the RMS keeps its area), a narrow band on mode 2, one
  mode's Rayleigh peaks, and the largest peak over ten-minute stretches.

![Random vibration page: the default chain's base shaken at 0.01 g²/Hz from 0.5 to 10 Hz for 20 minutes. The last mass's acceleration runs between ±1σ and ±3σ; its RMS so far, 0.885 g, has settled within its ±3.9 % scatter of the exact 0.907 g; 10 blocks of Welch's estimate lie on the exact PSD's four peaks, and the cumulative RMS climbs mostly at mode 1](images/random_vibration.png)

Shaken at 0.01 g²/Hz, 0.31 g RMS, the default chain's last mass sees 0.91 g RMS, most of it from
mode 1 (Q = 29). After 20 minutes the run's RMS is 0.885 g, within the ±3.9 % a record that long is
expected to scatter by.

![Random vibration page, the Statistics tab for the base spring's force after 20 minutes: the run's values follow the Gaussian (30.5 % beyond ±1σ against 31.7 %; kurtosis 2.91), its peaks Rice's distribution; 1.13 upward zero crossings and 1.72 peaks a second against Rice's 1.15 and 1.74; each minute's largest value averages 2.75σ over 20 minutes, against Davenport's 3.11σ and Vanmarcke's 2.82σ](images/random_statistics.png)

The force in the spring that carries the chain off the base crosses zero about 1.1 times a second, as
Rice predicts from its spectrum. Over a minute Davenport expects its largest peak at 3.11σ. But most of
the force is mode 1, a narrow band whose peaks come in clumps, and Vanmarcke's 2.82σ is closer to the
2.75σ the run averages.

---

← [Continuous systems](continuous-systems.md) · [Contents](../README.md#contents) · [Rotating machines](rotating-machines.md) →
