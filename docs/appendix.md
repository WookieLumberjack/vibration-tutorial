← [Control](control.md) · [Contents](../README.md#contents)

# Appendix

Pages to be folded into others later. Until then they stay here, read after the rest.

The pages in the order the app's tabs take them.

- [Nonlinearity & forces](#nonlinearity--forces): is the structure linear (levels, sweeps, harmonics), and which force made a response

## Nonlinearity & forces

Two checks a test needs. **Is it linear?** The chain, with its own friction and a cubic spring or a gap the
page adds alongside one spring, is driven by a stepped sine at three levels, swept up and then down (harmonic
balance at each step, from the last step's state, with each element's describing function): a linear chain's
six FRFs lie on one curve; a hardening spring's peak leans and jumps at different frequencies each way, a gap
does nothing until it closes, and friction's FRF rises with the level. The *Distortion* tab steps the chain in
time at one point (the exact FOH update, the nonlinear forces found by Newton) and shows the odd harmonics a
symmetric nonlinearity makes. **Which force made this response?** An impact, two, or a random burst on one
mass is measured with noise at chosen sensors (displacement or acceleration); y = Gf, G from the FOH
update's Markov parameters, and f is found plainly (useless: G's singular values span nearly 8 decades, beyond two that are zero to round-off), by
truncated SVD, or by Tikhonov with λ from the L-curve's corner or the noise. The *Singular values* tab is the
Picard plot. An accelerometer on the force's own mass brings G down to 3 decades and the error to 6 %.

![Nonlinearity & forces page: a hardening spring on the chain swept up and down at 0.05, 0.5 and 1 N, the 1 N peak leaning to 2.43 Hz and jumping at 2.45 Hz up and 2.42 Hz down; below, an impact identified from a displacement at mass 1 by Tikhonov at the L-curve's corner, within 15 %; the L-curve on the right](images/nonlinear_forces.png)

---

← [Control](control.md) · [Contents](../README.md#contents)
