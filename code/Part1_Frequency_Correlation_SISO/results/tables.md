**Experiment 1: NMSE in dB, simulated mean (exact in brackets)**

| SNR (dB) | LS + interp. | Oracle LMMSE | LMMSE, R_f learned from pilots | LS, periodic variant |
|---|---|---|---|---|
| 0 | -1.46 (-1.49) | -7.90 (-7.85) | -7.88 | -1.61 |
| 5 | -6.43 (-6.46) | -11.86 (-11.82) | -11.85 | -6.60 |
| 10 | -11.32 (-11.35) | -16.35 (-16.32) | -16.34 | -11.56 |
| 15 | -16.01 (-16.04) | -21.15 (-21.12) | -21.15 | -16.46 |
| 20 | -20.14 (-20.17) | -26.08 (-26.05) | -26.08 | -21.14 |
| 25 | -23.18 (-23.21) | -31.06 (-31.03) | -31.06 | -25.26 |
| 30 | -24.87 (-24.88) | -36.05 (-36.02) | -36.05 | -28.27 |

**BER (QPSK, zero-forcing equalisation, mean over seeds)**

| SNR (dB) | perfect CSI | LS + interp. | oracle LMMSE | learned LMMSE | theory (perfect CSI) |
|---|---|---|---|---|---|
| 0 | 2.12e-01 | 2.94e-01 | 2.43e-01 | 2.44e-01 | 2.11e-01 |
| 5 | 1.09e-01 | 1.67e-01 | 1.30e-01 | 1.30e-01 | 1.09e-01 |
| 10 | 4.38e-02 | 7.25e-02 | 5.35e-02 | 5.35e-02 | 4.36e-02 |
| 15 | 1.51e-02 | 2.65e-02 | 1.87e-02 | 1.87e-02 | 1.51e-02 |
| 20 | 4.97e-03 | 9.54e-03 | 6.18e-03 | 6.17e-03 | 4.93e-03 |
| 25 | 1.63e-03 | 3.74e-03 | 2.02e-03 | 2.02e-03 | 1.57e-03 |
| 30 | 5.52e-04 | 1.90e-03 | 6.67e-04 | 6.68e-04 | 4.99e-04 |

**Experiment 1b: NMSE (dB) vs training size B at 10 dB SNR (oracle -16.35 dB, LS + interp. -11.32 dB)**

| B | naive | pilots, corrected | tap powers, true ch. | sample cov., true ch. |
|---|---|---|---|---|
| 5 | -10.04 | -16.31 | -16.32 | -15.10 |
| 10 | -12.80 | -16.33 | -16.34 | -16.24 |
| 20 | -13.91 | -16.34 | -16.34 | -16.30 |
| 50 | -14.30 | -16.34 | -16.34 | -16.32 |
| 100 | -14.29 | -16.34 | -16.34 | -16.34 |
| 200 | -14.30 | -16.34 | -16.35 | -16.34 |

**Experiment 1b: B = 200, relative covariance error ||R_hat - R_f|| / ||R_f|| and NMSE (dB)**

| SNR (dB) | naive (err / NMSE) | pilots, corrected (err / NMSE) | tap powers, true ch. (err / NMSE) | sample cov., true ch. (err / NMSE) |
|---|---|---|---|---|
| 0 | 0.383 / -6.25 | 0.030 / -7.88 | 0.030 / -7.89 | 0.067 / -7.88 |
| 5 | 0.182 / -10.03 | 0.028 / -11.85 | 0.030 / -11.85 | 0.067 / -11.85 |
| 10 | 0.095 / -14.30 | 0.028 / -16.34 | 0.030 / -16.35 | 0.067 / -16.34 |
| 15 | 0.077 / -18.54 | 0.029 / -21.15 | 0.030 / -21.15 | 0.067 / -21.15 |
| 20 | 0.075 / -22.05 | 0.029 / -26.08 | 0.030 / -26.08 | 0.067 / -26.08 |
| 25 | 0.075 / -24.30 | 0.030 / -31.06 | 0.030 / -31.06 | 0.067 / -31.06 |
| 30 | 0.075 / -25.35 | 0.030 / -36.05 | 0.030 / -36.05 | 0.067 / -36.05 |

**NMSE definitions: mean of ratios above ratio of means**

| SNR (dB) | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|
| oracle LMMSE | +55 % | +61 % | +63 % | +64 % | +64 % | +64 % | +64 % |
| LS + interp. | +63 % | +63 % | +62 % | +60 % | +56 % | +50 % | +44 % |

**Experiment 2: L = 4, SNR = 10 dB, NMSE in dB (simulated mean; closed form where D divides K)**

| D | pilots (overhead) | LS + interp. | LS periodic | oracle LMMSE | learned (pilots) | closed form |
|---|---|---|---|---|---|---|
| 2 | 32 (50.0 %) | -11.15 | -11.21 | -19.22 | -19.22 | -19.19 |
| 4 | 16 (25.0 %) | -11.32 | -11.56 | -16.35 | -16.34 | -16.32 |
| 6 | 11 (17.2 %) | -11.24 | -11.46 | -14.81 | -14.81 | n/a |
| 8 | 8 (12.5 %) | -10.15 | -11.06 | -13.57 | -13.57 | -13.56 |
| 12 | 6 (9.4 %) | -9.49 | -9.64 | -12.38 | -12.37 | n/a |
| 16 | 4 (6.2 %) | -6.01 | -7.69 | -10.95 | -10.95 | -10.96 |

**Experiment 2: L = 4, SNR = 20 dB, NMSE in dB (simulated mean; closed form where D divides K)**

| D | pilots (overhead) | LS + interp. | LS periodic | oracle LMMSE | learned (pilots) | closed form |
|---|---|---|---|---|---|---|
| 2 | 32 (50.0 %) | -21.06 | -21.18 | -29.09 | -29.09 | -29.05 |
| 4 | 16 (25.0 %) | -20.14 | -21.14 | -26.08 | -26.08 | -26.05 |
| 6 | 11 (17.2 %) | -19.09 | -19.84 | -24.43 | -24.43 | n/a |
| 8 | 8 (12.5 %) | -14.82 | -17.47 | -23.08 | -23.08 | -23.07 |
| 12 | 6 (9.4 %) | -12.94 | -13.11 | -21.70 | -21.70 | n/a |
| 16 | 4 (6.2 %) | -7.36 | -9.56 | -20.12 | -20.12 | -20.13 |

**Experiment 2: L = 8, SNR = 10 dB, NMSE in dB (simulated mean; closed form where D divides K)**

| D | pilots (overhead) | LS + interp. | LS periodic | oracle LMMSE | learned (pilots) | closed form |
|---|---|---|---|---|---|---|
| 2 | 32 (50.0 %) | -11.15 | -11.21 | -17.52 | -17.51 | -17.48 |
| 4 | 16 (25.0 %) | -11.21 | -11.48 | -15.01 | -14.99 | -14.99 |
| 6 | 11 (17.2 %) | -10.89 | -11.12 | -13.64 | -13.62 | n/a |
| 8 | 8 (12.5 %) | -9.45 | -10.36 | -12.59 | -12.57 | -12.59 |
| 12 | 6 (9.4 %), < L | -8.54 | -8.68 | -11.22 | n/a | n/a |
| 16 | 4 (6.2 %), < L | -5.52 | -6.93 | -9.48 | n/a | n/a |

**Experiment 2: L = 8, SNR = 20 dB, NMSE in dB (simulated mean; closed form where D divides K)**

| D | pilots (overhead) | LS + interp. | LS periodic | oracle LMMSE | learned (pilots) | closed form |
|---|---|---|---|---|---|---|
| 2 | 32 (50.0 %) | -20.99 | -21.13 | -26.40 | -26.39 | -26.38 |
| 4 | 16 (25.0 %) | -19.29 | -20.37 | -23.59 | -23.58 | -23.60 |
| 6 | 11 (17.2 %) | -17.29 | -17.92 | -22.10 | -22.08 | n/a |
| 8 | 8 (12.5 %) | -13.07 | -15.00 | -20.91 | -20.90 | -20.91 |
| 12 | 6 (9.4 %), < L | -11.05 | -11.19 | -17.82 | n/a | n/a |
| 16 | 4 (6.2 %), < L | -6.69 | -8.45 | -13.47 | n/a | n/a |

**Largest feasible D for the pre-declared target (NMSE <= -20 dB at 20 dB SNR)**

| case | ls_interp | ls_interp_periodic | lmmse_freq | lmmse_freq_pdp_ls |
|---|---|---|---|---|
| L = 4 | 4 | 4 | 16 | 16 |
| L = 8 | 2 | 4 | 8 | 8 |

**Band edge at 20 dB SNR, L = 4 (NMSE in dB, exact)**

| D | LS between pilots | LS beyond last pilot (mean) | LS at k = 63 | LMMSE (every k) |
|---|---|---|---|---|
| 4 (last pilot 60, 3 beyond) | -21.61 | -13.16 | -10.80 | -26.05 |
| 16 (last pilot 48, 15 beyond) | -9.30 | -3.63 | -0.63 | -20.13 |
