@echo off
rem Re-run every experiment of all three members. Plots + JSON go to each member's results\ folder.
rem Members 1 and 2: about 2 minutes. Member 3: about 10 minutes.
cd /d "%~dp0..\code\Part2_Spatial_Correlation_MIMO\main_work"
echo === Member 2: M1 NMSE vs SNR (L = 4) ===
python experiments\exp_mimo_nmse_vs_snr.py
echo === Member 2: M1 repeat with L = 8 ===
python experiments\exp_mimo_nmse_vs_snr.py 8
echo === Member 2: M2 spatial gain vs rho ===
python experiments\exp_spatial_gain_vs_rho.py
echo === Member 2: spatial gain vs pilot spacing D ===
python experiments\exp_spatial_gain_vs_D.py
echo === Member 2: complexity, full vs Kronecker LMMSE (1x1 .. 8x8) ===
python experiments\exp_mimo_complexity.py
echo === Member 2: non-separable channel ===
python experiments\exp_nonseparable.py
echo === Member 2: NMSE definition diagnostic ===
python experiments\diag_nmse_definitions.py
echo === Member 2: reference numbers for Member 1 ===
python experiments\example_member1_handover.py
cd /d "%~dp0..\code\Part1_Frequency_Correlation_SISO"
echo === Member 1: Exp. 1, Exp. 1b, Exp. 2, band edge; cross-check ===
python run_experiments.py
python crosscheck_member2.py
cd /d "%~dp0..\code\Part3_Covariance_Learning"
echo === Member 3: tests, Exp. 1 (learned), Exp. 3, Exp. 4, verify, cross-check ===
python run_all.py
if not "%~1"=="--no-pause" pause
