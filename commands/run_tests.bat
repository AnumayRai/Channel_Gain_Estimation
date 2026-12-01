@echo off
rem Run all unit tests of all three members, then the one-convention check.
cd /d "%~dp0..\code\Part2_Spatial_Correlation_MIMO\main_work"
echo === Shared core + Member 2 (code\Part2_Spatial_Correlation_MIMO\main_work) ===
python -m pytest -q
cd /d "%~dp0..\code\Part1_Frequency_Correlation_SISO"
echo === Member 1 (code\Part1_Frequency_Correlation_SISO) ===
python -m pytest -q
cd /d "%~dp0..\code\Part3_Covariance_Learning"
echo === Member 3 (code\Part3_Covariance_Learning) ===
python -m pytest -q
cd /d "%~dp0.."
echo === One convention: single shared core, same parameter values ===
python commands\check_shared_copies.py
if not "%~1"=="--no-pause" pause
