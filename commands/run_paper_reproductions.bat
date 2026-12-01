@echo off
rem Re-run the paper reproductions (Savaux about 10 s, Werner & Jansson about 7 minutes).
cd /d "%~dp0..\papers\paper_reproduction\savaux_fig12"
echo === Savaux and Louet (2017) Fig. 12 ===
python reproduce_fig12.py
cd /d "%~dp0..\papers\paper_reproduction\werner_fig3"
echo === Werner and Jansson (2009) Figs. 2-3 (takes about 7 minutes) ===
python reproduce_werner.py
cd /d "%~dp0..\papers\paper_reproduction\morelli_mengali_2001"
echo === Morelli and Mengali (2001) Figs. 2, 7, 8 (about 45 s) ===
python reproduce_morelli.py
cd /d "%~dp0..\papers\paper_reproduction\mei_2021"
echo === Mei et al. (2021) Figs. 4, 9, 13 (about 2.5 minutes) ===
python reproduce_mei.py
if not "%~1"=="--no-pause" pause
