import json
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

M = Path(sys.argv[1])


def J(n):
    return json.loads((M / "results" / (n + ".json")).read_text())["results"]


E1, E3, E4 = J("exp_learned_nmse_vs_snr"), J("exp_training_size"), J("exp_mismatch")


def f(x):
    return f"{x:.2f}".replace("-", "−")


d = Document()
sec = d.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
for a in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, a, Inches(0.9))
st = d.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
st.paragraph_format.space_after = Pt(6)
for n in ("Title", "Heading 1", "Heading 2"):
    d.styles[n].font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
d.styles["Title"].font.size = Pt(20)

p = sec.footer.paragraphs[0]
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
fld = OxmlElement("w:fldSimple")
fld.set(qn("w:instr"), "PAGE")
p._p.append(fld)


def H1(t):
    d.add_heading(t, 1)


def H2(t):
    d.add_heading(t, 2)


def P(t):
    d.add_paragraph(t)


def B(items):
    for i in items:
        d.add_paragraph(i, style="List Bullet")


def EQ(t):
    par = d.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.add_run(t).font.name = "Cambria Math"


def CAP(t):
    par = d.add_paragraph()
    r = par.add_run(t)
    r.italic = True
    r.font.size = Pt(9.5)
    return par


def TABLE(caption, rows, bold_row=None, size=9.5):
    CAP(caption).paragraph_format.keep_with_next = True
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = str(v)
            par = c.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.keep_with_next = i < len(rows) - 1
            r = par.runs[0]
            r.font.size = Pt(size)
            r.bold = i == 0 or i == bold_row
    d.add_paragraph()


def FIG(name, caption, width=6.4):
    d.add_picture(str(M / "results" / (name + ".png")), width=Inches(width))
    d.paragraphs[-1].paragraph_format.keep_with_next = True
    CAP(caption)


snrs = E1["lmmse_joint_oracle"]["nmse_db_mean"]
gap = max(a - b for a, b in zip(E1["lmmse_joint_plugin"]["nmse_db_mean"], snrs))

d.add_heading("Covariance Learning for Pilot-Based MIMO-OFDM Channel Estimation", 0)
P("Individual report, Member 3: covariance learning and evaluation framework\n"
  "Karedla Venkata Satyaprakash, IIIT Hyderabad\n"
  "Group project: Channel Gain Estimation in MIMO-OFDM with Learned Frequency–Spatial Covariance")

H1("Abstract")
P("The LMMSE channel estimator needs the channel covariance, which a receiver does not know in advance. This report "
  "studies whether it can be learned from noisy pilot observations. A structured learner (delay-profile tap powers "
  "and one spatial correlation coefficient per array side) is compared with an unstructured sample covariance. In a "
  f"simulated 2×2 system, the structured learner with 50 training blocks is within {gap:.2f} dB of the oracle "
  "LMMSE at all tested SNRs, while the sample covariance needs much more data. A covariance learned in one "
  "environment and reused in another can perform worse than ignoring spatial correlation; relearning restores "
  "near-oracle performance. These results hold under the modelling assumptions listed in Section 7.")

H1("1. Problem and scope")
P("In OFDM, the receiver estimates the channel gain on every subcarrier from a few pilots. LMMSE estimation uses the "
  "correlation of these gains across subcarriers and antennas, but needs the covariance matrix. This part of the "
  "project covers sample and structured covariance learning, training/test separation, the training-size study "
  "(Experiment 3), covariance mismatch (Experiment 4), and the metrics, plotting and runtime measurement for these.")
P("The channel generator, pilot model, LS and LMMSE estimators, spatial-factor helper functions and NMSE function are "
  "the group's shared code (written by Member 2) and are used unchanged. Kronecker covariance learning from training "
  "data is prior work (Werner and Jansson, 2009); no novelty is claimed. The contribution is an evaluation in the "
  "MIMO-OFDM pilot setting.")

H1("2. System model")
TABLE("Table 1. Simulation settings.", [
    ["Item", "Value"],
    ["Subcarriers", "K = 64, all used"],
    ["Channel", "L = 4 Rayleigh taps, exponential delay profile, decay 50 ns"],
    ["Antennas", "2 transmit, 2 receive"],
    ["Spatial correlation", "exponential model, ρ = 0.7 at both ends (unless stated)"],
    ["Pilots", "comb, every 4th subcarrier; time-orthogonal across transmit antennas"],
    ["SNR", "0 to 30 dB, SNR = 1/σ²"],
    ["Test data", "10 seeds × 200 channels per point"]])
P("The pilot observations and the LMMSE estimate are")
EQ("y = A h + n,   n ~ CN(0, σ²I)")
EQ("ĥ = R Aᴴ (A R Aᴴ + σ²I)⁻¹ y")
P("where R is the covariance the receiver assumes. With the true R this is the oracle LMMSE, a benchmark and not a "
  "practical receiver. Under the Kronecker model,")
EQ("R = R_f ⊗ (R_tᵀ ⊗ R_r),   R_f = F diag(p) Fᴴ")
P("The error measure is NMSE = Σ‖ĥ − h‖² / Σ‖h‖² over the test set, "
  "reported in dB (lower is better).")

H1("3. Method")
H2("3.1 Structured learner")
P("The learner uses the method of moments and has no step size, initialisation or stopping rule to tune.")
B(["Tap powers: for each antenna pair the pilot covariance is F_P diag(p) F_Pᴴ + σ²I. The noise term "
   "is subtracted and p is found by non-negative least squares, then normalised to sum to 1.",
   "Spatial factors: sample estimates of R_t and R_r from the pilot values, with σ²I subtracted and "
   "projected to positive semidefinite. One complex coefficient ρ per side is the mean of the first "
   "superdiagonal.",
   "The learned factors are combined with the Kronecker formula and used in the LMMSE estimator."])
P("Member 1's SISO package contains stand-in learners that use the same tap-power method and a sample covariance, "
  "and it was available when this code was written. This work extends the learning to the MIMO case with spatial "
  "factors, bias correction and the mismatch study.")
H2("3.2 Sample covariance learner")
P("The unstructured baseline estimates the full 256 × 256 covariance. From pilots, each training block is first "
  "fitted by L taps; the covariance of the fitted taps is corrected for noise, projected to positive semidefinite "
  "and mapped back to all subcarriers.")
H2("3.3 Training sources and data separation")
P("Each learner is run on true channels (idealised, not available to a real receiver) and on noisy pilots "
  "(practical). Training channels and noise use seeds 1000+s and 3000+s; test channels and noise use s and 2000+s. "
  "No test channel is used for learning. All estimators see identical test observations. No validation set is "
  "needed because the learners have no tuned settings. Both learners assume known σ², unit channel power "
  "and the number of taps L.")

H1("4. Experiment 1: does learning improve estimation?")
names = [("LS + linear interpolation", "ls_interp"), ("Fixed prior, nothing learned", "lmmse_fixed"),
         ("Frequency-only LMMSE (true R_f)", "lmmse_freq"), ("Sample covariance, pilots", "lmmse_sample_ls"),
         ("Sample covariance, true channels", "lmmse_sample_true"), ("Structured, pilots", "lmmse_joint_plugin"),
         ("Structured, true channels", "lmmse_joint_plugin_true"), ("Oracle (benchmark)", "lmmse_joint_oracle")]
TABLE("Table 2. NMSE (dB) versus SNR, B = 50 training blocks.",
      [["Estimator"] + [f"{s} dB" for s in (0, 5, 10, 15, 20, 25, 30)]]
      + [[n] + [f(v) for v in E1[k]["nmse_db_mean"]] for n, k in names], bold_row=6, size=8.5)
FIG("exp_learned_nmse_vs_snr",
    "Figure 1. (a) NMSE versus SNR. (b) Loss of each learned covariance relative to the oracle.")
P("The fixed prior assumes a flat delay profile over 16 samples and no spatial correlation.")
B([f"The structured pilot learner is within {gap:.2f} dB of the oracle at every SNR.",
   "LS with interpolation flattens at high SNR because linear interpolation cannot follow the channel between pilots.",
   "The pilot-based sample covariance is worse than frequency-only LMMSE at 0 dB and 10 dB: estimating a large "
   "matrix from 50 blocks costs more than the spatial gain is worth.",
   "At high SNR the LMMSE variants that learn or know the frequency covariance converge."])

H1("5. Experiment 3: how many training blocks are needed?")
rows = [["Condition", "Learner (pilots)", "5", "10", "20", "50", "100", "200", "Oracle"]]
for key, cname in [("snr0_rho0.7", "0 dB, ρ = 0.7"), ("snr10_rho0.7", "10 dB, ρ = 0.7"),
                   ("snr0_rho0.9", "0 dB, ρ = 0.9")]:
    for k, n in [("lmmse_joint_plugin", "structured"), ("lmmse_sample_ls", "sample")]:
        rows.append([cname, n] + [f(v) for v in E3[key]["nmse"][k]["nmse_db_mean"]]
                    + [f(E3[key]["nmse"]["lmmse_joint_oracle"]["nmse_db_mean"][0])])
TABLE("Table 3. NMSE (dB) versus number of training blocks B.", rows, size=8.5)
FIG("exp_training_size", "Figure 2. Top: NMSE versus B. Bottom: relative error of the learned covariance.")
B(["At ρ = 0.7 the structured learner is within 0.1 dB of the oracle from B = 20. At ρ = 0.9 and 0 dB it "
   "needs B = 100.",
   "At 0 dB and ρ = 0.7 the sample covariance is still 0.34 dB short at B = 200; it has far more unknowns.",
   "If only an upper bound L ≤ 16 (the cyclic-prefix length) is assumed, the structured learner loses at most "
   "0.48 dB at B = 5 and 0.05 dB at B = 200.",
   "Learning took a few milliseconds per training set on the test laptop."])

rows = [["Learner (pilots)", "Factor", "5", "10", "20", "50", "100", "200"]]
for k, n in [("lmmse_joint_plugin", "structured"), ("lmmse_sample_ls", "sample")]:
    for fac in ("R_f", "R_t", "R_r"):
        rows.append([n, fac] + [f"{v:.3f}" for v in E3["snr0_rho0.7"]["factor_rel_error"][k][fac]])
TABLE("Table 4. Relative error of each covariance factor versus B (0 dB, ρ = 0.7). For the sample covariance "
      "the factors are its best Kronecker fit.", rows, size=8.5)
P("Every factor error falls as B grows. The largest difference between the learners is in the frequency factor "
  "R_f, where the structured learner estimates only four tap powers.")

H1("6. Experiment 4: covariance mismatch and relearning")
P("The fixed covariance is learned once at ρ = 0.7, delay decay τ = 50 ns and L = 4, then reused. The "
  "relearned covariance uses 50 pilot blocks from the new condition. The relearner is given the true L, except in "
  "the number-of-taps study, where it assumes only L ≤ 16.")


def case(label, sc, x):
    s = E4[sc + "_snr10"]
    i = s["x"].index(x)
    return [label] + [f(s["nmse"][k]["nmse_db_mean"][i]) for k in
                      ("lmmse_fixed", "lmmse_joint_plugin", "lmmse_joint_oracle", "lmmse_freq")]


TABLE("Table 5. NMSE (dB) under mismatch, 10 dB SNR.", [
    ["Test condition", "Fixed", "Relearned", "Oracle", "Frequency only"],
    case("nominal", "rho_mag", 0.7), case("|ρ| = 0", "rho_mag", 0.0), case("|ρ| = 0.95", "rho_mag", 0.95),
    case("phase of ρ = 90°", "rho_phase", 90), case("phase of ρ = 180°", "rho_phase", 180),
    case("τ = 400 ns", "tau", 400), case("L = 8", "taps", 8)])
FIG("exp_mismatch", "Figure 3. NMSE under four kinds of mismatch at 0 dB (top) and 10 dB (bottom).", 6.45)
B(["A wrong spatial prior can be worse than none: in several cases the fixed estimator falls below frequency-only "
   "LMMSE.",
   "The phase of ρ matters strongly: up to 4.6 dB is lost at 10 dB and 5.2 dB at 0 dB.",
   "Relearning with 50 blocks comes within 0.25 dB of the oracle in every case tested.",
   "At 10 dB the fixed covariance still beats frequency-only LMMSE for ρ from 0.7 to 0.95 at zero phase. It does "
   "not for |ρ| ≤ 0.5, phase ≥ 45°, τ = 25 ns or ≥ 100 ns, or L ≥ 8."])

H1("7. Verification and limitations")
H2("7.1 Checks")
B(["89 unit tests pass, 14 of them for the learners (complex ρ, so that transpose errors would show).",
   "Consistency with Member 1's final SISO code: tap powers and sample covariance agree to within 1e-9, and "
   "Member 1's saved NMSE results (Experiment 1 and the learning curve) are reproduced. Cross-check with Member 2's published reference values: all 16 NMSE values are reproduced to 0.01 dB.",
   "The simulated oracle NMSE matches the theoretical formula, and every learned estimator matches the exact error "
   "of its filter, within 5% (largest deviation 1.5%) at all seven SNRs.",
   "No learned filter has a lower exact error than the oracle, as LMMSE theory requires."])
H2("7.2 Limitations")
B(["Simulation only. The test channels follow the same model family that the structured learner assumes, which "
   "favours it.",
   "σ², unit channel power and L (or a bound) are assumed known.",
   "Training and test SNR are equal. Only 2×2 antennas and pilot spacing 4 are studied here.",
   "The learners were not tested on the non-separable channel.",
   "For a 2×2 array the exponential model has one coefficient per side, so it restricts little beyond Kronecker "
   "structure.",
   "Detecting that the environment has changed, and therefore when to relearn, is not studied."])

H1("8. Conclusion")
P("Within the assumptions above, a receiver can learn a useful frequency–spatial covariance from a small number "
  "of noisy pilot blocks, provided the model has few parameters. The structured learner is within 0.1 dB of the "
  "oracle from about 20 blocks in the main setting. An unstructured sample covariance needs much more data. A learned "
  "covariance is only safe while the environment stays close to the training condition, so relearning matters.")

H1("References")
for r in ["V. Savaux and Y. Louët, “LMMSE channel estimation in OFDM context: a review,” IET Signal "
          "Processing, 11(2), 123–134, 2017.",
          "K. Werner and M. Jansson, “Estimating MIMO channel covariances from training data under the Kronecker "
          "model,” Signal Processing, 89(1), 1–13, 2009.",
          "S. L. Loyka, “Channel capacity of MIMO architecture using the exponential correlation matrix,” "
          "IEEE Communications Letters, 5(9), 369–371, 2001.",
          "S. M. Kay, Fundamentals of Statistical Signal Processing, Vol. 1: Estimation Theory, Prentice Hall, 1993."]:
    d.add_paragraph(r, style="List Number")

H1("Appendix: reproducing the results")
P("In the member3 folder run “pip install -r requirements.txt”, then “python run_all.py”. This runs "
  "the tests, the three experiments and the checks, and writes plots, data files and a log to results/. All random "
  "seeds are fixed.")
d.save(str(M / "report" / "Member3_Report.docx"))
print("docx saved")
