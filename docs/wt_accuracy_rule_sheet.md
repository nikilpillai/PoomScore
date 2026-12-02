# WT Recognized Poomsae: Accuracy Rule Sheet

Machine-readable version: `config/wt_accuracy_rules.yaml` (same IDs). Every deduction PoomScore logs cites one of these IDs.

## How Accuracy is scored

- Recognized poomsae = **Accuracy 4.0 + Presentation 6.0** (WT24 Art. 15.1).
- Accuracy starts at **4.0**. A **small mistake costs 0.1** and a **big mistake costs 0.3**, *each time* it happens in an individual movement (WT24 Art. 16.1.2.2-16.1.2.3).
- Accuracy covers three things: accuracy in basic movements, accuracy in the individual movements of the poomsae, and balance (WT24 Art. 15.1.1).
- A **restart costs 0.6** regardless of how many movements were done (WT24 Art. 16, Explanation #3).
- Presentation is *not* deducted per mistake; it is judged on the whole performance (WT24 Art. 16, Explanation #4).
- Final score: highest and lowest judge are dropped and the rest averaged, separately for Accuracy and Presentation (WT24 Art. 16.4.2). Ties go to the higher Presentation score (Art. 18.2).

## The checklist

| ID | Pts | Mistake | Source | PoomScore phase |
|---|---|---|---|---|
| S01 | 0.1 | Stance not as specified (Ap-gubi, Dwit-gubi, Beom-seogi, ...); crane stance: raised foot below the knee or standing leg straight | WT24 Expl #1; REF21; WTG p. 61 | **Demo 2**; crane Dec 2026 |
| F02 | 0.1 | Foot moved twice when moving into a stance | REF21 | **Demo 2, review flag only** |
| D01 | 0.1 | Body tilted off the form's direction | PS (interpretation of Expl #1) | Demo 3 |
| H01 | 0.1 | Hand technique not as specified (makki, jireugi, chigi, ...) | WT24 Expl #1; REF21 | Demo 3 |
| K01 | 0.1 | Kick not as specified | REF21 | Demo 3 |
| K02 | 0.1 | Dollyo-chagi doesn't cross the centerline | WT20 | Demo 3 |
| B01 | 0.1 | Imbalance during a movement or kick | WT24 Art. 15.1.1.3; REF21 | Demo 3 |
| T01 | 0.1 | Slow movement not 5 s / 8 s | REF21 | Demo 3 (not in Taegeuk 1) |
| T02 | 0.1 | Stance and hand technique finish separately | REF21 | Demo 3 |
| P01 | 0.1 | Body leaning forward/backward | REF21 | Demo 3 |
| F01 | 0.1 | Pivot not on the ball of the foot | REF21; WT20 | later |
| S02 | 0.3 | Wrong stance (e.g. Dwit-gubi instead of Juchum-seogi); PoomScore: the measurement falls inside another stance's ranges | WT24 Expl #2 ex.2 | **Demo 2** |
| D02 | 0.3 | Movement in the wrong direction (both feet's toes >120 deg off and the wrong foot in front, or stance across the line) | PS (interpretation of Expl #2 "wrong action") | **Demo 2** |
| T03 | 0.3 | Stop of 3 s or longer (forgot the next move); designated slow movements are allowed their own time first | WT24 Expl #2 ex.4 | **Demo 2** |
| W01 | 0.3 | Wrong technique (e.g. Eolgul makki instead of Arae makki) | WT24 Expl #2 ex.1 | Demo 3 |
| KH01 | 0.3 | Kihap missing or at the wrong moment | WT24 Expl #2 ex.3 | Demo 3 (audio) |
| E01 | 0.3 | Eyesight doesn't follow the action; high kick without looking at the foot | WT24 Expl #2 ex.5; WT20 | Demo 3 |
| M01 | 0.3 | Start and end positions don't match (except Keumgang, Jitae) | REF21 | Demo 3 |
| HK01 | 0.3 | Hakdari-seogi raised foot touches the ground (or is never raised) | WT24 Expl #2 ex.6 | **Demo 3 (Keumgang), scored** |
| J01 | 0.3 | Jitjjigi without enough power and sound | WT24 Expl #2 ex.7 | later (audio) |
| N01 | 0.3 | Loud breathing | WT24 Expl #2 ex.8 | later (audio) |
| R01 | 0.6 | Restart | WT24 Expl #3 | later |
| FS01 | 0.3 (final score) | Over 90 s | WT24 Art. 10.1.1, 16.3.1 | **Demo 2** |
| FS02 | 0.3 (final score) | Crossing the boundary line | WT24 Art. 16.3.2 | later |

**PS** rows are PoomScore's reading of the rules, not WT wording. The rules give examples, not tolerances, so the direction cutoffs and the stance ranges in `config/stances.yaml` are provisional until they are checked against the Kukkiwon Textbook and calibrated on the Mendeley reference performances (`python -m poomscore.calibrate`).

## WT scoring guidelines and USATKD referee training (added Dec 2026)

Pointed to by the USATKD Poomsae Referee Chair (email, Nov 30 2026). These fill the biggest gap in the list
below ("no stance lengths are published"): the referees' own guideline defines each stance and draws its 0.1
deduction factors.

- **WTG**: WTF *Poomsae Scoring Guidelines for International Referees*, reprinted as Appendix VII of the USAT
  Poomsae Competition Rules (2014), pp. 47-90. One page per stance, block, punch, strike and kick: definition +
  drawn "Deduction Factors (-0.1)". Stance definitions and factors are copied into `config/stances.yaml`.
  Examples: Ap-gubi 4-4.5 foot lengths "from origin", back foot 30 deg, feet 1-2 fists apart; Dwit-gubi 3 foot
  lengths, back foot 90 deg; Juchum-seogi feet ~2 foot lengths apart; Hakdari-seogi raised arch at the standing
  knee (deduct: supporting foot turned in or out, lifted foot below the knee, standing leg not bent).
- **USA26**: USATKD *Recognized Poomsae Referee Education* slides, updated Nov 14 2026. Adds: one deduction per
  move ("if there are two majors in the same move, only give one major deduction"); minor and major examples;
  timed movements with a 4-9 s window (5 s: Taegeuk 6 #10, Taegeuk 7 #11, Keumgang arae hechyeo makki; 8 s:
  Taegeuk 8 #6, #8, Koryo #26, Keumgang makki in crane stance); explosive speed on a slow move = -0.1; restart =
  -0.6; the knee "is bent to just cover the tip of the toes".
- The guideline's numbers are teaching definitions, not tolerances: "too short" still has no cut-off. PoomScore
  keeps learning the cut-offs from reference performances (calibrate.py) and now checks them against these
  definitions.
- Not available from USATKD: per-deduction judge records. Their scoring system stores one Accuracy and one
  Presentation number per judge per form ("Everything is entered real time in the scoring system").

## What the rules do NOT say (limits to state in the presentation)

- No stance lengths, knee angles, or facing tolerances are published. "Not performed as explained" points to scoring guidelines and the Kukkiwon Textbook.
- 0.1 vs 0.3 for a stance that is *very* short is a judgment call; PoomScore uses 0.3 only when the measured stance matches another stance type better than the expected one.
- Online-competition rules (WT20, REF21) add deductions about camera view and lighting that do not apply to live events.

## Sources

- **WT24** World Taekwondo, *Poomsae Competition Rules & Interpretation*, in force as of September 30, 2024. Art. 10, 15, 16, 18. worldtaekwondo.org/rules-wt
- **WT20** World Taekwondo, *Head of Team Meeting, Online 2020 WT Poomsae Championships* (Nov 15, 2020), "Important to know" slides.
- **WTG** WTF Poomsae Scoring Guidelines for International Referees (USAT Poomsae Competition Rules 2014, App. VII, pp. 47-90).
- **USA26** USATKD Recognized Poomsae Referee Education slides (Nov 14 2026).
- **REF21** *Referee meeting, Virtual Range Open Poomsae Championship 2021* (v5, Aug 7, 2021), Sec. 4, built on WT rules (May 14, 2019). Used for the fuller 0.1/0.3 lists.
