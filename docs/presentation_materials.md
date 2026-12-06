# 35% presentation (Demo 2): materials checklist

Everything the deck needs, slide by slide, with its file (in the repo; copies in Drive > CSL_Poomsae > Demo 2)
and the numbers to quote. Every number below comes from a file listed beside it.

| # | Slide | Material | Numbers to quote |
|---|---|---|---|
| 1 | Title | - | 35% presentation, Dec 2026 |
| 2 | Since the 10% presentation | 10% deck (Drive: Quantitative AI Assessment of Taekwondo Poomsae (2).pptx) | 1 form -> 10 forms; pose bake-off -> full scoring pipeline; no judge data -> 2,695 judged performances + Worlds |
| 3 | Why it matters: judges disagree | figures/nationals2026_judge_spread.png, nationals_2026_judges.md | one judge is 0.157 off the rest of the panel on Accuracy; agreement (ICC) 0.685 Accuracy vs 0.840 Presentation |
| 4 | ...and it decides medals | results/nationals_panel_sensitivity_replace.csv | if one judge had scored like the other four, the winner changes (or ties) in 43 of 96 final rounds (45%); top 3 changes in 81 of 96 |
| 5 | H2 first answer: halo effect | nationals_2026_judges.md | a judge's Accuracy and Presentation offsets correlate 0.33 |
| 6 | Data now in hand (Tasks 1, 4, 5) | competition_video.md, clips.csv | Mendeley Taegeuk 1-8 (16 videos, 2 cameras); USATKD Nationals 2026; 2026 Worlds broadcast with all 7 judges' scores |
| 7 | Rules -> code (Tasks 2, 3) | wt_accuracy_rule_sheet.md, config/wt_accuracy_rules.yaml | S01 -0.1, S02 -0.3, D01/D02, T03, HK01; each deduction has a time, move and rule |
| 8 | How a deduction is made (Task 7) | pipeline (draw on the slide), figures/taegeuk_8_floor.png | video -> pose -> stops -> stance/direction -> rule -> 4.0 minus deductions |
| 9 | Black-belt forms (new Task 10) | config/forms/koryo.yaml, keumgang.yaml, form_file_review.md | Koryo, Keumgang added; all 10 form files reviewed, no stance/direction errors |
| 10 | Does it catch mistakes? (new Task 11) | figures/validation_operating_points.png, demo2_results.md | 69 mistakes planted in real keypoints: up to 95% caught; textbook ranges 35.6 false alarms per 100 stops, learned (k=2) 17.8 |
| 11 | Reference performances | figures/forms_accuracy.png | learning ranges halves false alarms (48 -> 24 over 135 stops) |
| 12 | Demo A: planted mistakes (Task 9) | Drive: taegeuk_2_planted_mistakes_demo.mp4, figures/taegeuk_2_planted_floor.png | 3 planted, 3 found at the right move and time |
| 13 | Demo B: official 2026 Worlds footage (Task 9) | Drive: demo_worlds_taegeuk8_liu.mp4 / _adiles.mp4, figures/worlds_vs_judges.png, worlds_demo.md | Liu 3.4 vs panel 3.54 (inside judges' 3.4-3.6); Adiles 3.0 vs 3.40; a judge is ~0.07 off the other six |
| 14 | What broke on real footage, and fixes | worlds_demo.md | wrong form read; lead-in scored; slow moves mismatched -> fixed with performance window + slow-move anchor + timing template |
| 15 | Limits | worlds_demo.md, demo2_results.md | one moving camera: 13-16 of 25 stops unmeasurable, direction not scored; 2 Worlds performances is a demo, not a validation |
| 16 | Milestones + next (Demo 3) | milestones (chat, Dec 4) | 20-40 Worlds performances, fewer false alarms, referee-checked forms, own recordings with logged mistakes |
| 17 | Sources | 10% deck sources + WT24, REF21, USAT 2014 App. VII, USATKD referee slides Nov 2026, Mendeley dataset | - |

Open questions before the slides: Task 8 "implement diagrams" = these result figures, or WT stance diagrams too?
