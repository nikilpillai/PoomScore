# Form-file review (Dec 4 2026)

All ten form files (Taegeuk 1-8, Koryo, Keumgang) were checked line by line against the Danish Taekwondo
Federation (DTaF) teaching tables, with cross-checks against school references and the USATKD referee slides
(Nov 14 2026, slides 54-58). Review report: *PoomScore YAML verification report*, Dec 4 2026, kept with the
project notes. The reviewed files are exactly the ones in this commit's parent (SHA-256 digests in the report).

**Result:** no wrong stance type, front-foot lead, direction or kihap position was found in any file.

Fixed after the review:

| | File | Change |
|---|---|---|
| E01 | taegeuk_8.yaml, move 15 | technique text: "270 deg turn" -> "180 deg clockwise turn" (log text only; stance, lead and facing were already right) |
| E02 | keumgang.yaml, header | the cited source lists Keumgang makki as 8 s; its June 2024 change moved Jitae, not Keumgang, to 5 s |
| timing | taegeuk_8.yaml, moves 6 and 8 | slow_s 5 -> 8 (USATKD slide 58: 8-second movements) |
| timing | score.py, stop rule T03 | a slow movement may take up to 9 s (USATKD slide 54: 4-9 s for 5- and 8-second movements), so only stillness past 9 + 3 s is deducted. Before, an 8-second Taegeuk 8 uppercut held 8 s or more was wrongly deducted. |

Still open (not errors, need video or a referee): Keumgang facing directions for holds 8-27 (facing checks off),
Koryo's quick walking-stance passes at 20 and 25, Taegeuk 8 move 5's turn described differently by different
schools (endpoint agrees), and whether Keumgang 12/22 are timed.
