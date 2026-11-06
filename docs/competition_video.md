# Competition footage: Chuncheon 2026 World Taekwondo Poomsae Championships (Task 4)

- **Event:** Sept 16-20, 2026, Chuncheon Air Dome, Korea. G8 (highest-ranked) WT event, 42 events.
- **Video:** every court was streamed live on the official *World Taekwondo* YouTube channel and the court streams stay up as VODs, e.g. **Day 3 Court 1: https://www.youtube.com/watch?v=p4Am-claHEU**. Find the other days/courts from that video's channel page (search "Chuncheon 2026 World Taekwondo Poomsae Championships Day _ Court _").
- **Scores:** component scores are public at this level (news coverage of the event quoted a Jitae performance at 9.320 = 3.700 accuracy + 5.620 presentation). WT-approved scoring systems print **per-judge** Accuracy and Presentation rows (J1-J7) in their result PDFs; the 2026 Nordic Championships results are an example of the format. Check worldtaekwondo.org > Competitions > Results for the Chuncheon result book before asking anyone for score sheets.

## What to pull for Demo 2

Only recognized-poomsae **individual** performances of forms with a config (start with Taegeuk; Cadet uses Taegeuk 4-8, Junior 5-8, Under 30 7-8). Two athletes perform at once in elimination rounds; pick cut-off-round clips where one athlete is on the mat, or crop.

Fill in `scripts/clips.csv` (url, start, end, short_name, form, division, athlete NOC, published accuracy, published presentation), then:

```bash
pip install yt-dlp
python scripts/get_clips.py scripts/clips.csv videos/competition
```

If YouTube blocks Colab, run the script on a laptop and upload `videos/competition/` to Drive.

**Use:** analysis only. Don't redistribute clips (proposal Section 9). Broadcast footage is one fixed camera, usually front-diagonal, so expect more `stance_partial` flags than on the dual-view Mendeley set; that is a finding worth reporting, not a bug.
