# The PoomScore scoring model (Dec 2026)

PoomScore is two layers. The rules layer finds mistakes and explains them; the learned layer turns what PoomScore
measured into the score a judging panel would give, and is tested against real panels.

```
video ─► pose (RTMPose-x, 26 points incl. heels and toes)
      ─► stops found and matched to the form's movement list (config/forms/)
      ─► RULES LAYER   stance length / width / knee, crane stance, direction, stops over 3 s, slow movements
                       → deductions, each with a timestamp, a movement number and a WT rule  (score.py)
      ─► FEATURES      rule results + motion: hand and foot speed, sharpness, kick height, rhythm of stops and
                       transitions, slow-movement timing, stance depth, balance                 (features.py)
      ─► LEARNED LAYER ridge regression → predicted panel Accuracy and Presentation             (model.py)
      ─► COMPARISON    against the 7-judge panel of the same performance                        (judges.py)
```

`python -m poomscore.worlds` runs it all on a clip list (`docs/competition_video.md`).

## Why two layers

- **The rules layer is the explanation.** Every point it takes off can be replayed on the video, which is the
  point of the project. It only checks what has been built so far (stances, direction, timing), not hands, kicks
  or kihap.
- **The learned layer measures how far that is from judging.** Judges also take off for hands and kicks, so the
  rules layer's 4.0 minus deductions will sit above the panel. The learned layer learns that gap from judged
  clips, and its weights show which measurements actually track the judges.
- **Presentation has no rule list** (speed and power, rhythm and tempo, expression of energy; USATKD slides
  61-64), so it is learned only, from motion features chosen to match those three criteria.

## How it is tested

- **Data:** World Championships clips with all 7 judges' scores read from the broadcast result graphic. Each row
  is one athlete performing one form.
- **Protocol:** leave-one-athlete-out cross-validation. Both forms of an athlete are held out together, so the
  model is never tested on someone it trained on. The penalty strength is chosen inside each training fold.
- **References it must beat:** predicting the average score of the training clips, and the rules layer alone.
- **Target:** the human yardstick. On 2,695 Nationals performances a single judge is 0.157 from the other judges'
  average on Accuracy. A model about that far from the panel is judging like one more judge. On the Worlds clips
  the same number is recomputed from their own panels and reported next to the model's error.
- **Minimum:** the learned layer is fitted only with 10+ judged performances from 3+ athletes; below that the
  report says so and only the rules-layer comparison is given.

## What the synthetic test shows (and doesn't)

`tests/test_worlds_pipeline.py` runs the whole pipeline on 12 synthetic clips with planted mistakes, one
calibrated camera each, and 7 simulated judges who also deduct 0.4 for things the rules layer can't see. The
rules layer alone is off by that 0.4; the learned layer removes the bias and beats both references. That shows
the machinery works. It says nothing about real judges, real broadcast video or Presentation, which is what the
Worlds clips are for.

## Limits

- Tens of clips support a handful of weights, not a deep network: ridge regression is the honest choice now.
- Presentation features are measured from 2D keypoints of one camera; speeds depend on the camera angle
  (normalised by torso length, not removed).
- The rules layer's slow-movement and double-step checks are review flags until checked on competition video.
