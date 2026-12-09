"""PoomNet: the learned layer of PoomScore (plan: docs/ml_plan.md).

data.py      keypoints + hold tables -> per-frame tensors and labels, leave-one-form-out splits
augment.py   mirror, scale, rotation, noise, time-stretch, joint dropout
net.py       PoomNet, a spatio-temporal transformer with phase, stance and measurement heads
train.py     training loop and evaluation (python -m poomscore.nn.train)
baselines.py rule-based and gradient-boosting baselines on the same splits
"""
