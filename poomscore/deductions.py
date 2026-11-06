"""Deduction log: every point taken off carries a timestamp, a rule ID and the measurement behind it (Task 3)."""
import csv
import json
from dataclasses import asdict, dataclass, field
from typing import Optional

import yaml


@dataclass
class Deduction:
    rule_id: str
    points: float
    hold: int
    moves: list
    t_start: float           # seconds into the video
    t_end: float
    frame: int
    name: str
    measured: dict = field(default_factory=dict)
    expected: dict = field(default_factory=dict)
    camera: str = ''
    confidence: float = 1.0
    source: list = field(default_factory=list)
    note: str = ''

    @property
    def timestamp(self):
        m, s = divmod(self.t_start, 60)
        return f'{int(m)}:{s:05.2f}'


@dataclass
class Flag:
    """Something a human should look at that is NOT scored (e.g. a hold the aligner couldn't place)."""
    kind: str
    t_start: float
    frame: int
    note: str


def load_rules(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    rules = {r['id']: r for r in cfg['rules']}
    rules.update({r['id']: r for r in cfg.get('final_score', [])})
    return rules


class Log:
    def __init__(self, rules, video='', form=''):
        self.rules, self.video, self.form = rules, video, form
        self.deductions: list[Deduction] = []
        self.final_score_deductions: list[Deduction] = []
        self.flags: list[Flag] = []
        self.meta = {}

    def add(self, rule_id, hold, t_start, t_end, frame, measured=None, expected=None,
            camera='', confidence=1.0, note='', final=False):
        r = self.rules[rule_id]
        d = Deduction(rule_id, float(r['points']), hold['hold'], hold['moves'], round(t_start, 3),
                      round(t_end, 3), int(frame), r['name'], measured or {}, expected or {}, camera,
                      round(confidence, 2), list(r.get('source', [])), note)
        (self.final_score_deductions if final else self.deductions).append(d)
        return d

    def flag(self, kind, t_start, frame, note):
        self.flags.append(Flag(kind, round(t_start, 3), int(frame), note))

    @property
    def accuracy(self):
        return round(max(0.0, 4.0 - sum(d.points for d in self.deductions)), 2)

    def to_dict(self):
        return {'video': self.video, 'form': self.form, 'accuracy': self.accuracy,
                'accuracy_deducted': round(sum(d.points for d in self.deductions), 2),
                'final_score_deducted': round(sum(d.points for d in self.final_score_deductions), 2),
                'deductions': [asdict(d) | {'timestamp': d.timestamp} for d in self.deductions],
                'final_score_deductions': [asdict(d) | {'timestamp': d.timestamp}
                                           for d in self.final_score_deductions],
                'flags': [asdict(f) for f in self.flags], 'meta': self.meta}

    def save(self, stem):
        with open(stem + '.json', 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=float)
        with open(stem + '.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['timestamp', 't_start_s', 'frame', 'moves', 'rule_id', 'points', 'name',
                        'measured', 'expected', 'camera', 'confidence', 'source', 'note'])
            for d in sorted(self.deductions + self.final_score_deductions, key=lambda x: x.t_start):
                w.writerow([d.timestamp, d.t_start, d.frame, '/'.join(map(str, d.moves)), d.rule_id, d.points,
                            d.name, json.dumps(d.measured), json.dumps(d.expected), d.camera, d.confidence,
                            '; '.join(d.source), d.note])

    def table(self):
        lines = [f'{self.video} | {self.form} | Accuracy {self.accuracy:.1f} / 4.0',
                 f'{"time":>8}  {"move":<7} {"rule":<5} {"pts":>4}  what']
        for d in sorted(self.deductions, key=lambda x: x.t_start):
            lines.append(f'{d.timestamp:>8}  {"/".join(map(str, d.moves)):<7} {d.rule_id:<5} '
                         f'-{d.points:.1f}  {d.name}: {d.note}')
        for d in self.final_score_deductions:
            lines.append(f'{d.timestamp:>8}  {"-":<7} {d.rule_id:<5} -{d.points:.1f}  {d.name} (final score)')
        for fl in self.flags:
            lines.append(f'{fl.t_start:>7.2f}s  REVIEW  {fl.kind}: {fl.note}')
        return '\n'.join(lines)
