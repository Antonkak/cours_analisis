"""Эталон для поиска концов реплик в TurnBench: общая разметка трёх аннотаторов.

Отрезки в TurnBench нарезаны по паузам, поэтому конец отрезка — ещё не конец реплики.
Правила те же, что в статье о TurnBench (arXiv:2608.25218) и её коде оценки:
- отрезок принимается, если хотя бы двое из трёх аннотаторов дали ему одну метку
  и их границы расходятся не больше чем на 0,2 с; граница — медиана;
- конец реплики (eot): после отрезка слово переходит к собеседнику, либо собеседник уже говорит,
  либо спикер больше не говорит;
- пауза внутри реплики (hold): тот же спикер продолжает сам. Пауза обрезается на спорном отрезке,
  на поддакивании или шуме самого спикера и на перебивании собеседника.
"""

from collections import defaultdict
from itertools import combinations
from statistics import median

ANNOTATORS = ("a", "b", "c")
SPEAKERS = (1, 2)
BOUNDARY_TOL_S = 0.2
START_GAP_S = 0.5

FINE_TO_CLASS = {
    "Normal Turn": "turn", "Strong Floor Hold": "turn", "Bounded Response": "turn",
    "Filler": "turn", "Overlap": "turn",
    "Floor-taking Competitive Interruption": "interruption",
    "Floor-taking Cooperative Interruption": "interruption",
    "Non-floor Taking Competitive Interruption": "failed_interruption",
    "Non-floor Taking Cooperative Interruption": "failed_interruption",
    "Acknowledgement Backchannel": "backchannel", "Continuer Backchannel": "backchannel",
    "Reaction Backchannel": "backchannel",
    "Laughter": "laughter", "Awkward Silence": "silence",
    "Non-Speech Noise": "noise", "Channel Bleed": "noise", "Speech, Non-Linguistic": "noise",
}
# Перебивание с перехватом слова — тоже реплика: спикер говорит и потом отдаёт слово.
FINE_TO_FLOOR = {k: "turn" for k, v in FINE_TO_CLASS.items() if v in ("turn", "interruption")}


def _agreed_group(group, anchor):
    """Наибольшая группа аннотаторов вместе с anchor, у которых совпали обе границы."""
    for size in range(len(group), 1, -1):
        for names in combinations(group, size):
            if anchor not in names:
                continue
            if all(max(v) - min(v) <= BOUNDARY_TOL_S
                   for v in ([group[n][1][k] for n in names] for k in (0, 1))):
                return names
    return ()


def _merge(spans):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def consensus(tracks, mapping):
    """tracks: {аннотатор: [событие]}. Возвращает общие отрезки (начало, конец, класс) и спорные (начало, конец)."""
    events = {n: [(e["start_s"], e["end_s"], mapping[e["label"]]) for e in tracks[n] if e["label"] in mapping]
              for n in ANNOTATORS}
    used, agreed = defaultdict(set), []
    for pos, anchor in enumerate(ANNOTATORS):
        for i, (start, end, label) in enumerate(events[anchor]):
            if i in used[anchor]:
                continue
            group = {anchor: (i, (start, end))}
            for other in ANNOTATORS[pos + 1:]:
                near = [(abs(s - start), j) for j, (s, _, lab) in enumerate(events[other])
                        if j not in used[other] and lab == label and abs(s - start) <= START_GAP_S]
                if near:
                    j = min(near)[1]
                    group[other] = (j, events[other][j][:2])
            names = _agreed_group(group, anchor)
            if names:
                agreed.append((round(median(group[n][1][0] for n in names), 4),
                               round(median(group[n][1][1] for n in names), 4), label))
                for n in names:
                    used[n].add(group[n][0])
    disputed = _merge((s, e) for n in ANNOTATORS for i, (s, e, _) in enumerate(events[n])
                      if i not in used[n] and not any(a < e and s < b for a, b, _ in agreed))
    return sorted(agreed), disputed


def build(row):
    """Эталон одного разговора: eot [(спикер, момент)], hold [(спикер, начало, конец)] и общие отрезки."""
    tracks = {s: {a: row[f"speaker_{s}_annotation_{a}"] or [] for a in ANNOTATORS} for s in SPEAKERS}
    floor = {s: consensus(tracks[s], FINE_TO_FLOOR) for s in SPEAKERS}
    fine = {s: consensus(tracks[s], FINE_TO_CLASS) for s in SPEAKERS}
    disputed = [d for view in (floor, fine) for s in SPEAKERS for d in view[s][1]]

    eot, hold = set(), set()
    for s in SPEAKERS:
        own, other = floor[s][0], floor[3 - s][0]
        for seg in own:
            end = seg[1]
            if any(o is not seg and o[0] < end < o[1] for o in own):
                continue
            next_own = min((o[0] for o in own if o[0] > end), default=float("inf"))
            next_other = min((o[0] for o in other if o[0] > end), default=float("inf"))
            if next_own == float("inf") or next_other < next_own or any(o[0] < end < o[1] for o in other):
                eot.add((s, end))
                continue
            cuts = [next_own]
            cuts += [a for a, b in disputed if a < next_own and b > end]
            cuts += [a for a, _, lab in fine[s][0] if lab != "turn" and end < a < next_own]
            cuts += [a for a, _, lab in fine[3 - s][0]
                     if lab in ("interruption", "failed_interruption") and end < a < next_own]
            if min(cuts) > end:
                hold.add((s, end, min(cuts)))
    return {"eot": sorted(eot), "hold": sorted(hold), "turns": {s: floor[s][0] for s in SPEAKERS},
            "events": {s: fine[s][0] for s in SPEAKERS}, "disputed": disputed}
