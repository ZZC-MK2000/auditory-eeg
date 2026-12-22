"""Summarize attention scores with the listener as the unit of inference."""
import csv
import itertools

import numpy as np

from attention_data import OUT

METRICS = ("correct", "shifted_correct", "margin", "shifted_margin")
CONDITION = ("stage", "variant", "source", "protocol", "minutes", "seed")


def mean_interval(values):
    array = np.array(values)
    rng = np.random.default_rng(12341)
    boot = rng.integers(0, len(array), (20000, len(array)))
    return np.mean(array), *np.quantile(array[boot].mean(1), [.025, .975])


def read():
    for path in sorted(OUT.glob("*.csv")):
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                if "stage" in row and "score_cello" in row:
                    yield row


def group_rows(rows, fields):
    ordered = sorted(rows, key=lambda row: tuple(row.get(k, "") for k in fields))
    for key, group in itertools.groupby(ordered, key=lambda row: tuple(row.get(k, "") for k in fields)):
        yield dict(zip(fields, key, strict=True)), list(group)


def main():
    rows = list(read())
    if not rows:
        return
    same_audio_diagnostic(rows)
    rows.extend([dict(row, direction="combined") for row in rows if row["stage"] == "CI"])
    groups = []
    individuals = []
    for fields, group in group_rows(rows, (*CONDITION, "direction")):
        per_person = []
        for person, subject_rows in group_rows(group, ("person",)):
            keys = {(r["trial"], r["minute"], r["direction"]) for r in subject_rows}
            assert len(keys) == len(subject_rows)
            stats = {k: np.mean([float(row[k]) for row in subject_rows]) for k in METRICS}
            stats["correct_minus_shifted"] = stats["correct"] - stats["shifted_correct"]
            stats["margin_minus_shifted"] = stats["margin"] - stats["shifted_margin"]
            per_person.append(stats)
            individuals.append(dict(**fields, **person, decisions=len(keys), **stats))
        summary = dict(**fields, participants=len(per_person), decisions=len(group))
        for key in per_person[0]:
            mean, lo, hi = mean_interval([person[key] for person in per_person])
            summary.update({key: mean, key + "_lo": lo, key + "_hi": hi})
        groups.append(summary)
    for name, results in (("group_intervals.csv", groups), ("listener_results.csv", individuals)):
        with (OUT / name).open("w", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
    comparisons(individuals)


def same_audio_diagnostic(rows):
    measurements = []
    for fields, group in group_rows(rows, (*CONDITION, "direction", "trial", "minute")):
        class_scores = {0: [], 1: []}
        for row in group:
            value = float(row["score_clarinet"]) - float(row["score_cello"])
            class_scores[int(row["label"])].append(value)
        a = np.asarray(class_scores[0])
        b = np.asarray(class_scores[1])
        if len(a) != 4 or len(b) != 4:
            continue
        pairs = b[:, None] - a[None, :]
        measurements.append(dict(**fields, cello_instructions=len(a), clarinet_instructions=len(b),
                                 score_gap=float(b.mean() - a.mean()),
                                 opposite_instruction_concordance=float((pairs > 0).mean() + .5 * (pairs == 0).mean())))
    if measurements:
        with (OUT / "same_audio_instruction_control.csv").open("w", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=measurements[0])
            writer.writeheader()
            writer.writerows(measurements)


def comparisons(individuals):
    fields = (*CONDITION, "direction")
    conditions = {tuple(key.values()): {r["person"]: r for r in rows}
                  for key, rows in group_rows(individuals, fields)}
    deltas = []
    for key, score in conditions.items():
        stage, variant, source, protocol, minutes, seed, direction = key
        controls = [
            (stage, "ridge", "nh", protocol, minutes, "", direction),
            (stage, "ridge", "personal", protocol, minutes, "", direction),
        ]
        if variant == "separable":
            controls.append((stage, variant, "nh", protocol, minutes, seed, direction))
            if source in ("dtu_nh", "external_nh"):
                controls.append((stage, variant, f"nh_matched_{source.split('_')[0]}",
                                 protocol, minutes, seed, direction))
            if source == "external_nh":
                controls.append((stage, variant, "dtu_musicmatched_nh", protocol, minutes, seed, direction))
        if source == "nh" and variant.startswith("fusion_"):
            controls.append((stage, "fusion_ridge", source, protocol, minutes, "", direction))
        if source == "nh" and variant.startswith("trf_fusion_"):
            controls.append((stage, "trf_fusion_base", source, protocol, minutes, "", direction))
        if stage == "CI" and minutes == "4":
            controls.append((stage, "ridge", "personal", protocol, "8", "", direction))
        if stage == "CI" and source != "personal":
            controls.append((stage, variant, "personal", protocol, minutes, "", direction))
            if minutes == "4":
                controls.append((stage, variant, "personal", protocol, "8", "", direction))
        for control in dict.fromkeys(controls):
            if control not in conditions or control == key:
                continue
            baseline = conditions[control]
            assert score.keys() == baseline.keys()
            diff = [score[p]["correct"] - baseline[p]["correct"] for p in score]
            mean, lo, hi = mean_interval(diff)
            for (person, values), delta in zip(score.items(), diff, strict=True):
                summary = dict(zip(fields, key, strict=True))
                deltas.append(dict(**summary, baseline_variant=control[1], baseline_source=control[2],
                                   baseline_minutes=control[4], person=person, accuracy=values["correct"],
                                   baseline_accuracy=baseline[person]["correct"], delta=delta,
                                   paired_mean=mean, paired_lo=lo, paired_hi=hi))
    if deltas:
        with (OUT / "paired_results.csv").open("w", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=deltas[0])
            writer.writeheader()
            writer.writerows(deltas)


if __name__ == "__main__":
    main()
