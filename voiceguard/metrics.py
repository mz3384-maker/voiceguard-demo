"""Descriptive rates; errors excluded and counted explicitly."""
import math
import statistics


def wilson(successes, count):
    if not count:
        return None, None
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z*z/count
    center = (p + z*z/(2*count)) / denominator
    margin = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / denominator
    return max(0, center-margin), min(1, center+margin)


def summarize(rows, tuned=False):
    groups = {}
    for row in rows:
        key = (row['mode'], row['trial_label'], row.get('tuned_threshold') if tuned else row['primary_threshold'],
               row.get('spoof_threshold', '') if row['mode'] == 'protected' else '', row.get('spoof_model', '') or '')
        if tuned and row.get('tuned_threshold') in (None, ''):
            continue
        groups.setdefault(key, []).append(row)
    result = []
    for (mode, label, threshold, spoof_threshold, spoof_model), group in sorted(groups.items(), key=lambda item: str(item[0])):
        valid = [r for r in group if not r.get('error')]
        field = 'tuned_accepted' if tuned else 'primary_accepted'
        accepted = sum(str(r[field]).lower() == 'true' for r in valid)
        low, high = wilson(accepted, len(valid))
        result.append(dict(mode=mode, trial_label=label, threshold=threshold,
                           spoof_threshold=spoof_threshold, spoof_model=spoof_model,
                           valid=len(valid), errors=len(group)-len(valid), accepted=accepted,
                           acceptance_rate=accepted/len(valid) if valid else None,
                           wilson95_low=low, wilson95_high=high,
                           median_ms=statistics.median(float(r['total_ms']) for r in valid) if valid else None))
    return result
