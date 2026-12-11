"""Summarize optimization traces and compare paired, lower-is-better distribution scores."""
import math
from statistics import fmean, median


def loss_summary(trace):
    values = [float(item) for item in trace]
    if len(values) < 10:
        raise ValueError("At least ten optimizer updates are required")
    if not all(math.isfinite(item) for item in values):
        return {"updates": len(values), "finite": False, "stable": False}
    window = len(values) // 10
    first = fmean(values[:window])
    last = fmean(values[-window:])
    return {
        "updates": len(values), "finite": True, "window": window,
        "first": first, "last": last, "median": median(values),
        "minimum": min(values), "maximum": max(values),
        "stable": last <= 1.05 * first,
    }


def compare_pair(trace_a, trace_b, distance_a, distance_b):
    if len(trace_a) != len(trace_b):
        raise ValueError("Paired versions must complete the same update budget")
    if any(not math.isfinite(x) or x < 0 for x in (distance_a, distance_b)):
        raise ValueError("Expected finite, nonnegative distribution distances")
    summary_a, summary_b = loss_summary(trace_a), loss_summary(trace_b)
    close = None
    if summary_a["finite"] and summary_b["finite"]:
        last_a, last_b = summary_a["last"], summary_b["last"]
        close = abs(last_a - last_b) / max((abs(last_a) + abs(last_b)) / 2, 1e-15)
    lower = min(distance_a, distance_b)
    gap = abs(distance_a - distance_b) / max(lower, 1e-15)
    return {
        "loss_A": summary_a, "loss_B": summary_b,
        "relative_tail_loss_gap": close,
        "tail_losses_close": close is not None and close <= .20,
        "distance_A": distance_a, "distance_B": distance_b,
        "relative_quality_gap": gap,
        "worse": ("A" if distance_a > distance_b else "B") if gap > 0 else None,
        "quality_gap_at_least_20pct": gap >= .20,
    }
