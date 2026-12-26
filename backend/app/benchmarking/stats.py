import math, statistics

def percentile(values, q):
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)

def summarize(samples):
    """Mean per metric; stdev of total time; percentiles only with 5+ samples."""
    keys = [k for k in samples[0] if samples[0][k] is not None]
    out = {k: statistics.mean(x[k] for x in samples) for k in keys}
    totals = [x["total_s"] for x in samples]
    out["total_s_stdev"] = statistics.stdev(totals) if len(totals) > 1 else None
    enough = len(totals) >= 5
    out["p50_s"] = percentile(totals, .5) if enough else None
    out["p95_s"] = percentile(totals, .95) if len(totals) >= 20 else None
    if "output_tokens" in samples[0]:  # aggregate rate, not a mean of ratios
        out["tokens_per_s"] = sum(x["output_tokens"] for x in samples) / sum(totals)
        out["requests_per_s"] = len(totals) / sum(totals)
    out["samples"] = len(samples)
    return out
