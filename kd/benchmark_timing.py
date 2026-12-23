"""Public algorithm runtime excludes setup and benchmark evaluation."""
import math

TIMING_PROTOCOL = "fit-only-v3"


def finalize_timing(row):
    """Use measured fit wall; preserve separate physical costs and unknowns."""
    fit = row.get("fit_seconds")
    measured = (not isinstance(fit, bool) and isinstance(fit, (int, float))
                and math.isfinite(fit) and fit >= 0)
    row.update(runtime=float(fit) if measured else None,
               runtime_semantics="fit_search_wall_only",
               timing_protocol_version=TIMING_PROTOCOL,
               end_to_end_wall_seconds=row.get("worker_elapsed_seconds"))
    return row
