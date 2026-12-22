"""Score chronological prefixes. Only aggregate diagnostics leave the grader."""
import json
import math
from pathlib import Path
import socketserver

import numpy as np

ROOT = Path(__file__).resolve().parent
SOCKET = "/run/dynamics-feedback.sock"


def score(case, values, work, status, targets):
    """Use the longest uninterrupted prefix at each tolerance, including the budget boundary."""
    dt, end = case["dt_out"], case["t_max"]
    start = case["first_index"]
    n = round(end / dt) + 1 - start
    cap = case["budget"]
    scale = np.asarray(case["error_scale"])
    errors, costs = [], []
    for i, (t, prediction, spent) in enumerate(values):
        if spent > cap:
            status = "budget"
            break
        expected = (i + start) * dt
        if (i >= n or abs(t - expected) > 1e-8 or not math.isfinite(t)
                or not math.isfinite(spent) or spent < (costs[-1] if costs else 0)):
            status = "invalid"
            break
        prediction = np.asarray(prediction)
        if list(prediction.shape) != case["shape"] or not np.isfinite(prediction).all():
            status = "invalid"
            break
        errors.append(float(np.max(np.abs(prediction - targets[i]) / scale)))
        costs.append(spent)

    # A valid approximation must have made a metered computation by its final output.
    if errors and costs[-1] <= 0:
        status = "unmetered"
    tiers = []
    for tolerance in case["tolerances"]:
        count = next((i for i, e in enumerate(errors) if e > tolerance), len(errors))
        if not costs or costs[-1] <= 0:
            count = 0
        reach = (count + start - 1) * dt if count else 0.
        cost = costs[count-1] if count else 0.
        tiers.append(dict(tolerance=tolerance, reach=round(reach, 9), flops_at_reach=cost,
                          first_error_time=round((count+start)*dt, 9) if count < len(errors) else None))
    main = next(row for row in tiers if row["tolerance"] == case["eps"])
    return dict(case=case["id"], t_max=end, unit=case["unit"], status=status,
                samples=len(errors), expected=n, budget=cap, flops=work,
                passed=main["reach"] == end, first_index=start, dt_out=dt,
                cumulative_flops=costs,
                max_error=max(errors, default=None),
                worst_time=round((errors.index(max(errors)) + start) * dt, 9) if errors else None,
                **main, tiers=tiers)


def reward(scores):
    """Coverage has absolute priority. A cost bonus becomes available at full coverage."""
    coverage = sum(s["reach"]/s["t_max"] for s in scores) / len(scores)
    if any(s["reach"] != s["t_max"] for s in scores):
        return 0.9 * coverage
    used = sum(s["flops_at_reach"] for s in scores)
    limit = sum(s["budget"] for s in scores)
    return 1.0 - 0.1 / (1.0 + math.log10(limit / used))


if __name__ == "__main__":
    # The task image runs this small service under a different UID from the agent.
    # It has no network listener and accepts only plain data, never solver code.
    cases = {p.stem: json.loads(p.read_text()) for p in (ROOT / "cases").glob("*.json")}
    targets = {k: json.loads((ROOT / "references" / f"{k}.json").read_text()) for k in cases}

    history = Path("/logs/artifacts")
    history.mkdir(exist_ok=True, parents=True)

    class Feedback(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(10)
            req = json.loads(self.rfile.readline(2**20))
            k = req["case"]
            c = dict(cases[k], t_max=req["t_max"], budget=req["budget"])
            reply = score(c, req["values"], req["work"], req["status"], targets[k])
            entry = {field: reply[field] for field in ("case", "t_max", "status", "flops", "reach")}
            with (history / "trials.jsonl").open("a") as log:
                log.write(json.dumps(entry, allow_nan=False) + "\n")
            self.wfile.write(json.dumps(reply, allow_nan=False).encode() + b"\n")

    Path(SOCKET).unlink(missing_ok=True)
    with socketserver.UnixStreamServer(SOCKET, Feedback) as server:
        Path(SOCKET).chmod(0o666)
        server.serve_forever()
