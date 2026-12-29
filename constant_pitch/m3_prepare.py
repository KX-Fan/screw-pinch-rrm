"""Prepare and audit the 60-harmonic input to the helical chart."""
from m3_verify import read, make, root, audit, check, hq, E0
import json
import numpy as np


def verify(a, name):
    (root / (name + ".json")).write_text(json.dumps(a, indent=2) + "\n")
    d = audit(name)
    hi = check(a, 40, 1280)
    d["checks"].append(hi)
    assert abs(hi["dW"] - hi["dW_check"]) < 1.0e-14
    assert abs(hi["release_J"] - d["checks"][-2]["release_J"]) < 0.0001
    assert max(hi[k] for k in ("div_err", "entropy_err", "mass_err", "flux_err")) < 1e-9
    assert min(np.diff(np.array(d["path"])[:, 1])) > 0
    ref = read("audit")["reference"]
    d.update(
        W0_J=ref["w_J"],
        W_J=ref["w_J"] - hi["release_J"],
        fraction_U0_pct=100 * hi["release_J"] / (E0 * ref["U"]),
        upper_J=read("bound")["upper_release"] * E0,
        components_J={k: E0 * hi[k] for k in ["dBr", "dBt", "dBz", "dB", "dU", "dW"]},
    )
    return d


def build():
    a = read("fine60")
    q = make(a, 8, 270)
    gd = a["guard"]
    g0 = hq.lower(q, np.array(a["coefficients"]), P=4096, sub=24)
    assert g0["S_lower"] > 0
    # Use the weaker bound when verifying the connecting path.
    sl = min(gd["S_lower"], g0["S_lower"])
    Xmax = a["kn"][-1]
    D = 1 + 0.25**2 * Xmax
    gd.update(
        M_lower_path=sl * (1 - 0.25**2 * Xmax) / (D * gd["j_upper"]), S_lower_path=sl
    )
    d = verify(a, "candidate")
    pk = dict(a, delta=1e-6)
    dp = verify(pk, "peak_candidate")
    assert dp["W_J"] < d["W_J"]
    (root / "peak_candidate_verification.json").write_text(
        json.dumps(dp, indent=2) + "\n"
    )
    np.savetxt(
        root / "peak_path.csv",
        dp["path"],
        delimiter=",",
        header="amplitude,release_J,magnetic_release_J,thermal_release_J",
        comments="",
    )


if __name__ == "__main__":
    build()
