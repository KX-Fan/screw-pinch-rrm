"""Build one offline viewer. All curves are traced in the initial material label."""
from sections import compact, np, here
import json

data = json.loads((here / "results.json").read_text())
from test_results import measures

payload = {"ray": measures()}
for key in ("start", "smooth", "energy"):
    D = np.load(here / f"{key}_cuts.npz")
    a = data["reference"] if key == "start" else data[key]["checks"][-1]
    layers = []
    for i in [1, 2, 3, 5, *range(6, len(D["radii"]))]:
        points = D[f"curve{i}"]
        r = float(D["radii"][i])
        radius = np.linalg.norm(points, axis=1)
        # On exterior surfaces a point at fixed helical phase does not follow B.
        # Export the physical field-line coordinates separately from the mesh.
        trace = D[f"line{i}"].round(9).tolist() if r > 0.25 else None
        layers.append(
            dict(
                r=r,
                interval=[float(radius.min()), float(radius.max())],
                trace=trace,
                q=2 + 20 * max(r-.25,0.)**3,
                mesh=compact(points, 260).tolist(),
                ring=points.round(7).tolist(),
            )
        )
    payload[key] = dict(
        layers=layers,
        release=a["release"],
        force=a["force"],
        relative=a["relative"],
        grad=a.get("gradpeak", data["sampled_base_gradpeak"]),
        edge=D["r1"][int(D["edge1"])],
        profile=np.column_stack((D["r1"], D["p1"])).round(10).tolist(),
    )
template = (here / "viewer.template.html").read_text()
(here / "surfaces.html").write_text(
    template.replace(
        "@DATA@", json.dumps(payload, separators=(",", ":"), allow_nan=False)
    )
)
