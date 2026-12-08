"""Draw the README figures from the benchmark records in benchmarks/results/."""

import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

results = Path(__file__).resolve().parent / "results"
output = Path(__file__).resolve().parents[1] / "docs" / "_static"
recycling_record = results / "gpu" / "recycling.json"
memory_record = results / "bounded_adjoint.json"
precision_record = results / "gpu" / "mixed_precision_adjoint.json"
blue, orange, grey = "#2f6db5", "#d9822b", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(figure, name):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    buffer.seek(0)
    path = output / name
    Image.open(buffer).save(path, "WEBP", quality=85, method=6)
    print(f"wrote {path.name}: {path.stat().st_size} bytes")


print("Krylov recycling along a parameter scan")
steps = json.loads(recycling_record.read_text())["per_step"]
index = [row["step"] for row in steps]
figure, axis = plt.subplots(figsize=(5.2, 3.2))
axis.plot(index, [row["cold_gmres_iterations"] for row in steps], "o-", color=grey, label="cold GMRES")
axis.plot(index, [row["recycled_primal_iterations"] for row in steps], "o-", color=blue, label="recycled GCROT, primal")
axis.plot(index, [row["recycled_adjoint_iterations"] for row in steps], "s--", color=orange, label="recycled GCROT, adjoint")
axis.set_xlabel("parameter step")
axis.set_ylabel("Krylov iterations to rtol 1e-10")
axis.set_ylim(bottom=0)
axis.legend(frameon=False)
save(figure, "readme_recycling.webp")

print("Reverse-mode memory of a block-tridiagonal solve")
rows = json.loads(memory_record.read_text())["memory_scaling"]
blocks = [row["n_blocks"] for row in rows]
figure, axis = plt.subplots(figsize=(5.2, 3.2))
axis.loglog(blocks, [row["naive_temp_bytes"] / 1024 for row in rows], "o-", color=grey, label="taped elimination")
axis.loglog(blocks, [row["bounded_temp_bytes"] / 1024 for row in rows], "o-", color=blue, label="bounded-window adjoint")
axis.set_xlabel("number of blocks")
axis.set_ylabel("backward temporary memory (KiB)")
axis.legend(frameon=False)
save(figure, "readme_bounded_adjoint.webp")

print("Gradient accuracy of a float32 factorization")
rows = json.loads(precision_record.read_text())["gradient_accuracy"]
labels = [f"{row['dominance']:g}" for row in rows]
positions = range(len(rows))
figure, axis = plt.subplots(figsize=(5.2, 3.2))
axis.bar([p - 0.2 for p in positions], [row["implicit_bare_fp32"] for row in rows], 0.4, color=grey, label="float32 factor alone")
axis.bar([p + 0.2 for p in positions], [row["implicit_refined"] for row in rows], 0.4, color=blue, label="float32 factor + float64 refinement")
axis.set_yscale("log")
axis.set_ylim(1e-17, 1e-3)
axis.set_xticks(list(positions), labels)
axis.set_xlabel("diagonal dominance of the system")
axis.set_ylabel("relative gradient error")
axis.legend(frameon=False, loc="upper center", ncol=1)
save(figure, "readme_mixed_precision.webp")
