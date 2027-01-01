"""Materialize the paper scripts' relative paths in a new directory."""
from pathlib import Path
import argparse
import json
import shutil

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("destination", type=Path)
parser.add_argument("--sources-only", action="store_true")
args = parser.parse_args()
target = args.destination.resolve()
if target.exists():
    raise SystemExit("Choose a new, empty destination.")
ignored = ["models", "__pycache__"]
if args.sources_only:
    ignored.extend(["results", "language_comparison", "figures"])
shutil.copytree(root, target,
                ignore=shutil.ignore_patterns(*ignored))
mapping = json.loads((root / "docs/source_layout.json").read_text())
for old, new in mapping.items():
    path = target / old
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / new, path)
# Restore the recorded driver names only in the generated replay tree.
# The canonical archive retains the standardized filenames.
for rel, new, old in (
    ("benchmarks/cart_numerics/cart_sparse_languages/rk2_ar/matlab/"
     "cart_matrix_sim.m", "cart_rk2_ar", "cart_matrix_sim"),
    ("benchmarks/cart_numerics/cart_sparse_languages/rk2_ar/matlab/"
     "bench_matrix_matlab.m", "cart_rk2_ar", "cart_matrix_sim"),
    ("benchmarks/cart_numerics/cart_sparse_languages/rk2_ar/matlab/"
     "test_matrix_matlab_ar.m", "cart_rk2_ar", "cart_matrix_sim"),
    ("benchmarks/cart_numerics/current_julia/benchmark_sequential.jl",
     "cart_sequential.jl", "SequentialCaRT.jl"),
    ("benchmarks/cart_numerics/current_r/benchmark_sequential.R",
     "cart_sequential.R", "sequential.R"),
):
    path = target / rel
    path.write_text(path.read_text().replace(new, old))

for name, model, source in (
    ("cart", "CaRT", "cart_ode.cpp"),
    ("cartplus", "CaRTPlus", "cartplus_continuous.cpp"),
):
    path = target / ("benchmarks/cart_numerics/cart_static/"
                     + name + "_static.cpp")
    text = path.read_text()
    text = text.replace("../" + model + "/" + source,
                        "../../../Native/models/" + model + "/"
                        + source)
    path.write_text(text)
path = target / "benchmarks/cart_numerics/current_sequential_python.py"
text = path.read_text()
text = text.replace("from cartplus_uniform_python import",
    "sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "
    "'Native/models/CaRTPlus'))\nfrom cartplus_uniform_python import")
path.write_text(text)
print("Created paper replay layout:", target)
