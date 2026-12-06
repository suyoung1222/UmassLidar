#!/usr/bin/env python
"""Train a Gaussian splatting model (3DGRUT, 3DGUT renderer + MCMC densification) on a dataset written by
scripts/export_gs_aerial.py, then export it (NuRec USDZ for Isaac Sim) and evaluate the hold-out photos.

Runs 3DGRUT in its own venv (scripts/setup_3dgrut.sh), so this script only needs the standard library:

    python scripts/train_gs.py data/gs/blue_wall_aerial --name bw_aerial_f4
    python scripts/train_gs.py data/gs/blue_wall_aerial --name bw_ppisp -- post_processing.method=ppisp
    python scripts/train_gs.py data/gs/blue_wall_aerial --name bw_geo --geo          # + DEM / MVS depth priors

Output: data/gs/runs/<name>/<dataset>-<timestamp>/
    ckpt_last.pt                checkpoint (Gaussians in the twin's local frame, metres)
    export_last_nurec.usdz      NuRec volume for Isaac Sim / Omniverse
    metrics.json                hold-out PSNR / SSIM / LPIPS (every --test-every-th photo is held out)
    ours_30000/renders/         hold-out renders, in the order of the held-out photos
Anything after "--" is passed to 3DGRUT as Hydra overrides (configs in third_party/3dgrut/configs).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRUT = ROOT / "third_party/3dgrut"


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="COLMAP-format dataset (scripts/export_gs_aerial.py output)")
    ap.add_argument("--name", required=True, help="experiment name -> data/gs/runs/<name>/")
    ap.add_argument("--config", default="apps/colmap_3dgut_mcmc.yaml", help="3DGRUT app config")
    ap.add_argument("--factor", type=int, default=4, help="image downsample factor (images_<factor>/ must exist)")
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--max-gaussians", type=int, default=3_000_000,
                    help="MCMC cap; keep >= the initial point count (export_gs_aerial.py prints it)")
    ap.add_argument("--test-every", type=int, default=8, help="hold out every n-th photo (0: train on all)")
    ap.add_argument("--export", choices=["nurec", "usd", "none"], default="nurec")
    ap.add_argument("--out", default=str(ROOT / "data/gs/runs"))
    ap.add_argument("--geo", action="store_true",
                    help="train with the photogrammetry priors (scripts/gs_geo_train.py: DEM + MVS depth losses; the "
                         "dataset needs export_gs_aerial.py --priors); tune them with -- +geo.depth=... etc.")
    a = ap.parse_args(argv)

    py = GRUT / ".venv/bin/python"
    if not py.exists():
        sys.exit(f"3DGRUT venv missing ({py}); run: bash scripts/setup_3dgrut.sh")
    data = Path(a.data).resolve()
    if not (data / f"images_{a.factor}").is_dir():
        sys.exit(f"{data}/images_{a.factor} missing; export with --factors {a.factor}")
    entry = str(ROOT / "scripts/gs_geo_train.py") if a.geo else "train.py"
    cmd = [str(py), entry, f"--config-name={a.config}", f"path={data}", f"out_dir={Path(a.out).resolve()}",
           f"experiment_name={a.name}", f"dataset.downsample_factor={a.factor}",
           f"dataset.test_split_interval={a.test_every}", f"n_iterations={a.iters}",
           f"strategy.add.max_n_gaussians={a.max_gaussians}"]
    if a.export != "none":
        cmd += ["export_usd.enabled=true", f"export_usd.format={'nurec' if a.export == 'nurec' else 'standard'}"]
    cmd += extra
    env = dict(os.environ)
    env.pop("CONDA_PREFIX", None)
    env["VIRTUAL_ENV"] = str(GRUT / ".venv")
    env["PATH"] = f"{GRUT / '.venv/bin'}:{env['PATH']}"      # slangc lives in the venv
    print("[gs] " + " ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd, cwd=GRUT, env=env))


if __name__ == "__main__":
    main()
