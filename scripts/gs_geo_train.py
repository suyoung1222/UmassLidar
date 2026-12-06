#!/usr/bin/env python
"""3DGRUT training with geometric priors from the EE2023 photogrammetry (umass_lidar/gs_priors.py).

Runs inside the 3DGRUT venv (scripts/train_gs.py --geo starts it); everything else is 3DGRUT's Trainer3DGRUT, which
this script subclasses to add three loss terms to the photometric ones:

    below    sum_i a_i * max(0, DEM(x_i, y_i) - z_i - tau) / N_site   Gaussians may not sit below the bare-earth DEM
             (on near-nadir photos the splats otherwise sink the ground metres under the terrain, which a UGV camera
             sees as fog). Cheap: positions only, no rendering.
    depth    sum_p c_p * huber(log(D_p / a_p) - log(D_mvs,p)) / sum_p c_p   rendered ray distance vs the Metashape
             depth of the same photo (priors_<f>/), c = multi-view confidence; decays to depth_end x by the end
    opaque   sum_p c_p * (1 - a_p) / sum_p c_p   where MVS saw a surface, the render is opaque (one surface per ray)

Hydra overrides (all optional): +geo.below=0.1 +geo.tau=0.3 +geo.depth=0 +geo.depth_end=0.3 +geo.delta=0.003
+geo.opaque=0 +geo.priors=<dir> +geo.dem=<file>; a weight of 0 switches its term off (depth and opaque are off by
default; the full run used +geo.depth=1.0 +geo.opaque=0.05).
"""
import os
import sys
from pathlib import Path

GRUT = Path(__file__).resolve().parents[1] / "third_party/3dgrut"
sys.path.insert(0, str(GRUT))

import hydra                                    # noqa: E402
import numpy as np                              # noqa: E402
import torch                                    # noqa: E402
from omegaconf import DictConfig, OmegaConf     # noqa: E402

OmegaConf.register_new_resolver("int_list", lambda l: [int(x) for x in l])

# depth / opaque default off: on blue_wall the DEM hinge alone gave the best result (gaussian_splatting.md, section 4);
# switch them on with +geo.depth=1.0 +geo.opaque=0.05
DEFAULTS = dict(below=0.1, tau=0.3, depth=0.0, depth_end=0.3, delta=0.003, opaque=0.0, priors=None, dem=None)


def _huber(r, d):
    a = r.abs()
    return torch.where(a < d, 0.5 * r * r / d, a - 0.5 * d)


def make_trainer(conf):
    from threedgrut.trainer import Trainer3DGRUT
    from threedgrut.utils.logger import logger

    class GeoTrainer(Trainer3DGRUT):
        def __init__(self, conf):
            super().__init__(conf)
            user = conf.get("geo", None)
            g = dict(DEFAULTS, **(OmegaConf.to_container(user, resolve=True) if user is not None else {}))
            data = Path(conf.path)
            g["priors"] = Path(g["priors"] or data / f"priors_{conf.dataset.downsample_factor}")
            g["dem"] = Path(g["dem"] or data / "dem.npz")
            self.geo, self._geo_on, self._geo_step = g, False, 0
            self.priors = {}
            if g["depth"] > 0 or g["opaque"] > 0:
                for p in sorted(g["priors"].glob("*.npz")):
                    z = np.load(p)
                    self.priors[p.stem] = (torch.from_numpy(z["dist"].astype(np.float32)),
                                           torch.from_numpy(z["conf"]))
            self.dem = None
            if g["below"] > 0 and g["dem"].exists():
                z = np.load(g["dem"])
                self.dem = dict(h=torch.from_numpy(z["h"]).float().to(self.device)[None, None], res=float(z["res"]),
                                x0=float(z["x0"]), y0=float(z["y0"]))
            print(f"GEO settings {g} | depth priors for {len(self.priors)} photos | DEM "
                  f"{None if self.dem is None else tuple(self.dem['h'].shape[2:])}", flush=True)

        def run_train_iter(self, global_step, batch, profilers, metrics, conf):
            self._geo_on, self._geo_step = True, global_step
            try:
                return super().run_train_iter(global_step, batch, profilers, metrics, conf)
            finally:
                self._geo_on = False

        def _below(self):
            d, pos = self.dem, self.model.positions
            H, W = d["h"].shape[2:]
            gx = (pos[:, 0] - d["x0"]) / d["res"]
            gy = (pos[:, 1] - d["y0"]) / d["res"]
            inside = (gx >= 0) & (gy >= 0) & (gx <= W - 1) & (gy <= H - 1)
            if not inside.any():
                return pos.sum() * 0
            grid = torch.stack([gx[inside] / (W - 1) * 2 - 1, gy[inside] / (H - 1) * 2 - 1], -1)[None, None]
            ground = torch.nn.functional.grid_sample(d["h"], grid, align_corners=True)[0, 0, 0]
            a = self.model.get_density()[inside, 0]
            return (a * torch.relu(ground - pos[inside, 2] - self.geo["tau"])).mean()

        def get_losses(self, gpu_batch, outputs):
            losses = super().get_losses(gpu_batch, outputs)
            if not self._geo_on:
                return losses
            g, total = self.geo, losses["total_loss"]
            if self.dem is not None and g["below"] > 0:
                lb = g["below"] * self._below()
                total, losses["geo_below"] = total + lb, lb
            name = Path(self.train_dataset.image_paths[gpu_batch.frame_idx]).stem if gpu_batch.frame_idx >= 0 else None
            if name in self.priors:
                dist, conf = (t.to(self.device, non_blocking=True) for t in self.priors[name])
                alpha = outputs["pred_opacity"][0, ..., 0]
                pd = outputs["pred_dist"][0, ..., 0]
                if dist.shape != alpha.shape:
                    return dict(losses, total_loss=total)
                c = conf.float() / 255.0
                c = c * (dist > 0)
                sc = c.sum().clamp_min(1.0)
                if g["depth"] > 0:
                    frac = min(1.0, self._geo_step / max(1, self.conf.n_iterations))
                    w = g["depth"] * (1 - frac * (1 - g["depth_end"]))
                    dhat = pd / alpha.detach().clamp_min(1e-3)
                    r = torch.log(dhat.clamp_min(0.5)) - torch.log(dist.clamp_min(0.5))
                    m = c * (alpha.detach() > 0.05)
                    ld = w * (m * _huber(r, g["delta"])).sum() / m.sum().clamp_min(1.0)
                    total, losses["geo_depth"] = total + ld, ld
                if g["opaque"] > 0:
                    lo = g["opaque"] * (c * (1 - alpha)).sum() / sc
                    total, losses["geo_opaque"] = total + lo, lo
            losses["total_loss"] = total
            geo = {k: float(v.detach()) for k, v in losses.items() if k.startswith("geo_")}
            w = getattr(getattr(self, "tracking", None), "writer", None)
            if w is not None:
                for k, v in geo.items():
                    w.add_scalar(f"loss/{k}/train", v, self._geo_step)
            if self._geo_step % 500 == 0:
                print(f"GEO step {self._geo_step}: " + ", ".join(f"{k} {v:.4f}" for k, v in geo.items())
                      + f" | photometric total {float(losses['total_loss'].detach()) - sum(geo.values()):.4f}"
                      + f" | photo {name}", flush=True)
            return losses

    return GeoTrainer(conf)


@hydra.main(config_path=str(GRUT / "configs"), version_base=None)
def main(conf: DictConfig) -> None:
    from threedgrut.utils.logger import logger
    trainer = make_trainer(conf)
    try:
        trainer.run_training()
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user.")


if __name__ == "__main__":
    os.chdir(GRUT)
    main()
