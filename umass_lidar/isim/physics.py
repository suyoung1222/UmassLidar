"""Isaac Sim physics robots with the same interface as the Isaac Gym ones (sim.WheeledRobot, uav.Quadrotor):
the skid-steer drive (rig.SkidSteer) and the rotor model (uav.RotorModel) are the shared numpy code, only reading the
state and writing wheel targets / body wrenches are Isaac Sim calls (isaacsim.core.prims tensor views).

Views are created at spawn and initialised by World.reset() (stage.open_twin(..., physics=True) world); call
PhysicsWorld.start() once every robot is spawned. Poses are read from PhysX (Fabric), not from USD, which is not
updated while the simulation runs.
"""
from __future__ import annotations

import numpy as np
from pxr import Usd, UsdGeom

from .. import rig
from ..sim_assets import robot_config
from ..uav import RotorModel
from .stage import USD_CAM_TO_CV, _set_xform

ROBOTS = "/World/Robots"


def _xyzw(q_wxyz):
    q = np.asarray(q_wxyz, np.float64)
    return np.array([q[1], q[2], q[3], q[0]])


def _usd_world(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


def robot_material(stage):
    """Friction 1 / restitution 0 on every robot shape, as Isaac Gym's default rigid shape properties (PhysX's default
    material is 0.5 / 0.5; the twin's collision has 1.0 too, see twin_usd.build_collision)."""
    path = f"{ROBOTS}/PhysicsMaterial"
    if not stage.GetPrimAtPath(path):
        from pxr import UsdPhysics, UsdShade
        m = UsdShade.Material.Define(stage, path)
        api = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        api.CreateStaticFrictionAttr(1.0)
        api.CreateDynamicFrictionAttr(1.0)
        api.CreateRestitutionAttr(0.0)
    from pxr import UsdShade
    return UsdShade.Material(stage.GetPrimAtPath(path))


def _reference(stage, usd, name, xyz, yaw):
    from pxr import UsdShade
    prim = stage.DefinePrim(f"{ROBOTS}/{name}", "Xform")
    prim.GetReferences().AddReference(str(usd))
    _set_xform(prim, xyz, rig.quat_to_R([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)]))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(robot_material(stage), UsdShade.Tokens.strongerThanDescendants,
                                                 "physics")
    return prim


class _Body:
    """Shared: base pose from the view, link offsets from the USD rest pose (fixed-joint links only)."""

    def link_offset(self, link):
        """4x4 base_link -> link, from the USD before the simulation starts (valid for links fixed to the base)."""
        base = self.stage.GetPrimAtPath(f"{self.path}/base_link")
        lk = self.stage.GetPrimAtPath(f"{self.path}/{link}")
        return np.linalg.inv(_usd_world(base)) @ _usd_world(lk)

    def link_path(self, link):
        return f"{self.path}/{link}"


class WheeledRobot(_Body):
    """Skid-steer articulation (velocity drives on every joint, wheel targets from rig.SkidSteer), as sim.WheeledRobot:
    damping max(20, 3 m) and a per-wheel effort of about the robot's weight at the rim."""

    def __init__(self, pw, usd, name, model, xy, yaw, h, res):
        from isaacsim.core.prims import Articulation
        self.pw, self.stage, self.name, self.cfg = pw, pw.stage, name, robot_config(model)
        self.drive = rig.SkidSteer(self.cfg, pw.dt)
        self.path = f"{ROBOTS}/{name}"
        _reference(self.stage, usd, name, (xy[0], xy[1], rig.ugv_spawn_z(h, res, xy, self.cfg)), yaw)
        self.art = Articulation(self.path, name=f"{name}_art")
        pw.add(self)

    def post_reset(self):
        a = self.art
        dofs = list(a.dof_names)
        self.is_left = np.array([n in self.cfg["left_wheels"] for n in dofs])
        self.is_right = np.array([n in self.cfg["right_wheels"] for n in dofs])
        self.mass = float(np.sum(a.get_body_masses()))
        n = len(dofs)
        a.set_gains(kps=np.zeros((1, n)), kds=np.full((1, n), max(20.0, self.mass * 3.0)))
        a.set_max_efforts(np.full((1, n), self.mass * 9.81 * self.cfg["wheel_radius"] * 1.0))
        a.set_solver_position_iteration_counts(np.array([6]))
        a.set_solver_velocity_iteration_counts(np.array([1]))
        self._tgt = np.zeros((1, n), np.float32)

    def state(self):
        """(pos xyz, quat xyzw, yaw, forward speed, yaw rate)"""
        self.pw.start()
        p, q = self.art.get_world_poses()
        lv, av = self.art.get_linear_velocities()[0], self.art.get_angular_velocities()[0]
        pos, quat = np.asarray(p[0], np.float64), _xyzw(q[0])
        yaw = rig.quat_yaw(quat)
        v = lv[0] * np.cos(yaw) + lv[1] * np.sin(yaw)
        return pos, quat, yaw, float(v), float(av[2])

    def command(self, v, w):
        wm = self.state()[4] if self.drive.feedback else None
        wl, wr = self.drive.wheel_speeds(v, w, wm)
        self._tgt[0] = np.where(self.is_left, wl, np.where(self.is_right, wr, 0.0))
        self.art.set_joint_velocity_targets(self._tgt)

    def reapply(self):
        pass


class Quadrotor(_Body):
    """Rigid quadrotor driven by uav.RotorModel wrenches (world frame, at the base link), as uav.Quadrotor."""

    def __init__(self, pw, usd, name, xyz, yaw, p):
        from isaacsim.core.prims import RigidPrim
        self.pw, self.stage, self.name, self.p = pw, pw.stage, name, p
        self.cfg = dict(camera_link=p["camera_link"], camera_xyz=list(p["camera_xyz"]))
        self.path = f"{ROBOTS}/{name}"
        _reference(self.stage, usd, name, xyz, yaw)
        self.body = RigidPrim(f"{self.path}/base_link", name=f"{name}_body", track_contact_forces=True)
        self.rotors = RotorModel(p, pw.dt)
        self._wrench = None
        pw.add(self)

    def post_reset(self):
        pass

    @property
    def f(self):
        return self.rotors.f

    def state(self):
        self.pw.start()
        p, q = self.body.get_world_poses()
        quat = _xyzw(q[0])
        R = rig.quat_to_R(quat)
        w = np.asarray(self.body.get_angular_velocities()[0], np.float64)
        return dict(pos=np.asarray(p[0], np.float64), quat=quat, R=R,
                    vel=np.asarray(self.body.get_linear_velocities()[0], np.float64), w_body=R.T @ w,
                    yaw=float(np.arctan2(R[1, 0], R[0, 0])))

    def apply_motors(self, f_cmd, state=None):
        s = state or self.state()
        F, tau = self.rotors.step(f_cmd, s["R"], s["vel"])
        self._wrench = (np.asarray(F, np.float32)[None], np.asarray(tau, np.float32)[None])
        self.reapply()

    def reapply(self):
        """External wrenches last one PhysX step; the control step (dt) is two of them."""
        if self._wrench is not None:
            self.body.apply_forces_and_torques_at_pos(forces=self._wrench[0], torques=self._wrench[1], is_global=True)

    def contact_force(self):
        return float(np.linalg.norm(self.body.get_net_contact_forces()[0]))


class PhysicsWorld:
    """The core World of a physics stage (stage.open_twin(..., physics=True)): robots register here; start() resets
    the world once (views initialised), step() advances one control step = two PhysX steps (as Isaac Gym's 2
    substeps), re-applying the UAV wrenches for the second one."""

    def __init__(self, W, dt):
        self.W, self.stage, self.world, self.dt = W, W.stage, W.physics, dt
        self.robots, self.started = [], False

    def add(self, robot):
        self.robots.append(robot)
        self.world.scene.add(robot.art if hasattr(robot, "art") else robot.body)

    def start(self):
        if not self.started:
            self.world.reset()
            for r in self.robots:
                r.post_reset()
            self.started = True

    def step(self):
        self.start()
        self.world.step(render=False)
        for r in self.robots:
            r.reapply()
        self.world.step(render=False)


class RobotCamera:
    """RGB-D on a robot link fixed to the base (D455 mount as the Isaac Gym backend). The optical pose comes from the
    PhysX base pose and the fixed link offset (USD is not updated during the simulation)."""

    def __init__(self, W, robot, pitch_down_deg=0.0, spec=None):
        from ..rig import D455
        from .stage import LINK_TO_USDCAM, Camera
        spec = spec or D455
        self.spec, self.robot = spec, robot
        link = robot.cfg["camera_link"]
        p = np.radians(pitch_down_deg)
        Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
        self.cam = Camera(W, f"{robot.link_path(link)}/d455_cam", spec["width"], spec["height"], spec["hfov"],
                          near=0.05, far=1500.0, depth=True)
        local = np.eye(4)
        local[:3, :3], local[:3, 3] = Ry @ LINK_TO_USDCAM, [0.015, 0.0, 0.0]
        self.cam.set_pose(local[:3, 3], local[:3, :3])
        self.base_to_cam = robot.link_offset(link) @ local
        self.K = rig.pinhole_K(spec)

    def read(self):
        sp, d = self.spec, self.cam._depth
        ok = np.isfinite(d) & (d >= sp["depth_min"]) & (d <= sp["depth_max"])
        return self.cam.image(), np.where(ok, d * 1000.0, 0).astype(np.uint16), float(ok.mean())

    def optical_pose(self):
        s = self.robot.state()
        pos, quat = (s[0], s[1]) if isinstance(s, tuple) else (s["pos"], s["quat"])
        B = np.eye(4)
        B[:3, :3], B[:3, 3] = rig.quat_to_R(quat), pos
        T = B @ self.base_to_cam
        T[:3, :3] = T[:3, :3] @ USD_CAM_TO_CV
        return T
