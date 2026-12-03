"""Offscreen point-cloud renderer in the style of Potree, for presentation videos of sim runs.

The coloured point cloud is drawn as round, depth-scaled splats (no meshing, so no invented fill colours),
shaded with eye-dome lighting (EDL), over a textured ground underlay that hides the gaps between ground points.
Robot meshes (URDF visuals) are drawn in the same depth buffer, so trees and robots occlude each other.

    r = SplatRenderer(1920, 1080, ss=2)
    r.set_points(xyz, rgb)                          # local metres, uint8 colours
    r.add_ground(V, F, UV, image)                   # optional textured ground (one call per tile)
    h = r.add_mesh(*urdf_visual_mesh(urdf_path))    # robot
    img = r.render(look_at(eye, target), perspective(50, 16 / 9), meshes=[(h, model_matrix)])

Runs headless through EGL (moderngl); scripts/render_replay.py uses it to re-render a recorded run.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

# ---------------------------------------------------------------- camera maths (GL convention)


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """4x4 world->camera (GL: camera looks down -z, y up)."""
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-9:                       # looking along up: pick any side vector
        s = np.cross(f, (0.0, 1.0, 0.0))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def perspective(fovy_deg, aspect, near=0.1, far=5000.0):
    f = 1.0 / np.tan(np.radians(fovy_deg) / 2)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


def proj_from_K(K, w, h, near=0.05, far=5000.0):
    """GL projection of a pinhole camera with intrinsics K (OpenCV convention, row 0 = top of the image)."""
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    return np.array([[2 * fx / w, 0, 1 - 2 * cx / w, 0], [0, 2 * fy / h, 2 * cy / h - 1, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


def view_from_cv(T_wc):
    """GL view matrix of an OpenCV camera-to-world pose (x right, y down, z forward)."""
    return np.diag([1.0, -1.0, -1.0, 1.0]) @ np.linalg.inv(T_wc)


def project(P, view, proj, w, h):
    """World points (N, 3) -> pixel coordinates (N, 2) and a mask of points in front of the camera."""
    P = np.atleast_2d(np.asarray(P, np.float64))
    c = (proj @ view @ np.c_[P, np.ones(len(P))].T).T
    ok = c[:, 3] > 1e-6
    ndc = c[:, :2] / np.where(ok, c[:, 3], 1.0)[:, None]
    return np.c_[(ndc[:, 0] + 1) / 2 * w, (1 - ndc[:, 1]) / 2 * h], ok


def pose_matrix(xyz, quat_xyzw):
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = xyz
    return T


# ---------------------------------------------------------------- twin scene


def load_points(las_path, origin, max_points=None):
    import laspy
    f = laspy.read(str(las_path))
    xyz = np.c_[np.asarray(f.x) - origin[0], np.asarray(f.y) - origin[1], np.asarray(f.z) - origin[2]].astype("f4")
    rgb = np.c_[f.red, f.green, f.blue]
    rgb = (rgb >> 8 if rgb.max() > 255 else rgb).astype(np.uint8)
    if max_points and len(xyz) > max_points:
        k = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[k], rgb[k]
    return xyz, rgb


def outside_site(sem):
    """No-data cells connected to the map border (outside the site polygon)."""
    lab, _ = ndimage.label(sem == 3)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return np.isin(lab, edge[edge > 0])


def ground_tiles(twin_dir, sem, g, res):
    """The twin's textured ground tiles (g_*.glb, ~3 cm texels on pond), without faces outside the site and with
    the obstacle stubs (up to 0.6 m, for collision) lowered to the bare ground g: the points draw the obstacles."""
    import trimesh
    from .mesh import ZUP_TO_YUP
    outside = outside_site(sem)
    for f in sorted(Path(twin_dir).glob("g_*.glb")):
        m = trimesh.load(str(f), force="mesh")
        m.apply_transform(np.linalg.inv(ZUP_TO_YUP))
        img = np.asarray(m.visual.material.baseColorTexture.convert("RGB"))
        V = np.array(m.vertices)
        jx = np.clip((V[:, 0] / res).astype(int), 0, sem.shape[1] - 1)
        jy = np.clip((V[:, 1] / res).astype(int), 0, sem.shape[0] - 1)
        V[:, 2] = np.minimum(V[:, 2], g[jy, jx] + 0.05)
        c = m.vertices[m.faces].mean(1)
        ix = np.clip((c[:, 0] / res).astype(int), 0, sem.shape[1] - 1)
        iy = np.clip((c[:, 1] / res).astype(int), 0, sem.shape[0] - 1)
        F = m.faces[~outside[iy, ix]]
        if len(F):
            yield V, F, m.visual.uv, img


def ground_underlay(root, meta, stride=4, drop_m=0.03):
    """Fallback when the twin has no ground tiles: bare-ground grid (every stride-th cell) textured with
    map_base.png, without the no-data area outside the site."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    g, sem = np.load(root / "ground_ground.npy"), np.load(root / "ground_semantic.npy")
    res, (sx, sy) = meta["mesh_res"], meta["size_xy"]
    outside = outside_site(sem)
    gs, out_s = g[::stride, ::stride], outside[::stride, ::stride]
    ny, nx = gs.shape
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    x, y = jj * stride * res, ii * stride * res
    V = np.c_[x.ravel(), y.ravel(), gs.ravel() - drop_m]
    UV = np.c_[x.ravel() / sx, y.ravel() / sy]
    idx = np.arange(ny * nx).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    keep = ~(out_s[:-1, :-1] & out_s[:-1, 1:] & out_s[1:, :-1] & out_s[1:, 1:])
    F = np.r_[np.c_[a[keep], b[keep], d[keep]], np.c_[a[keep], d[keep], c[keep]]]
    img = np.asarray(Image.open(root / "map_base.png").convert("RGB"))
    return V, F, UV, img


def load_twin_scene(r, twin_dir, las, meta, ground=True, keep_ground_points=False, ground_band=0.3, max_points=None,
                    log=print):
    """Fill renderer r with a twin: coloured points (local metres) + the textured ground tiles of twin_dir
    (assets/twin/<name>/<variant>), the points within ground_band of the bare ground being replaced by the tiles
    (sharper from close by) unless keep_ground_points. Returns the number of points drawn."""
    twin_dir = Path(twin_dir)
    root = twin_dir.parent
    xyz, rgb = load_points(las, meta["origin"], max_points)
    g_bare, sem = np.load(root / "ground_ground.npy"), np.load(root / "ground_semantic.npy")
    res = meta["mesh_res"]
    if ground and not keep_ground_points:
        ix = np.clip((xyz[:, 0] / res).astype(int), 0, sem.shape[1] - 1)
        iy = np.clip((xyz[:, 1] / res).astype(int), 0, sem.shape[0] - 1)
        low = (xyz[:, 2] - g_bare[iy, ix] < ground_band) & ~outside_site(sem)[iy, ix]
        xyz, rgb = xyz[~low], rgb[~low]
        log(f"{low.sum() / 1e6:.1f} M ground points replaced by the textured ground")
    r.set_points(xyz, rgb)
    if ground:
        n_t = 0
        for tile in ground_tiles(twin_dir, sem, g_bare, res):
            r.add_ground(*tile); n_t += 1
        if not n_t:
            r.add_ground(*ground_underlay(root, meta))
    return len(xyz)


# ---------------------------------------------------------------- URDF visuals


def _origin(el):
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    o = el.find("origin") if el is not None else None
    if o is not None:
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in o.get("rpy", "0 0 0").split()]).as_matrix()
    return T


def urdf_visual_mesh(urdf_path):
    """All visual geometry of a URDF at zero joint angles, in the root link frame -> (V, N, C, F):
    vertices, vertex normals, vertex colours (float RGB) and faces. Meshes, boxes, cylinders and spheres."""
    import trimesh
    urdf_path = Path(urdf_path)
    root = ET.parse(urdf_path).getroot()
    named = {}
    for m in root.findall("material"):
        c = m.find("color")
        if c is not None:
            named[m.get("name")] = [float(v) for v in c.get("rgba").split()[:3]]
    parent_of = {j.find("child").get("link"): (j.find("parent").get("link"), _origin(j)) for j in root.findall("joint")}

    def link_T(name):
        T = np.eye(4)
        while name in parent_of:
            name, Tj = parent_of[name]
            T = Tj @ T
        return T

    parts = []
    for link in root.findall("link"):
        TL = link_T(link.get("name"))
        for vis in link.findall("visual"):
            g = vis.find("geometry")
            if g is None:
                continue
            if g.find("mesh") is not None:
                me = g.find("mesh")
                m = trimesh.load(str(urdf_path.parent / me.get("filename")), force="mesh")
                if me.get("scale"):
                    m.apply_scale([float(v) for v in me.get("scale").split()])
            elif g.find("box") is not None:
                m = trimesh.creation.box([float(v) for v in g.find("box").get("size").split()])
            elif g.find("cylinder") is not None:
                c = g.find("cylinder")
                m = trimesh.creation.cylinder(float(c.get("radius")), float(c.get("length")))
            elif g.find("sphere") is not None:
                m = trimesh.creation.icosphere(2, float(g.find("sphere").get("radius")))
            else:
                continue
            mat = vis.find("material")
            col = [0.6, 0.6, 0.6]
            if mat is not None:
                c = mat.find("color")
                col = [float(v) for v in c.get("rgba").split()[:3]] if c is not None else named.get(mat.get("name"), col)
            m.apply_transform(TL @ _origin(vis))
            parts.append((m, col))
    V, N, C, F, off = [], [], [], [], 0
    for m, col in parts:
        V.append(m.vertices); N.append(m.vertex_normals); F.append(m.faces + off)
        C.append(np.tile(col, (len(m.vertices), 1)))
        off += len(m.vertices)
    return (np.vstack(V).astype("f4"), np.vstack(N).astype("f4"), np.vstack(C).astype("f4"),
            np.vstack(F).astype("i4"))


# ---------------------------------------------------------------- shaders

_POINT_VS = """
#version 330
uniform mat4 proj; uniform mat4 mv; uniform float px_per_m; uniform float max_px; uniform float push;
in vec3 in_pos; in vec4 in_col;
out vec3 v_col; out float v_d;
void main() {
    vec4 pv = mv * vec4(in_pos, 1.0);
    v_d = -pv.z;
    gl_PointSize = clamp(px_per_m / max(v_d, 1e-3), 1.0, max_px);
    pv.z -= push * gl_PointSize * v_d / px_per_m;      // depth pass: push back by the splat radius
    gl_Position = proj * pv;
    v_col = in_col.rgb;
}"""
_POINT_FS = """
#version 330
uniform int accum;
in vec3 v_col; in float v_d;
layout(location = 0) out vec4 o_col; layout(location = 1) out float o_ld;
void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    float L = log2(v_d + 1.0);
    if (accum == 0) { o_col = vec4(v_col, 1.0); o_ld = L; return; }
    float w = exp(-3.0 * r2);                           // Gaussian weight: splat centres dominate
    o_col = vec4(v_col * w, w); o_ld = L * w;
}"""
_MESH_VS = """
#version 330
uniform mat4 mvp; uniform mat4 mv; uniform mat4 model;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col;
out vec3 v_col; out vec3 v_n; out float v_d;
void main() {
    v_d = -(mv * vec4(in_pos, 1.0)).z;
    v_n = mat3(model) * in_nrm; v_col = in_col;
    gl_Position = mvp * vec4(in_pos, 1.0);
}"""
_MESH_FS = """
#version 330
uniform vec3 sun;
in vec3 v_col; in vec3 v_n; in float v_d;
layout(location = 0) out vec4 o_col; layout(location = 1) out float o_ld;
void main() {
    float l = 0.45 + 0.65 * abs(dot(normalize(v_n), sun));
    o_col = vec4(v_col * l, 0.0); o_ld = log2(v_d + 1.0);
}"""
_GROUND_VS = """
#version 330
uniform mat4 mvp; uniform mat4 mv;
in vec3 in_pos; in vec2 in_uv;
out vec2 v_uv; out float v_d;
void main() { v_d = -(mv * vec4(in_pos, 1.0)).z; v_uv = in_uv; gl_Position = mvp * vec4(in_pos, 1.0); }"""
_GROUND_FS = """
#version 330
uniform sampler2D tex;
in vec2 v_uv; in float v_d;
layout(location = 0) out vec4 o_col; layout(location = 1) out float o_ld;
void main() { o_col = vec4(texture(tex, v_uv).rgb, 0.0); o_ld = log2(v_d + 1.0); }"""
_POST_VS = """
#version 330
out vec2 v_ndc;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    v_ndc = p; gl_Position = vec4(p, 0.0, 1.0);
}"""
_POST_FS = """
#version 330
uniform sampler2D t_col; uniform sampler2D t_ld; uniform sampler2D t_acc;
uniform float radius; uniform float strength; uniform float eps; uniform float fog_m;
uniform mat4 inv_vp; uniform vec3 eye;
uniform vec3 horizon; uniform vec3 zenith;
in vec2 v_ndc; out vec4 o;
void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    float L = texelFetch(t_ld, px, 0).r;
    vec4 acc = texelFetch(t_acc, px, 0);
    vec4 opq = texelFetch(t_col, px, 0);
    vec3 col = acc.a > 0.0 ? acc.rgb / acc.a : opq.rgb;
    bool is_pt = opq.a > 0.5;
    vec4 pf = inv_vp * vec4(v_ndc, 1.0, 1.0);
    vec3 dir = normalize(pf.xyz / pf.w - eye);
    vec3 sky = mix(horizon, zenith, pow(clamp(dir.z, 0.0, 1.0), 0.6));
    if (L == 0.0) { o = vec4(sky, 1.0); return; }
    vec2 offs[8] = vec2[](vec2(1, 0), vec2(-1, 0), vec2(0, 1), vec2(0, -1),
                          vec2(0.7071, 0.7071), vec2(-0.7071, 0.7071), vec2(0.7071, -0.7071), vec2(-0.7071, -0.7071));
    float sum = 0.0;
    ivec2 size = textureSize(t_ld, 0);
    for (int i = 0; i < 8; i++) {
        ivec2 q = clamp(px + ivec2(round(offs[i] * radius)), ivec2(0), size - 1);
        float Ln = texelFetch(t_ld, q, 0).r;
        // surfaces (ground, robots) do not shade themselves: no dark bands on ground seen at a grazing angle
        if (Ln != 0.0 && (is_pt || texelFetch(t_col, q, 0).a > 0.5)) sum += max(0.0, L - Ln - eps);
    }
    float shade = exp(-sum / 8.0 * 300.0 * strength);
    vec3 c = col * shade;
    if (fog_m > 0.0) c = mix(c, horizon, 1.0 - exp(-(exp2(L) - 1.0) / fog_m));
    o = vec4(c, 1.0);
}"""


def _mat(M):
    return np.asarray(M, np.float32).T.tobytes()      # numpy row-major -> GL column-major


class SplatRenderer:
    """Offscreen renderer; one instance per output size. ss = supersampling factor (render ss x larger, then
    area-downsample), which removes the aliasing of 1-pixel splats."""

    HORIZON = (0.80, 0.85, 0.90)
    ZENITH = (0.42, 0.60, 0.85)

    def __init__(self, width, height, ss=2, share=None):
        """share: another SplatRenderer whose GL context and scene (points, ground, meshes) this one reuses,
        for a second output size. (Two standalone contexts must not be mixed: GL draws into the current one.)"""
        import moderngl
        if share is not None:
            self.ctx = share.ctx
        else:
            try:
                self.ctx = moderngl.create_standalone_context(backend="egl")
            except Exception:                            # no EGL: fall back to the default (X) backend
                self.ctx = moderngl.create_standalone_context()
        ctx = self.ctx
        self.w, self.h, self.ss = width, height, ss
        W, H = width * ss, height * ss
        self.t_col = ctx.texture((W, H), 4)
        self.t_ld = ctx.texture((W, H), 1, dtype="f4")
        for t in (self.t_col, self.t_ld):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        depth = ctx.depth_renderbuffer((W, H))
        self.fbo = ctx.framebuffer([self.t_col, self.t_ld], depth)
        # blended splats: weighted colour sum of all splats within a splat radius of the front surface
        self.t_acc = ctx.texture((W, H), 4, dtype="f4")
        self.t_acc.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.fbo_acc = ctx.framebuffer([self.t_acc], depth)
        self.fbo_acc_clear = ctx.framebuffer([self.t_acc])
        self.out = ctx.framebuffer([ctx.renderbuffer((W, H), 4)])
        if share is not None:
            for k in ("p_pts", "p_mesh", "p_ground", "p_post", "vao_post", "scene"):
                setattr(self, k, getattr(share, k))
            return
        self.p_pts = ctx.program(vertex_shader=_POINT_VS, fragment_shader=_POINT_FS)
        self.p_mesh = ctx.program(vertex_shader=_MESH_VS, fragment_shader=_MESH_FS)
        self.p_ground = ctx.program(vertex_shader=_GROUND_VS, fragment_shader=_GROUND_FS)
        self.p_post = ctx.program(vertex_shader=_POST_VS, fragment_shader=_POST_FS)
        self.vao_post = ctx.vertex_array(self.p_post, [])
        self.scene = dict(pts=None, n_points=0, grounds=[], meshes=[])

    # ---------------------------------------------------------------- scene
    def set_points(self, xyz, rgb):
        """xyz (N, 3) local metres, rgb (N, 3) uint8."""
        rgba = np.empty((len(xyz), 4), np.uint8)
        rgba[:, :3], rgba[:, 3] = rgb, 255
        b_pos = self.ctx.buffer(np.ascontiguousarray(xyz, np.float32).tobytes())
        b_col = self.ctx.buffer(rgba.tobytes())
        self.scene["pts"] = self.ctx.vertex_array(self.p_pts, [(b_pos, "3f", "in_pos"), (b_col, "4f1", "in_col")])
        self.scene["n_points"] = len(xyz)

    def add_ground(self, V, F, UV, image):
        """Textured ground piece: V (N, 3), F (M, 3), UV (N, 2) with v = 0 at the bottom row of image (uint8 RGB)."""
        import moderngl
        img = np.ascontiguousarray(np.flipud(image))
        tex = self.ctx.texture((img.shape[1], img.shape[0]), 3, img.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.anisotropy = 8.0
        vb = self.ctx.buffer(np.c_[V, UV].astype("f4").tobytes())
        ib = self.ctx.buffer(np.asarray(F, "i4").tobytes())
        self.scene["grounds"].append((self.ctx.vertex_array(self.p_ground, [(vb, "3f 2f", "in_pos", "in_uv")], ib), tex))

    def add_mesh(self, V, N, C, F):
        vb = self.ctx.buffer(np.c_[V, N, C].astype("f4").tobytes())
        ib = self.ctx.buffer(np.asarray(F, "i4").tobytes())
        meshes = self.scene["meshes"]
        meshes.append(self.ctx.vertex_array(self.p_mesh, [(vb, "3f 3f 3f", "in_pos", "in_nrm", "in_col")], ib))
        return len(meshes) - 1

    # ---------------------------------------------------------------- render
    def render(self, view, proj, meshes=(), point_size_m=0.15, max_px=24.0, edl=1.0, edl_radius=1.4, edl_eps=0.03,
               fog_m=0.0, blend=True):
        """-> uint8 (h, w, 3) RGB. meshes: [(mesh handle, 4x4 model matrix)]. point_size_m: splat diameter in metres
        (max_px caps it close to the camera, before supersampling). edl_eps: log2-depth steps below this
        (about 2 % of the distance for 0.03) are not shaded, so neighbouring splats on a smooth surface get no outline.
        blend: Potree's "high quality" splats (depth pass pushed back by the splat radius, then a weighted average of
        every splat that passes), which turns overlapping discs close to the camera into a smooth surface."""
        import moderngl
        ctx, ss = self.ctx, self.ss
        fy_px = proj[1, 1] * self.h * ss / 2                # focal length in (supersampled) pixels
        self.fbo_acc_clear.clear(0.0, 0.0, 0.0, 0.0)          # (clear() binds that framebuffer)
        self.fbo.use()
        self.fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        ctx.disable(moderngl.CULL_FACE)
        vp = proj @ view
        sc = self.scene
        if sc["grounds"]:
            self.p_ground["mvp"].write(_mat(vp)); self.p_ground["mv"].write(_mat(view))
            self.p_ground["tex"].value = 0
            for vao, tex in sc["grounds"]:
                tex.use(0)
                vao.render(moderngl.TRIANGLES)
        sun = np.array([0.4, 0.3, 0.85]); sun /= np.linalg.norm(sun)
        for h, M in meshes:
            self.p_mesh["mvp"].write(_mat(vp @ M)); self.p_mesh["mv"].write(_mat(view @ M))
            self.p_mesh["model"].write(_mat(M)); self.p_mesh["sun"].value = tuple(sun)
            sc["meshes"][h].render(moderngl.TRIANGLES)
        if sc["pts"] is not None:
            pp = self.p_pts
            pp["proj"].write(_mat(proj)); pp["mv"].write(_mat(view))
            pp["px_per_m"].value = float(point_size_m * fy_px)
            pp["max_px"].value = float(max_px * ss)
            pp["push"].value = 0.5 * point_size_m if blend else 0.0   # splat radius in metres
            pp["accum"].value = 0
            sc["pts"].render(moderngl.POINTS)                  # opaque splats (blend: pushed-back depth)
            if blend:
                self.fbo_acc.use()
                self.fbo_acc.depth_mask = False
                ctx.enable(moderngl.BLEND)
                ctx.blend_func = moderngl.ONE, moderngl.ONE
                pp["push"].value, pp["accum"].value = 0.0, 1
                sc["pts"].render(moderngl.POINTS)
                ctx.disable(moderngl.BLEND)
                self.fbo_acc.depth_mask = True
        ctx.disable(moderngl.DEPTH_TEST)
        self.out.use()
        self.t_col.use(0); self.t_ld.use(1); self.t_acc.use(2)
        p = self.p_post
        p["t_col"].value, p["t_ld"].value, p["t_acc"].value = 0, 1, 2
        p["radius"].value, p["strength"].value, p["eps"].value, p["fog_m"].value = edl_radius * ss, edl, edl_eps, fog_m
        p["inv_vp"].write(_mat(np.linalg.inv(vp)))
        p["eye"].value = tuple(np.linalg.inv(view)[:3, 3])
        p["horizon"].value, p["zenith"].value = self.HORIZON, self.ZENITH
        self.vao_post.render(moderngl.TRIANGLES, vertices=3)
        img = np.frombuffer(self.out.read(components=3), np.uint8).reshape(self.h * ss, self.w * ss, 3)[::-1]
        if ss > 1:
            img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img)
