"""Twin -> USD: the textured visual tiles, the collision meshes and a root stage, cached in
assets/twin/<name>/usd/<variant>/ (rebuilt when a source file changes). Needs a running app (start_app) for pxr.

    visual.usdc              /Twin/Visual: every ground / structure tile + sky (GLB Y-up -> Z-up), UsdPreviewSurface
                             with the tile PNG next to the GLB (not copied), emissive: the baked colours render as
                             they are (unlit, as sim.set_baked_lighting does in Isaac Gym)
    collision_<mode>.usdc    /Twin/Collision: ground + structure meshes from scene.collision_meshes (the same
                             arrays Isaac Gym gets), static triangle-mesh colliders, friction 1, restitution 0,
                             purpose "guide" (not rendered)
    twin_<mode>.usda         root: /Twin with both referenced and a dome light for the robots (open it in the Isaac
                             Sim GUI; stage._render_settings sets the exposure the two constants below assume)
    manifest.json            source files' size / mtime per output, for the cache check

The visual ground has no 1.5 cm lift here (Isaac Gym needed it because it also draws the collision trimesh).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from ..scene import COLLISION_FILES, collision_meshes

VERSION = 4                       # bump to rebuild every cache after a format change
# Measured with stage._render_settings (linear tone mapping, ISO 100, f/1): emissive texture * EMISSIVE_SCALE renders
# as the texture's sRGB value (within 2 / 255), and an upward Lambertian surface under the dome renders as its albedo.
EMISSIVE_SCALE = 0.04
DOUBLE_SIDED_GAP_M = 0.004       # see _split_double_sided
DOME_INTENSITY = 48.0


def usd_dir(twin_dir):
    twin_dir = Path(twin_dir)
    return twin_dir.parent / "usd" / twin_dir.name


def tiles(twin_dir):
    """[(name, kind)] in twin_visual.urdf order; kind is ground / structure / sky."""
    names = re.findall(r'filename="([^"]+)\.glb"', (Path(twin_dir) / "twin_visual.urdf").read_text())
    return [(n, "sky" if n == "sky" else "ground" if n.startswith("g_") else "structure") for n in names]


def _stamp(paths):
    return {p.name: [p.stat().st_size, int(p.stat().st_mtime)] for p in paths if p.exists()}


def _new_stage(path):
    path.unlink(missing_ok=True)
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    return st


def _mesh(stage, path, V, F, uv=None, normals=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(V, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(F, np.int32).ravel()))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateDoubleSidedAttr(True)
    lo, hi = np.asarray(V).min(0), np.asarray(V).max(0)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    if uv is not None:
        st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
    if normals is not None:
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    return m


def _texture_material(stage, path, png_rel, emissive=False):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, f"{path}/st")
    rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, f"{path}/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(png_rel)
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    for w in ("wrapS", "wrapT"):
        tex.CreateInput(w, Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
    rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    if emissive:
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(EMISSIVE_SCALE, EMISSIVE_SCALE,
                                                                         EMISSIVE_SCALE, 1.0))
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _split_double_sided(V, F, uv):
    """(V, F, uv, vertex normals) ready for RTX. texture.write_glb(double_sided=True) stores every face twice, the second
    copy reversed, because Isaac Gym culls back faces. RTX culls nothing and emits light from front faces only, so
    the coincident copies would flicker between the texture and black; instead each copy moves DOUBLE_SIDED_GAP_M
    along its own front normal, and from either side the copy facing the camera is hit first (= back-face culling)."""
    import trimesh
    n = len(F)
    if n % 2 or not np.array_equal(F[n // 2:], F[:n // 2, ::-1]):
        return V, F, uv, trimesh.Trimesh(V, F, process=False).vertex_normals
    front = F[:n // 2]
    N = trimesh.Trimesh(V, front, process=False).vertex_normals
    d = DOUBLE_SIDED_GAP_M / 2
    V2 = np.concatenate([V + d * N, V - d * N])
    F2 = np.concatenate([front, front[:, ::-1] + len(V)])
    uv2 = None if uv is None else np.concatenate([uv, uv])
    return V2, F2, uv2, np.concatenate([N, -N])


def build_visual(twin_dir, out):
    import trimesh
    twin_dir = Path(twin_dir)
    st = _new_stage(out)
    root = UsdGeom.Xform.Define(st, "/Twin")
    st.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(st, "/Twin/Visual")
    UsdGeom.Scope.Define(st, "/Twin/Looks")
    nf = 0
    rel = Path("..") / ".." / twin_dir.name               # usd/<variant>/ -> <variant>/
    for name, kind in tiles(twin_dir):
        sc = trimesh.load(twin_dir / f"{name}.glb", force="scene", process=False)
        x = UsdGeom.Xform.Define(st, f"/Twin/Visual/{name}")
        x.AddRotateXOp().Set(90.0)                         # GLB Y-up -> Z-up (rpy 1.5708 0 0 in twin_visual.urdf)
        png = rel / f"{name}.png"
        if not (twin_dir / f"{name}.png").exists():          # texture only inside the GLB (the sky): write it out
            img = next(iter(sc.geometry.values())).visual.material.baseColorTexture
            (Path(out).parent / "textures").mkdir(exist_ok=True)
            img.save(Path(out).parent / "textures" / f"{name}.png")
            png = Path("textures") / f"{name}.png"
        mat = _texture_material(st, f"/Twin/Looks/{name}", str(png), emissive=True)
        for i, node in enumerate(sc.graph.nodes_geometry):
            T, gname = sc.graph[node]
            g = sc.geometry[gname]
            V = trimesh.transformations.transform_points(g.vertices, T)
            uv = getattr(g.visual, "uv", None)
            F = g.faces
            if kind == "sky":
                nrm = None
            else:
                V, F, uv, nrm = _split_double_sided(V, F, uv)
            m = _mesh(st, f"/Twin/Visual/{name}/m{i}", V, F, uv, nrm)
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
            if kind == "sky":
                m.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
            nf += len(g.faces)
    st.GetRootLayer().Save()
    return nf


def build_collision(twin_dir, meta, mode, out):
    st = _new_stage(out)
    root = UsdGeom.Xform.Define(st, "/Twin")
    st.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(st, "/Twin/Collision")
    pm = UsdShade.Material.Define(st, "/Twin/Collision/PhysicsMaterial")
    pa = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
    pa.CreateStaticFrictionAttr(1.0)
    pa.CreateDynamicFrictionAttr(1.0)
    pa.CreateRestitutionAttr(0.0)
    nf = 0
    for name, V, F in collision_meshes(twin_dir, meta, mode):
        m = _mesh(st, f"/Twin/Collision/{name}", V, F)
        m.CreatePurposeAttr(UsdGeom.Tokens.guide)
        p = m.GetPrim()
        UsdPhysics.CollisionAPI.Apply(p)
        UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr(UsdPhysics.Tokens.none)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(pm, UsdShade.Tokens.weakerThanDescendants, "physics")
        nf += len(F)
    st.GetRootLayer().Save()
    return nf


def build_root(out, visual, collision):
    st = _new_stage(out)
    root = UsdGeom.Xform.Define(st, "/Twin")
    st.SetDefaultPrim(root.GetPrim())
    root.GetPrim().GetReferences().AddReference(f"./{visual.name}")
    if collision is not None:
        root.GetPrim().GetReferences().AddReference(f"./{collision.name}")
    dome = UsdLux.DomeLight.Define(st, "/Twin/Dome")
    dome.CreateIntensityAttr(DOME_INTENSITY)
    dome.CreateColorAttr(Gf.Vec3f(1, 1, 1))
    dome.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)   # black background
    st.GetRootLayer().Save()


def ensure_twin_usd(twin_dir, meta, structure_collision="mesh", force=False):
    """Paths of the cached twin USD (built when missing or stale): dict(root, visual, collision).
    structure_collision: "mesh" / "voxel" / "none" (ground collision only) / None (no collision at all)."""
    from ..scene import structure_mode
    twin_dir = Path(twin_dir)
    d = usd_dir(twin_dir)
    d.mkdir(parents=True, exist_ok=True)
    man_path = d / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() and not force else {}
    if man.get("version") != VERSION:
        man = {"version": VERSION}

    def fresh(key, sources):
        return (d / key).exists() and man.get(key) == _stamp(sources)

    src_vis = [twin_dir / "twin_visual.urdf"] + [twin_dir / f"{n}.glb" for n, _ in tiles(twin_dir)]
    visual = d / "visual.usdc"
    if not fresh(visual.name, src_vis):
        t = time.time()
        nf = build_visual(twin_dir, visual)
        man[visual.name] = _stamp(src_vis)
        print(f"[usd] visual: {nf / 1e6:.2f} M faces, {len(src_vis) - 1} tiles -> {visual} ({time.time() - t:.0f} s)",
              flush=True)
    collision = None
    if structure_collision is not None:
        mode = structure_mode(structure_collision)
        root_dir = twin_dir.parent
        src_col = [root_dir / "ground.glb", root_dir / "ground.json", root_dir / "ground_semantic.npy",
                   root_dir / "ground_ground.npy", root_dir / "drivable_edits.json"]
        if mode != "none":
            src_col.append(twin_dir / COLLISION_FILES[mode])
        collision = d / f"collision_{mode}.usdc"
        if not fresh(collision.name, src_col):
            t = time.time()
            nf = build_collision(twin_dir, meta, mode, collision)
            man[collision.name] = _stamp(src_col)
            print(f"[usd] collision ({mode}): {nf / 1e6:.2f} M faces -> {collision} ({time.time() - t:.0f} s)",
                  flush=True)
    root = d / (f"twin_{collision.stem.split('_', 1)[1]}.usda" if collision else "twin_visual.usda")
    build_root(root, visual, collision)
    man_path.write_text(json.dumps(man, indent=1))
    return dict(root=root, visual=visual, collision=collision)
