"""3D scene of the Boulder Pickup window (Project 2): the MuJoCo capture drawn in the site frame (metres, z up).

Two looks, switchable at any time (the simulation is the same):

  plain     the MuJoCo geoms as they are (boxes, capsules), the 10 cm physics heightfield, a thrust arrow.
  detailed  the same geoms dressed: a gold-foil bus with solar-cell arrays, an antenna dish and thruster plumes
            (length ~ commanded thrust, pointing against it); a rough, darker boulder; the ground drawn from the
            real 5 cm Nightingale shape model (assets/tagsite_display.vtp, Project 1's close-up mesh) instead of the
            heightfield, which has stretched walls on cliffs (near the boulder the two agree within 10 cm for 94 %
            of the points); a low sun and the soft shadows of the spacecraft and the boulder (projected along the
            sun onto the ground: cheaper than a shadow pass, which also hid every see-through object); the Milky
            Way behind (Project 1's sky); the boulder's trail; and, once it is lifted, the keep-out layer (0.5 m
            above the ground) under it.

Only the drawing differs: physics, control and the plots are untouched.
"""

import numpy as np
import pyvista as pv

from app.scenes.base import geom_mesh, pose

SUN_DIR = np.array([0.48, -0.60, 0.64])  # towards the sun: from the camera's left, ~40 deg up (shadows to the side)
SUN_DIR /= np.linalg.norm(SUN_DIR)
H_MIN = 0.5  # keep-out height above the ground (m), as the safety filter
MAP_HALF = 10.0  # the terrain map / MuJoCo heightfield covers +-10 m around the boulder
TEAL, ORANGE = "#3fd0c0", "#f08a4b"


# -------------------------------------------------------------------------------------------- textures (procedural)
def _noise(shape, sigmas, seed):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    out = np.zeros(shape)
    for s, w in sigmas:
        n = gaussian_filter(rng.standard_normal(shape), s, mode="wrap")
        out += w * n / (n.std() + 1e-12)
    return out


def _gold_foil(n=512):
    """Crinkled multi-layer insulation: gold with soft creases and a few bright facets."""
    crease = _noise((n, n), [(3.0, 0.35), (9.0, 1.0), (24.0, 0.8)], 7)
    shade = np.clip(0.86 + 0.09 * crease, 0.6, 1.1)
    rgb = np.array([0.88, 0.68, 0.26])[None, None, :] * shade[..., None]
    rgb += 0.18 * np.clip(crease - 2.0, 0, None)[..., None]  # glints on the creases
    return pv.Texture((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def _solar_cells(cols=12, rows=4, px=40):
    """Dark blue cells with silver gaps and a thin frame (the panel is 6 m x 2 m: 12 x 4 cells)."""
    h, w = rows * px, cols * px
    img = np.zeros((h, w, 3))
    img[:] = (0.05, 0.08, 0.20)
    yy, xx = np.mgrid[0:h, 0:w]
    img += 0.05 * (yy / h)[..., None]  # a little sheen
    gap = (xx % px < 2) | (yy % px < 2) | (xx > w - 3) | (yy > h - 3)
    img[gap] = (0.62, 0.64, 0.68)
    finger = (xx % (px // 4) == 0) & ~gap  # the cells' fine conductor lines
    img[finger] = img[finger] * 0.5 + 0.5 * np.array([0.25, 0.28, 0.40])
    return pv.Texture((np.clip(img, 0, 1) * 255).astype(np.uint8))


# -------------------------------------------------------------------------------------------- meshes
def _textured_box(sx, sy, sz):
    """Box with per-face texture coordinates (half sizes)."""
    return pv.Cube(x_length=2 * sx, y_length=2 * sy, z_length=2 * sz, clean=False)


def _dish(radius=0.75, depth=0.22, n=40):
    disc = pv.Disc(inner=0.0, outer=radius, r_res=8, c_res=n).triangulate()
    p = disc.points.copy()
    p[:, 2] = depth * (p[:, 0] ** 2 + p[:, 1] ** 2) / radius**2
    disc.points = p
    return disc.compute_normals(auto_orient_normals=False, consistent_normals=True)


def _rock(mesh_data, seed=3):
    """The boulder's hull, subdivided and roughened (+-2 cm, visual only), with mottled vertex colours."""
    v, f = mesh_data
    m = pv.PolyData.from_regular_faces(np.asarray(v, float), np.asarray(f)).triangulate().clean()
    m = m.subdivide(2, "linear").clean()
    m = m.compute_normals(auto_orient_normals=True, split_vertices=False)
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((6, 3)) * np.array([[3.0], [5.0], [8.0], [12.0], [18.0], [25.0]])
    ph = rng.uniform(0, 2 * np.pi, 6)

    def bumps(P):
        b = sum(np.sin(P @ k[i] + ph[i]) / (i + 1) for i in range(6))
        return b / (np.abs(b).max() + 1e-9)

    m.points = m.points + 0.02 * bumps(m.points)[:, None] * m.point_data["Normals"]
    m = m.compute_normals(auto_orient_normals=True, split_vertices=True, feature_angle=35)
    shade = 0.84 + 0.12 * bumps(m.points) + 0.03 * rng.standard_normal(m.n_points)
    base = np.array([0.52, 0.48, 0.44])
    m.point_data["rgb"] = (np.clip(base[None, :] * shade[:, None], 0, 1) * 255).astype(np.uint8)
    return m


_GROUND = {}


def detailed_ground():
    """The 5 cm Nightingale shape model in the capture's site frame (the heightfield's axes and origin), with
    regolith colours: mottled albedo, slightly darker steep faces, fading to black at the model's edge."""
    if "mesh" in _GROUND:
        return _GROUND["mesh"]
    from scipy.interpolate import RegularGridInterpolator

    from core.assets import tagsite, tagsite_display_mesh
    from core.proximity.capture import SITE_XY

    s = tagsite()
    m = tagsite_display_mesh().copy()
    f = RegularGridInterpolator((s["xs"], s["xs"]), s["heights"])
    h0 = float(f([SITE_XY[1], SITE_XY[0]])[0])
    lo = (np.asarray(m.points) - s["origin"]) @ s["R"]
    lo -= np.array([SITE_XY[0], SITE_XY[1], h0])
    m.points = lo
    m = m.compute_normals(auto_orient_normals=False, consistent_normals=True, split_vertices=False)
    if np.mean(m.point_data["Normals"][:, 2]) < 0:  # outward = up: flip the faces (winding) and the normals together
        m = m.flip_faces().compute_normals(auto_orient_normals=False, consistent_normals=True, split_vertices=False)
    n = m.point_data["Normals"]
    P = m.points
    rng = np.random.default_rng(11)
    albedo = np.zeros(len(P))
    for wl, w in [(0.35, 0.25), (0.9, 0.35), (2.5, 0.45), (7.0, 0.5)]:
        for _ in range(3):
            d = rng.standard_normal(2)
            d /= np.linalg.norm(d)
            albedo += w * np.sin((P[:, :2] @ d) * 2 * np.pi / wl + rng.uniform(0, 2 * np.pi))
    albedo = 1.0 + 0.07 * albedo / np.abs(albedo).max() + 0.025 * rng.standard_normal(len(P))
    steep = np.clip(1.0 - n[:, 2], 0, 1)
    x0, y0, x1, y1 = P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()
    edge = np.minimum.reduce([P[:, 0] - x0, x1 - P[:, 0], P[:, 1] - y0, y1 - P[:, 1]])
    fade = np.clip(edge / 7.0, 0, 1) ** 1.3
    base = np.array([0.55, 0.52, 0.48])
    rgb = base[None, :] * (albedo * (1.0 - 0.22 * steep) * fade)[:, None]
    m.point_data["rgb"] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    _GROUND["mesh"] = m
    return m


def _unit_plume(peak):
    """Cone with its apex at the origin opening along +x, length 1, base radius 1 (scaled per frame); its opacity
    fades from `peak` at the nozzle to 0 at the tail."""
    c = pv.Cone(center=(0.5, 0, 0), direction=(-1, 0, 0), height=1.0, radius=1.0, resolution=28, capping=False)
    c = c.subdivide(2, "linear")
    c["a"] = peak * np.clip(1.0 - c.points[:, 0], 0, 1) ** 1.4
    return c


def _rot_x_to(d):
    """Rotation taking +x to the unit vector d."""
    x = np.array([1.0, 0, 0])
    v = np.cross(x, d)
    c = float(x @ d)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


# -------------------------------------------------------------------------------------------- scene
class PickupScene:
    """Draws a PickupCapture in a PyVista plotter; build() once per capture, update() every frame."""

    NOZZLES = np.array([[sx * 0.95, sy * 0.95, -1.40] for sx in (-1, 1) for sy in (-1, 1)])  # bus frame

    def __init__(self, plotter, detailed=True, bg="#0b0c10"):
        self.pl = plotter
        self.detailed = detailed
        self.bg = bg
        self.sky = None
        self.cap = None

    # ------------------------------------------------------------------ build
    def set_detailed(self, on):
        if on != self.detailed:
            self.detailed = on
            if self.cap is not None:
                self.build(self.cap)

    def build(self, cap):
        self.cap = cap
        pl = self.pl
        pl.clear()
        pl.remove_all_lights()
        self.geom_actors = {}
        self._shadow_key = None
        self.extras = []  # (actor, local matrix) carried with the bus
        self.arrow = None
        self.plumes = []
        self.trail_pts = []
        self._trail_t = -1e9
        self._keepout_at = None
        self.mesh = cap.boulder_mesh_data()
        if self.detailed:
            self._build_detailed()
        else:
            self._build_plain()
        pl.camera.position = (-16.0, -22.0, 16.0)
        pl.camera.focal_point = (0.0, 0.0, 3.0)
        pl.camera.up = (0.0, 0.0, 1.0)
        pl.camera.view_angle = 30.0

    def _build_plain(self):
        from core.proximity.capture import _hfield

        pl = self.pl
        pl.set_background(self.bg)
        self._sky_shown(False)
        g, Z = _hfield()
        X, Y = np.meshgrid(g, g)
        terrain = pv.StructuredGrid(X, Y, Z)
        terrain["height"] = Z.ravel(order="F")
        pl.add_mesh(terrain, cmap="gray", clim=(Z.min() - 1, Z.max() + 1), show_scalar_bar=False, smooth_shading=True,
                    ambient=0.25, diffuse=0.8)
        pl.add_light(pv.Light(light_type="headlight", intensity=0.5))
        pl.add_light(pv.Light(position=(30, -20, 40), focal_point=(0, 0, 0), intensity=0.9))

    def _build_detailed(self):
        pl = self.pl
        pl.set_background("black")
        if self.sky is None:
            try:
                from app.scenes.sky import SkyLayer

                self.sky = SkyLayer(pl, frame=_sky_frame(), half=True)
            except Exception:  # no sky assets: plain black
                self.sky = None
        self._sky_shown(True)
        pl.add_mesh(detailed_ground(), scalars="rgb", rgb=True, smooth_shading=True, ambient=0.14, diffuse=1.0,
                    specular=0.04, name="ground")
        sun = pv.Light(position=tuple(80 * SUN_DIR), focal_point=(0, 0, 0), color="#fff4e6", intensity=1.3,
                       light_type="scene light")
        sun.positional = False
        fill = pv.Light(position=(40, 50, 25), focal_point=(0, 0, 0), color="#9db8ff", intensity=0.22,
                        light_type="scene light")
        fill.positional = False
        pl.add_light(sun)
        pl.add_light(fill)
        self.tex_gold = _gold_foil()
        self.tex_cells = _solar_cells()
        # plumes: a bright core inside a wider glow, one pair per nozzle (hidden while the thrust is ~0)
        for _ in self.NOZZLES:
            core = pl.add_mesh(_unit_plume(0.95), scalars="a", cmap=["#fff6dc", "#fff6dc"], opacity="a",
                               lighting=False, show_scalar_bar=False)
            glow = pl.add_mesh(_unit_plume(0.45), scalars="a", cmap=["#ffa14a", "#ffa14a"], opacity="a",
                               lighting=False, show_scalar_bar=False)
            for a in (core, glow):
                _decor(a)
                a.SetVisibility(False)
                a.GetProperty().SetBackfaceCulling(False)
            self.plumes.append((core, glow))

    def _sky_shown(self, on):
        """Stars behind the scene (detailed) or the plain background colour. Once the sky layer exists it is layer 0,
        the only renderer that clears the colour buffer, so it keeps drawing in the plain look too (with its stars
        hidden): switched off, nothing would clear the view, and every frame would be painted over the last."""
        sky = self.sky
        if sky is None:
            return
        ren = sky.ren
        props = ren.GetViewProps()
        props.InitTraversal()
        items = [props.GetNextProp() for _ in range(props.GetNumberOfItems())]
        if on:
            ren.SetBackground(0.0, 0.0, 0.0)
            for p, vis in getattr(self, "_sky_vis", []):
                p.SetVisibility(vis)
            self._sky_vis = []
        else:
            ren.SetBackground(*pv.Color(self.bg).float_rgb)
            if not getattr(self, "_sky_vis", []):
                self._sky_vis = [(p, p.GetVisibility()) for p in items]
            for p in items:
                p.SetVisibility(False)
        ren.DrawOn()

    def _geom_actor(self, name, gtype, size, rgba):
        """Actor (and bus extras) for one MuJoCo geom, in its own frame."""
        pl = self.pl
        if not self.detailed:
            mesh = geom_mesh(gtype, size, self.mesh)
            if mesh is None:
                return None
            return pl.add_mesh(mesh, color=tuple(float(x) for x in rgba[:3]), smooth_shading=True, ambient=0.2,
                               diffuse=0.9, specular=0.3)
        if name == "bus":
            a = pl.add_mesh(_textured_box(*size[:3]), texture=self.tex_gold, ambient=0.08, diffuse=0.85,
                            specular=0.55, specular_power=22)
            top = size[2]
            mast = pv.Cylinder(center=(-0.45, 0.35, top + 0.25), direction=(0, 0, 1), radius=0.05, height=0.5)
            dish = _dish().translate((-0.45, 0.35, top + 0.5), inplace=False)
            feed = pv.Cylinder(center=(-0.45, 0.35, top + 0.78), direction=(0, 0, 1), radius=0.04, height=0.4)
            deck = pv.Box(bounds=(-size[0] + 0.05, size[0] - 0.05, -size[1] + 0.05, size[1] - 0.05, top, top + 0.04))
            star = pv.Box(bounds=(0.55, 0.85, -0.85, -0.55, top + 0.04, top + 0.22))  # star tracker
            for mesh, kw in [(deck, dict(color="#d9d6cf", specular=0.2)),
                             (mast, dict(color="#b9bcc2", specular=0.5)),
                             (dish, dict(color="#f2f0ea", specular=0.35, specular_power=12)),
                             (feed, dict(color="#8d9096", specular=0.5)),
                             (star, dict(color="#2b2d31", specular=0.6))]:
                ex = pl.add_mesh(mesh, smooth_shading=True, ambient=0.1, diffuse=0.85, **kw)
                ex.GetProperty().SetBackfaceCulling(False)
                self.extras.append(ex)
            for p in self.NOZZLES:
                nz = pv.Cone(center=p + np.array([0, 0, -0.06]), direction=(0, 0, 1), height=0.18, radius=0.09,
                             resolution=16)
                self.extras.append(pl.add_mesh(nz, color="#3a3b3f", specular=0.6, ambient=0.1))
            return a
        if name.startswith("array"):
            panel = _textured_box(*size[:3])
            a = pl.add_mesh(panel, texture=self.tex_cells, ambient=0.06, diffuse=0.75, specular=0.75,
                            specular_power=60)
            return a
        if name == "boulder":
            return pl.add_mesh(_rock(self.mesh), scalars="rgb", rgb=True, smooth_shading=True, ambient=0.12,
                               diffuse=0.95, specular=0.05)
        mesh = geom_mesh(gtype, size, self.mesh)
        if mesh is None:
            return None
        if name in ("palm",) or name.startswith("pad"):
            return pl.add_mesh(mesh, color="#e8862e", smooth_shading=True, ambient=0.1, diffuse=0.85, specular=0.4,
                               specular_power=25)
        return pl.add_mesh(mesh, color="#c9ccd2", smooth_shading=True, ambient=0.08, diffuse=0.8, specular=0.7,
                           specular_power=40)

    # ------------------------------------------------------------------ per frame
    def update(self, cap, F_max, lifted=False):
        """Move every actor to the simulation's poses; plumes / arrow from the commanded thrust."""
        bus_R = bus_p = None
        for name, gtype, size, rgba, p, R in cap.poses():
            a = self.geom_actors.get(name, "new")
            if a == "new":
                a = self._geom_actor(name, gtype, size, rgba)
                self.geom_actors[name] = a
            if a is None:
                continue
            a.user_matrix = pose(R=R, p=p)
            if name == "bus":
                bus_R, bus_p = R, p
        if bus_R is not None:
            M = pose(R=bus_R, p=bus_p)
            for ex in self.extras:
                ex.user_matrix = M
        F = np.asarray(getattr(cap, "_F_cmd", np.zeros(3)), float)
        n = float(np.linalg.norm(F))
        if self.detailed:
            self._plumes(F, n, F_max, bus_R, bus_p)
            self._trail(cap)
            self._keepout(cap, lifted)
            self._shadows(cap)
        else:
            self._arrow(F, n, F_max, cap)

    def _arrow(self, F, n, F_max, cap):
        if self.arrow is not None:
            self.pl.remove_actor(self.arrow)
            self.arrow = None
        if n > 1e-6:
            bus = cap.data.qpos[0:3]
            self.arrow = self.pl.add_mesh(pv.Arrow(start=bus + np.array([0, 0, 1.6]), direction=F / n,
                                                   scale=2.5 * n / F_max), color=ORANGE)

    def _plumes(self, F, n, F_max, R, p):
        if R is None:
            return
        on = n > 0.02 * F_max
        d = -F / n if n > 0 else np.array([0, 0, -1.0])  # exhaust against the force
        L = 0.35 + 2.6 * min(n / F_max, 1.2)
        Rd = _rot_x_to(d)
        for i, (core, glow) in enumerate(self.plumes):
            base = p + R @ self.NOZZLES[i] + np.array([0, 0, -0.12])
            for a, ln, w in ((core, 0.7 * L, 0.05 + 0.04 * L), (glow, L, 0.13 + 0.10 * L)):
                M = np.eye(4)
                M[:3, :3] = Rd @ np.diag([ln, w, w])
                M[:3, 3] = base
                a.user_matrix = M
                a.SetVisibility(on)

    def _trail(self, cap):
        if not getattr(cap, "attached", False):
            return
        if cap.t - self._trail_t < 4.0:
            return
        self._trail_t = cap.t
        b = cap.data.xpos[cap.boulder_id].copy()
        if self.trail_pts and np.linalg.norm(b - self.trail_pts[-1]) < 0.02:
            return
        self.trail_pts.append(b)
        if len(self.trail_pts) >= 2:
            _decor(self.pl.add_mesh(pv.Spline(np.array(self.trail_pts), max(2, 3 * len(self.trail_pts))) if
                                    len(self.trail_pts) >= 4 else pv.lines_from_points(np.array(self.trail_pts)),
                                    color=TEAL, line_width=3, opacity=0.85, lighting=False, name="trail",
                                    render_lines_as_tubes=False, reset_camera=False))

    def _keepout(self, cap, lifted):
        if not lifted:
            if self._keepout_at is not None:
                self.pl.remove_actor("keepout")
                self._keepout_at = None
            return
        b = cap.data.xpos[cap.boulder_id]
        if self._keepout_at is not None and np.linalg.norm(b[:2] - self._keepout_at) < 0.25:
            return
        self._keepout_at = b[:2].copy()
        r = 4.5
        gx, gy = (np.linspace(max(c - r, -MAP_HALF), min(c + r, MAP_HALF), 61) for c in b[:2])  # within the map
        X, Y = np.meshgrid(gx, gy)
        Z = cap.terrain_height(X.ravel(), Y.ravel()).reshape(X.shape) + H_MIN
        sheet = pv.StructuredGrid(X, Y, Z).extract_surface(algorithm="dataset_surface")
        rr = np.hypot(sheet.points[:, 0] - b[0], sheet.points[:, 1] - b[1]) / r
        # fades out over the last metre of the physics map (the drawn ground goes on past it): no hard straight edge
        edge = MAP_HALF - np.max(np.abs(sheet.points[:, :2]), axis=1)
        sheet["op"] = np.clip(0.30 * (1 - rr**2), 0, 1) * np.clip(edge / 1.0, 0, 1)
        _decor(self.pl.add_mesh(sheet, scalars="op", cmap=["#ff6a50", "#ff6a50"], opacity="op", lighting=False,
                                name="keepout", show_scalar_bar=False, reset_camera=False))

    # ------------------------------------------------------------------ soft shadows (projected along the sun)
    def _shadow_points(self, cap):
        """Sample points of the spacecraft (bus + arrays) and of the boulder (+ palm), in the site frame."""
        craft, rock = [], []
        for name, gtype, size, rgba, p, R in cap.poses():
            if gtype == 6:  # box corners
                c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * size[:3]
            elif gtype in (3, 5):  # capsule / cylinder: its axis ends, fattened
                r, h = size[0], size[1]
                c = np.array([[dx * r, dy * r, dz * h] for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)])
            elif gtype == 7:
                c = np.asarray(self.mesh[0], float)
            else:
                continue
            P = p + c @ R.T
            (rock if name in ("boulder", "palm") or name.startswith(("pad", "finger")) else craft).append(P)
        return np.vstack(craft), np.vstack(rock)

    def _project(self, cap, P):
        """Points moved along the sun's rays onto the ground (fixed-point steps on the heightfield; the ray length
        is capped, so a shadow past the map's edge cannot run away)."""
        s = SUN_DIR
        t = np.zeros(len(P))
        for _ in range(3):
            q = P - t[:, None] * s
            z = cap.terrain_height(q[:, 0], q[:, 1])
            t = np.clip((P[:, 2] - z) / s[2], 0.0, 60.0)
        q = P - t[:, None] * s
        return q[:, :2], t

    def _shadows(self, cap):
        from matplotlib.path import Path as MPath
        from scipy.spatial import ConvexHull

        key = (np.round(cap.data.qpos[0:3] / 0.04).tobytes() +  # redrawn when something moved ~4 cm (~10 ms each)
               np.round(cap.data.xpos[cap.boulder_id] / 0.04).tobytes())
        if key == self._shadow_key:
            return
        self._shadow_key = key
        for label, P in zip(("craft", "rock"), self._shadow_points(cap)):
            xy, t = self._project(cap, P)
            try:
                hull = xy[ConvexHull(xy).vertices]
            except Exception:
                continue
            lo = np.maximum(hull.min(0) - 0.4, -MAP_HALF)  # shadows only where the ground is mapped
            hi = np.minimum(hull.max(0) + 0.4, MAP_HALF)
            if np.any(hi - lo < 0.5):
                self.pl.remove_actor("shadow_" + label)
                continue
            nx = int(np.clip((hi[0] - lo[0]) / 0.1, 8, 120))
            ny = int(np.clip((hi[1] - lo[1]) / 0.1, 8, 120))
            X, Y = np.meshgrid(np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], ny))
            pts = np.column_stack([X.ravel(), Y.ravel()])
            path = MPath(hull)
            inside = path.contains_points(pts).astype(float).reshape(X.shape)
            from scipy.ndimage import gaussian_filter

            soft = 0.12 + 0.04 * float(np.median(t))  # penumbra widens with height
            a = gaussian_filter(inside, soft / 0.1)
            darkness = 0.62 if label == "rock" else 0.55
            Z = cap.terrain_height(X.ravel(), Y.ravel()).reshape(X.shape) + 0.04
            sheet = pv.StructuredGrid(X, Y, Z)
            sheet["a"] = np.clip(darkness * a.ravel(order="F"), 0, 1)  # the grid's point order (X.ravel("F"))
            _decor(self.pl.add_mesh(sheet, scalars="a", cmap=["#000000", "#000000"], opacity="a", lighting=False,
                                    name="shadow_" + label, show_scalar_bar=False, reset_camera=False))

    def follow(self, cap, gain=0.05):
        """Camera drifts after the bus (focal point between the bus and the ground). However the view is turned
        with the mouse it stays above the ground (5 to 85 degrees above the focal point, z up, 6 to 120 m away)
        and keeps a sane clipping range: it cannot end up under the terrain or upside down."""
        cam = self.pl.camera
        bus = cap.data.qpos[0:3]
        fp = np.array(cam.focal_point)
        target = np.array([bus[0], bus[1], 0.5 * (bus[2] + 1.0)])
        fp_new = fp + gain * (target - fp)
        d = np.array(cam.position) - fp
        if not np.all(np.isfinite(d)) or not np.all(np.isfinite(fp_new)):
            self.reset_view(cap)
            return
        r = float(np.clip(np.linalg.norm(d), 6.0, 120.0))
        el = np.degrees(np.arcsin(np.clip(d[2] / max(np.linalg.norm(d), 1e-9), -1, 1)))
        az = np.arctan2(d[1], d[0])
        el = np.radians(np.clip(el, 5.0, 85.0))
        d = r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        cam.focal_point = tuple(fp_new)
        cam.position = tuple(fp_new + d)
        cam.up = (0.0, 0.0, 1.0)
        self.pl.renderer.ResetCameraClippingRange()

    def reset_view(self, cap=None):
        """The starting view, centred on the bus."""
        cap = cap or self.cap
        bus = cap.data.qpos[0:3] if cap is not None else np.zeros(3)
        fp = np.array([bus[0], bus[1], 0.5 * (bus[2] + 1.0)])
        cam = self.pl.camera
        cam.focal_point = tuple(fp)
        cam.position = tuple(fp + np.array([-16.0, -22.0, 13.0]))
        cam.up = (0.0, 0.0, 1.0)
        cam.view_angle = 30.0
        self.pl.renderer.ResetCameraClippingRange()


def _decor(actor):
    """Decorations (shadows, plumes, trail, keep-out layer) never count in the scene's bounds, so they can never
    push the camera's clipping range out."""
    if actor is not None:
        actor.SetUseBounds(False)
    return actor


def _sky_frame():
    """A fixed sky orientation (decorative: the stars behind the site; the Milky Way's band across the view)."""
    a = np.radians(35.0)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    b = np.radians(-60.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Rx @ Rz
