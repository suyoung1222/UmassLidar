"""Mouse-wheel zoom and drag pan for the top-view map windows (waypoint selection, drivable-area editor).

    view = MapView(fig, ax, img, size_xy, on_right_click=undo)

- wheel           zoom in / out around the cursor
- right drag      pan (a right click without dragging still calls on_right_click, e.g. "remove last corner")
- middle drag     pan
- F               back to the full map

The map is shown downsampled when the whole site is visible; once zoomed in, a full-resolution crop of the
visible part is laid on top, so the ortho stays sharp down to its own pixel size.
"""
from __future__ import annotations

import numpy as np

HELP = "wheel = zoom, right drag = pan, F = full map"


class MapView:
    def __init__(self, fig, ax, img, size_xy, max_px=2400, on_right_click=None, min_view_m=4.0, zoom_step=1.25):
        self.fig, self.ax, self.img = fig, ax, img
        self.sx, self.sy = float(size_xy[0]), float(size_xy[1])
        self.max_px, self.min_view, self.step = max_px, min_view_m, zoom_step
        self.on_right_click = on_right_click
        H, W = img.shape[:2]
        self.s = max(1, int(np.ceil(max(H, W) / max_px)))
        self.base = ax.imshow(img[::self.s, ::self.s], extent=[0, self.sx, 0, self.sy], origin="upper",
                              interpolation="bilinear", zorder=0)
        self.detail = ax.imshow(np.zeros((2, 2, 3), img.dtype), extent=[0, 1, 0, 1], origin="upper",
                                interpolation="bilinear", visible=False, zorder=0.5)
        self.drag = None
        fig._map_view = self            # mpl_connect keeps only weak references to bound methods
        for name, fn in (("scroll_event", self._scroll), ("button_press_event", self._press),
                         ("motion_notify_event", self._move), ("button_release_event", self._release),
                         ("key_press_event", self._key)):
            fig.canvas.mpl_connect(name, fn)

    # ------------------------------------------------------------------ view
    def full(self):
        self.ax.set_xlim(0, self.sx); self.ax.set_ylim(0, self.sy)
        self.refresh()

    def _set(self, x0, x1, y0, y1):
        """Set the view, keeping it inside the map (with a small margin) when it is smaller than the map."""
        w, h = x1 - x0, y1 - y0
        if w >= self.sx and h >= self.sy:
            return self.full()
        mx, my = 0.05 * self.sx, 0.05 * self.sy
        if w < self.sx + 2 * mx:
            sh = max(-mx - x0, 0) - max(x1 - (self.sx + mx), 0)
            x0, x1 = x0 + sh, x1 + sh
        if h < self.sy + 2 * my:
            sh = max(-my - y0, 0) - max(y1 - (self.sy + my), 0)
            y0, y1 = y0 + sh, y1 + sh
        self.ax.set_xlim(x0, x1); self.ax.set_ylim(y0, y1)

    def refresh(self):
        """Lay a full-resolution crop of the visible part over the downsampled map when zoomed in."""
        if self.s == 1:
            return self.fig.canvas.draw_idle()
        H, W = self.img.shape[:2]
        (x0, x1), (y0, y1) = sorted(self.ax.get_xlim()), sorted(self.ax.get_ylim())
        c0, c1 = int(np.clip(np.floor(x0 / self.sx * W), 0, W)), int(np.clip(np.ceil(x1 / self.sx * W), 0, W))
        r0, r1 = int(np.clip(np.floor((self.sy - y1) / self.sy * H), 0, H)), int(np.clip(np.ceil((self.sy - y0) / self.sy * H), 0, H))
        k = max(1, int(np.ceil(max(c1 - c0, r1 - r0) / self.max_px)))
        if k >= self.s or c1 - c0 < 2 or r1 - r0 < 2:
            self.detail.set_visible(False)
        else:
            crop = self.img[r0:r1:k, c0:c1:k]
            c1, r1 = c0 + crop.shape[1] * k, r0 + crop.shape[0] * k        # extent of the sampled pixels
            self.detail.set_data(crop)
            self.detail.set_extent([c0 * self.sx / W, c1 * self.sx / W, self.sy - r1 * self.sy / H, self.sy - r0 * self.sy / H])
            self.detail.set_visible(True)
        self.fig.canvas.draw_idle()

    # ---------------------------------------------------------------- events
    def _toolbar_busy(self):
        return bool(getattr(self.fig.canvas.toolbar, "mode", ""))

    def _scroll(self, e):
        if e.inaxes is not self.ax or e.xdata is None:
            return
        f = 1 / self.step if e.button == "up" else self.step
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        if f < 1 and min(x1 - x0, y1 - y0) * f < self.min_view:
            f = self.min_view / min(x1 - x0, y1 - y0)
        cx, cy = e.xdata, e.ydata
        self._set(cx - (cx - x0) * f, cx + (x1 - cx) * f, cy - (cy - y0) * f, cy + (y1 - cy) * f)
        self.refresh()

    def _press(self, e):
        if e.inaxes is self.ax and e.button in (2, 3) and not self._toolbar_busy():
            self.drag = dict(button=e.button, px=e.x, py=e.y, xl=self.ax.get_xlim(), yl=self.ax.get_ylim(),
                             moved=False, event=e)

    def _move(self, e):
        d = self.drag
        if d is None or e.x is None:
            return
        if not d["moved"] and np.hypot(e.x - d["px"], e.y - d["py"]) < 5:
            return
        d["moved"] = True
        bb = self.ax.get_window_extent()
        (x0, x1), (y0, y1) = d["xl"], d["yl"]
        dx = (e.x - d["px"]) * (x1 - x0) / bb.width
        dy = (e.y - d["py"]) * (y1 - y0) / bb.height
        self._set(x0 - dx, x1 - dx, y0 - dy, y1 - dy)
        self.fig.canvas.draw_idle()

    def _release(self, e):
        d, self.drag = self.drag, None
        if d is None or e.button != d["button"]:
            if self._toolbar_busy():
                self.refresh()                                 # toolbar zoom / pan just changed the view
            return
        if d["moved"]:
            self.refresh()
        elif d["button"] == 3 and self.on_right_click:
            self.on_right_click(d["event"])

    def _key(self, e):
        if e.key == "f":
            self.full()
