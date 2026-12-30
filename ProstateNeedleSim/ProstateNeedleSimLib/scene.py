"""Slicer scene controller: builds a simulation from a segmentation node, shows it, and runs it.

Only importable inside 3D Slicer. Display:
  3D view      particles, one model per segment ("MPM particles <segment>"), segment colours
  slice views  segment outlines deforming with the tissue ("MPM <segment>")
  needle       "MPM needle" (bent centerline), "MPM target" (tissue-fixed), "MPM needle entry" (computed)
"""
import os, tempfile, time
import numpy as np
import qt, vtk, slicer
from vtk.util import numpy_support

from .anatomy import PelvisModel
from .needle import Needle, needle_config, plan_guide
from .tracking import SurfaceWarper, TissuePoint, DisplacementField
from .solvers import create_solver
from .config import load_config

NODE_PREFIXES = ("MPM *",)


def write_segmentation(seg_node, path):
    """Write the node's current segmentation to a .seg.nrrd file without changing the node's
    own storage (where the user saves it)."""
    st = slicer.vtkMRMLSegmentationStorageNode()
    st.SetFileName(path)
    if not st.WriteData(seg_node):
        raise RuntimeError(f"could not write the segmentation to {path}")


class SimulationScene:
    VIEW_3D_MODES = ("particles", "surfaces", "both")

    def __init__(self, seg_node, config_path, slicertissue_path, dx_mm=None, solver="mpm_explicit",
                 needle_model="flexible", roll_deg=None, speed_mm_s=None, target_ras=None,
                 guide_gap_mm=None, entry_point_ras=None, multilevel=None,
                 steps_per_tick=None, tick_ms=10, particle_point_size=4, view_3d=None,
                 status_callback=None, log=print):
        import warp as wp
        wp.config.quiet = True
        wp.init()
        self.log = log
        self.status_callback = status_callback
        self.steps_per_tick, self.particle_point_size = steps_per_tick, particle_point_size
        # device: CUDA if available (PNS_DEVICE overrides); dx: per-device default from the config
        cfg, self.device, dx, _ = load_config(config_path, dx_mm=dx_mm)
        self.seg_node = seg_node
        if seg_node.GetParentTransformNode() is not None:
            log("WARNING: the segmentation is under a transform; the simulation uses its untransformed coordinates")
        tmp = os.path.join(tempfile.gettempdir(), "ProstateNeedleSim_segmentation.seg.nrrd")
        write_segmentation(seg_node, tmp)
        if multilevel is not None:          # multi-level grid on/off (None: the config's refinement.enabled)
            cfg.setdefault("refinement", {})["enabled"] = bool(multilevel)
        # the multi-level grid is refined around the planned path to this target (and entry point)
        self.model = PelvisModel(tmp, cfg, dx_mm=dx, log=log, target_ras=target_ras, entry_point_ras=entry_point_ras)
        self.sim = create_solver(solver, self.model, slicertissue_path, device=self.device)
        self.solver_key, self.needle_model = solver, needle_model
        self.ncfg = needle_config(self.model.cfg.get("needle", {}), needle_model,
                                  bevel_angle_deg=roll_deg, insertion_speed_mm_s=speed_mm_s)
        ecfg = self.ncfg.get("entry", {})
        self._ecfg = ecfg
        self.dir0 = np.asarray(ecfg.get("direction", [0, 0, 1]), float); self.dir0 /= np.linalg.norm(self.dir0)
        # needle guide: guide_gap_mm before the skin (0 = touching the perineum), on the line from the
        # chosen skin entry point to the target (None: the straight line along entry.direction)
        self.guide_gap_mm = guide_gap_mm
        self.entry_point = None if entry_point_ras is None else np.asarray(entry_point_ras, float)
        # target_ras is given in the undeformed (planning) anatomy, like the default
        self.target = np.asarray(target_ras, float) if target_ras is not None else self.default_target()
        self.entry = self._entry_for(self.target)
        self.depth_cmd = 0.0
        self.target_tracker = TissuePoint(self.model)
        where = self.target_tracker.attach(self.target, self.model.ras0)
        log(f"Target {np.round(self.target, 1)} attached to: {where or 'nothing (fixed point in space)'}")
        self._target_prog = self.target.copy()
        self.needle = None
        dcfg = self.model.cfg.get("display", {})
        # lighter display: at most max_particles_3d points drawn; steps per tick sized so the solver
        # gets about tick_budget_ms between display updates (steps_per_tick given = fixed count)
        self.max_particles_3d = int(dcfg.get("max_particles_3d", 100000))
        self.tick_budget_ms = float(dcfg.get("tick_budget_ms", 80.0))
        tick_ms = int(dcfg.get("idle_ms", tick_ms))
        self.refresh_ms = float(dcfg.get("refresh_ms", 250.0))
        self._last_refresh = 0.0
        self._n_tick = steps_per_tick or 10
        self.display_ms = 0.0
        # real-time pacing: simulated time never runs ahead of the wall clock (a solver faster than real
        # time would move the needle faster than the set speed); a slower solver simply runs flat out
        self.real_time = bool(dcfg.get("real_time", True))
        self._rt_last, self._rt_budget, self.rt_ratio = None, 0.0, 0.0
        # 3D view: "particles", "surfaces" or "both" (slice views always show the warped surfaces)
        if view_3d:
            self.view_3d, self.view_3d_source = view_3d, "module"
        else:
            self.view_3d, self.view_3d_source = str(dcfg.get("view_3d", "particles")), "config display.view_3d"
        if self.view_3d not in self.VIEW_3D_MODES:
            raise ValueError(f"display.view_3d must be one of {self.VIEW_3D_MODES}, not '{self.view_3d}'")
        self.surfaces_in_3d = self.view_3d in ("surfaces", "both")
        self.surface_opacity = float(dcfg.get("surface_opacity", 1.0))
        self._trace, self._motion = [], []     # per tick: needle tip; per display refresh: target/prostate motion
        self.plots = None
        self._make_nodes()
        self.set_view_3d(self.view_3d, source=self.view_3d_source)
        self.set_clip_behind_tip(bool(dcfg.get("clip_behind_tip", False)))
        self.set_follow_tip(bool(dcfg.get("follow_tip_in_slices", False)))
        self.show_field = False
        if dcfg.get("show_deformation_field", False):
            self.set_show_field(True)
        if dcfg.get("show_needle_plots", False):
            self.set_show_plots(True)
        # single-shot timer re-armed after each tick: at least tick_ms of idle time between ticks, so
        # Slicer and the desktop compositor get the GPU and event loop (a repeating timer fired
        # back-to-back when a tick took longer than tick_ms, which made the windows flicker)
        self._running = False
        self.timer = qt.QTimer()
        self.timer.setSingleShot(True)
        self.timer.setInterval(tick_ms)
        self.timer.connect("timeout()", self._tick)
        self.reset()

    # ---------- planning ----------
    def default_target(self):
        dt = self.ncfg.get("default_target", {"segment": "prostate", "offset_mm": [0, 0, 0]})
        P = self.model.ras0[self.model._label_particles(dt.get("segment", "prostate"))]
        return P.mean(0) + np.asarray(dt.get("offset_mm", [0, 0, 0]), float)

    def _entry_for(self, target):
        """Needle guide position (= template, where the beam is clamped) for this target. Sets dir0."""
        e, self.dir0, self.guide_gap_mm = plan_guide(self.model, self.ncfg, target, self.entry_point,
                                                     self.guide_gap_mm, log=self.log)
        return e

    def target_depth(self):
        return float(np.dot(self.target - self.entry, self.dir0))

    # ---------- scene nodes ----------
    def _remove_nodes(self):
        for name in NODE_PREFIXES:
            for n in list(slicer.util.getNodes(name).values()):
                slicer.mrmlScene.RemoveNode(n)

    def _opacity_3d(self, seg_name):
        """3D opacity from the config's display.opacity_3d {name substring: opacity} (default 1)."""
        for pat, op in self.model.cfg.get("display", {}).get("opacity_3d", {}).items():
            if not pat.startswith("_") and pat.lower() in seg_name.lower():
                return float(op)
        return 1.0

    def _hidden_by_config(self, seg_name, view):
        """True if the configuration's display section hides this segment in view ('3d' or '2d')."""
        pats = self.model.cfg.get("display", {}).get(f"hide_{view}", [])
        return any(p.lower() in seg_name.lower() for p in pats)

    def _make_nodes(self):
        self._remove_nodes()
        # "hide tissue behind the tip": plane through the needle tip, normal = tip direction. Done in
        # numpy by keeping only the cells ahead of it (n.(x - tip) >= 0) in each 3D model's cell
        # array, so no VTK pipeline is switched (Slicer's clip node and a vtkClipPolyData pipeline
        # both failed in the GUI: wrong side / crash)
        self.clip_behind_tip = False
        self._plane = (np.asarray(self.entry, float), np.asarray(self.dir0, float))
        self._make_surfaces()
        m = self.model
        self.particle_sets = []
        # cap counted over the particles of segments not hidden by the config (the fascia filler,
        # hidden, is most of the particles)
        n_vis = sum(int((m.label == li).sum()) for li, L in enumerate(m.labels)
                    if not self._hidden_by_config(L["seg"]["name"], "3d"))
        stride = max(1, int(np.ceil(n_vis / max(1, self.max_particles_3d))))
        self.particle_stride = stride
        if stride > 1:
            self.log(f"3D view: every {stride}th particle shown ({n_vis} visible, display.max_particles_3d {self.max_particles_3d})")
        for li, L in enumerate(m.labels):
            idx = np.flatnonzero(m.label == li)[::stride]
            if len(idx) == 0:
                continue
            pts = vtk.vtkPoints()
            pts.SetData(numpy_support.numpy_to_vtk(m.ras0[idx].astype(np.float32), deep=1))
            view = numpy_support.vtk_to_numpy(pts.GetData())
            verts = vtk.vtkCellArray()
            ids = np.column_stack([np.ones(len(idx), np.int64), np.arange(len(idx), dtype=np.int64)]).ravel()
            verts.SetCells(len(idx), numpy_support.numpy_to_vtkIdTypeArray(ids, deep=1))
            poly = vtk.vtkPolyData(); poly.SetPoints(pts); poly.SetVerts(verts)
            node = slicer.modules.models.logic().AddModel(poly)
            node.SetName("MPM particles " + L["name"])
            d = node.GetDisplayNode()
            d.SetColor(*L["color"]); d.SetScalarVisibility(False); d.SetOpacity(self._opacity_3d(L["seg"]["name"]))
            d.SetRepresentation(0); d.SetPointSize(self.particle_point_size)
            try:
                d.SetRenderPointsAsSpheres(True)
            except AttributeError:
                pass
            hidden = self._hidden_by_config(L["seg"]["name"], "3d")
            d.SetVisibility2D(False); d.SetVisibility3D(not hidden)
            self.particle_sets.append(dict(idx=idx, points=pts, view=view, poly=poly, node=node, hidden=hidden,
                                           node3d=node, cells=verts, cell_kind="verts",
                                           conn=np.arange(len(idx), dtype=np.int64), npc=1))
        r = 0.5 * float(self.ncfg.get("outer_diameter_mm", 1.473))
        self.needle_poly = vtk.vtkPolyData()
        self._set_needle_polyline(np.array([[0, 0, 0], [0, 0, 1.0]]))
        tube = vtk.vtkTubeFilter(); tube.SetInputData(self.needle_poly)
        tube.SetRadius(r); tube.SetNumberOfSides(16); tube.CappingOn()
        self.needle_node = slicer.modules.models.logic().AddModel(tube.GetOutputPort())
        self.needle_node.SetName("MPM needle")
        nd = self.needle_node.GetDisplayNode()
        nd.SetColor(0.75, 0.75, 0.8); nd.SetVisibility2D(True); nd.SetSliceIntersectionThickness(3)
        self._tube = tube
        self.target_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "MPM target")
        self.target_node.AddControlPoint(vtk.vtkVector3d(*self.target), "target")
        self.target_node.GetDisplayNode().SetSelectedColor(0.1, 0.9, 0.2)
        self.entry_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "MPM needle entry")
        self.entry_node.AddControlPoint(vtk.vtkVector3d(*self.entry), "entry")
        self.entry_node.SetLocked(True)
        self.entry_node.GetDisplayNode().SetSelectedColor(1.0, 0.8, 0.0)
        gs = float(self.model.cfg.get("display", {}).get("markup_glyph_size_mm", 1.0))   # absolute, mm
        for mk in (self.target_node, self.entry_node):
            md = mk.GetDisplayNode(); md.SetUseGlyphScale(False); md.SetGlyphSize(gs)

    def _make_surfaces(self):
        seg_node = self.seg_node
        seg_node.CreateClosedSurfaceRepresentation()
        seg = seg_node.GetSegmentation()
        sdisp = seg_node.GetDisplayNode()
        self.surfaces, self._hidden = [], []
        for s in self.model.segments:
            sid = seg.GetSegmentIdBySegmentName(s["name"])
            if not sid:
                continue
            if s["role"] != "rigid" and sdisp is not None:
                sdisp.SetSegmentVisibility(sid, False); self._hidden.append(sid)
            if s["role"] != "soft" or self._hidden_by_config(s["name"], "2d"):
                continue
            poly = vtk.vtkPolyData()
            seg_node.GetClosedSurfaceRepresentation(sid, poly)
            if poly.GetNumberOfPoints() == 0:
                continue
            tri = vtk.vtkTriangleFilter(); tri.SetInputData(poly); tri.PassVertsOff(); tri.PassLinesOff(); tri.Update()
            surf = vtk.vtkPolyData(); surf.DeepCopy(tri.GetOutput())
            pts_vtk = surf.GetPoints()
            view = numpy_support.vtk_to_numpy(pts_vtk.GetData())
            warper = SurfaceWarper(self.model, s["name"], view.astype(np.float64))
            if not warper.ok:
                continue
            dv = np.zeros(len(view), np.float32)
            da = numpy_support.numpy_to_vtk(dv, deep=0); da.SetName("displacement_mm")
            surf.GetPointData().AddArray(da)
            node = slicer.modules.models.logic().AddModel(surf)
            node.SetName("MPM " + s["name"])
            d = node.GetDisplayNode()
            col = seg.GetSegment(sid).GetColor()
            d.SetColor(*col); d.SetScalarVisibility(False)
            d.SetVisibility2D(True); d.SetSliceIntersectionThickness(2); d.SetVisibility3D(False)
            # 3D copy of the same mesh (can be clipped at the needle tip; slice views stay whole)
            # its own polydata sharing the points and the displacement array, with its own triangle list
            conn = numpy_support.vtk_to_numpy(surf.GetPolys().GetConnectivityArray()).astype(np.int64).copy()
            surf3 = vtk.vtkPolyData(); surf3.SetPoints(pts_vtk)
            tris3 = vtk.vtkCellArray(); surf3.SetPolys(tris3)
            surf3.GetPointData().AddArray(da)
            node3 = slicer.modules.models.logic().AddModel(surf3)
            node3.SetName("MPM " + s["name"] + " (3D)")
            d3 = node3.GetDisplayNode()
            d3.SetColor(*col); d3.SetScalarVisibility(False); d3.SetVisibility2D(False)
            op0 = self._opacity_3d(s["name"])
            d3.SetVisibility3D(self.surfaces_in_3d); d3.SetOpacity(op0 * getattr(self, "surface_opacity", 1.0))
            item = dict(opacity0=op0, warper=warper, points=pts_vtk, view=view, disp=dv, disp_vtk=da,
                        poly=surf, node=node, node3d=node3, poly3d=surf3, cells=tris3, cell_kind="polys",
                        conn=conn, npc=3)
            self._set_cells(item, None)
            self.surfaces.append(item)

    def _set_needle_polyline(self, pts):
        vp = vtk.vtkPoints(); vp.SetData(numpy_support.numpy_to_vtk(np.asarray(pts, np.float32), deep=1))
        line = vtk.vtkPolyLine(); line.GetPointIds().SetNumberOfIds(len(pts))
        for i in range(len(pts)):
            line.GetPointIds().SetId(i, i)
        cells = vtk.vtkCellArray(); cells.InsertNextCell(line)
        self.needle_poly.SetPoints(vp); self.needle_poly.SetLines(cells); self.needle_poly.Modified()

    # ---------- display ----------
    def color_by(self, what="segment"):
        for s in self.surfaces:
            for d in (s["node"].GetDisplayNode(), s["node3d"].GetDisplayNode()):
                if what == "segment":
                    d.SetScalarVisibility(False)
                else:
                    d.SetActiveScalar("displacement_mm", vtk.vtkAssignAttribute.POINT_DATA)
                    d.SetAndObserveColorNodeID("vtkMRMLColorTableNodeFileViridis.txt")
                    d.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
                    d.SetScalarRange(0.0, 6.0)
                    d.SetScalarVisibility(True)

    def set_view_3d(self, mode, source="module"):
        """3D view: "particles", "surfaces" (lighter: no particle positions copied) or "both"."""
        if mode not in self.VIEW_3D_MODES:
            raise ValueError(f"3D view must be one of {self.VIEW_3D_MODES}")
        self.view_3d, self.view_3d_source = mode, source
        self.show_surfaces_3d(mode in ("surfaces", "both"))
        self.show_particles(mode in ("particles", "both"))

    def show_particles(self, show=True, include_hidden=False):
        """Particles in 3D; segments hidden by the configuration (e.g. fascia) stay hidden
        unless include_hidden=True. Hidden particle sets are not copied from the device."""
        for p in self.particle_sets:
            vis = bool(show) and (include_hidden or not p["hidden"])
            p["node"].GetDisplayNode().SetVisibility3D(vis)
        self._set_watch()
        if show and hasattr(self, "needle") and self.needle is not None:
            self._update_display()

    def set_clip_behind_tip(self, on=True):
        """3D view only: hide the tissue (particles and surfaces) behind a plane through the needle
        tip, perpendicular to the needle at the tip. Slice views are not clipped."""
        self.clip_behind_tip = bool(on)
        self._update_tip_plane()
        self._apply_clip()

    def set_surface_opacity(self, f):
        """3D surfaces: opacity factor 0-1, times each segment's display.opacity_3d (the skin stays relatively
        lighter). Slice views are not affected."""
        self.surface_opacity = min(max(float(f), 0.0), 1.0)
        for sf in self.surfaces:
            sf["node3d"].GetDisplayNode().SetOpacity(sf["opacity0"] * self.surface_opacity)

    def set_follow_tip(self, on=True):
        """Slice views: move every slice plane along its normal so that it passes through the needle tip
        (orientation, field of view and in-plane position are kept), at each display update."""
        self.follow_tip = bool(on)
        self._last_jump = None
        if self.follow_tip and getattr(self, "needle", None) is not None:
            self._jump_slices_to_tip()

    def _jump_slices_to_tip(self):
        tip = np.asarray(self.needle.tip, float)
        if self._last_jump is not None and np.max(np.abs(tip - self._last_jump)) < 0.05:
            return                                              # the tip has not moved: no re-render
        self._last_jump = tip.copy()
        for sn in slicer.util.getNodesByClass("vtkMRMLSliceNode"):
            sn.JumpSliceByOffsetting(float(tip[0]), float(tip[1]), float(tip[2]))

    def _update_tip_plane(self):
        if getattr(self, "needle", None) is not None:
            self._plane = (np.asarray(self.needle.tip, float), np.asarray(self.needle.tip_dir(), float))

    @staticmethod
    def _set_cells(item, keep):
        """Fill the 3D model's cell array with all cells (keep None) or the cells where keep is True."""
        npc, conn = item["npc"], item["conn"]
        if keep is not None:
            conn = conn.reshape(-1, npc)[keep].ravel()
        n = len(conn) // npc
        offs = np.arange(0, (n + 1) * npc, npc, dtype=np.int64)
        item["cells"].SetData(numpy_support.numpy_to_vtkIdTypeArray(offs, deep=1),
                              numpy_support.numpy_to_vtkIdTypeArray(np.ascontiguousarray(conn), deep=1))
        item["cells"].Modified()

    def _apply_clip(self):
        """Keep the cells ahead of the tip plane (all of a triangle's vertices ahead) in 3D models."""
        o, n = self._plane
        for item in self.particle_sets + self.surfaces:
            if not item["node3d"].GetDisplayNode().GetVisibility3D() and self.clip_behind_tip:
                continue
            if self.clip_behind_tip:
                ahead = (item["view"] - o.astype(np.float32)) @ n.astype(np.float32) >= 0.0
                keep = ahead[item["conn"]].reshape(-1, item["npc"]).all(1)
                self._set_cells(item, keep)
            else:
                self._set_cells(item, None)
            p = item.get("poly3d", item["poly"]); p.Modified()

    def show_surfaces_3d(self, show=True):
        for s in self.surfaces:
            s["node3d"].GetDisplayNode().SetVisibility3D(bool(show))

    # ---------- needle commands ----------
    def set_speed(self, mm_s):
        self.needle.vmax = float(mm_s) / 1000.0

    def set_roll(self, deg):
        """Tip orientation alpha (Ma et al. 2025): bevel face at 0 = 12 o'clock (anterior), clockwise
        seen from the operator; the sharp point is at alpha + 180."""
        self.needle.bevel_deg = float(deg) % 360.0

    def insert(self, depth_mm=None, speed_mm_s=None):
        """Insert to depth_mm beyond the entry; default = the planned depth, i.e. the target depth
        at the moment of the call (open loop: the needle does not follow the target afterwards)."""
        if speed_mm_s is not None:
            self.set_speed(speed_mm_s)
        self.depth_cmd = self.target_depth() if depth_mm is None else float(depth_mm)
        self.start()

    def set_depth(self, depth_mm, speed_mm_s=None):
        self.insert(depth_mm, speed_mm_s)

    def withdraw(self, speed_mm_s=None):
        if speed_mm_s is not None:
            self.set_speed(speed_mm_s)
        self.depth_cmd = 0.0
        self.start()

    # Target semantics: the target is a tissue (material) point.
    #   set_target_reference(ras): ras in the undeformed / planning anatomy (typed coordinates, default)
    #   set_target_pick(ras):      ras in the current (deformed) state: the tissue that is there now
    # Changing the target is refused while the needle is inserted (depth >= 1 mm).
    LOCK_DEPTH_MM = 1.0

    def target_locked(self):
        return self.needle is not None and self.needle.depth >= self.LOCK_DEPTH_MM

    def set_target_reference(self, ras):
        return self._set_target(ras, reference=True)

    def set_target_pick(self, ras):
        return self._set_target(ras, reference=False)

    def set_target(self, ras):          # backwards compatible: a point in the current state
        return self.set_target_pick(ras)

    def _set_target(self, ras, reference):
        if self.target_locked():
            self.log("Target locked: withdraw the needle to change it.")
            return False
        if self.model.in_bone(ras):                         # bone is rigid and does not move: no target there
            self.log(f"Target refused: {np.round(np.asarray(ras, float), 1)} is inside bone. Pick a point in soft tissue.")
            if getattr(self, "_target_prog", None) is not None and getattr(self, "target_node", None) is not None:
                self.target_node.SetNthControlPointPosition(0, *self._target_prog)
            return False
        if reference:
            where = self.target_tracker.attach_reference(ras)
        else:
            where = self.target_tracker.attach(ras, self.sim.positions_ras())
        self._set_watch()
        self._follow_target(self.sim.positions_ras())
        ref = self.target_tracker.reference_position()
        self.log(f"Target: planned (undeformed) {np.round(ref, 1)}, now {np.round(self.target, 1)}, "
                 f"in {where or 'no tissue (fixed point)'}")
        self._replan()                                      # aim at where the target is now
        return True

    def _replan(self):
        """Recompute the guide position and direction for the current target (needle withdrawn)."""
        self.entry = self._entry_for(self.target)
        self._check_refinement()
        self._check_bone_on_path()
        self.entry_node.SetNthControlPointPosition(0, *self.entry)
        nd = self.needle
        nd.T = self.entry.copy(); nd.template_cmd = self.entry.copy()
        nd.dir = self.dir0.copy(); nd.dir_cmd = self.dir0.copy()
        self.depth_cmd = min(self.depth_cmd, 0.0)

    def _check_bone_on_path(self):
        """Warn when the straight path from the guide to the target crosses bone (e.g. pubic arch
        interference). The needle model does not interact with bone: it would pass through it."""
        L, p = self.model.bone_on_path(self.entry, self.target)
        if L > 0.0:
            self.log(f"WARNING: the planned path crosses bone for {L:.1f} mm (first at {np.round(p, 1)}). "
                     "The simulated needle is not stopped or deflected by bone: choose another target or entry.")

    def _check_refinement(self):
        """Multi-level grid: warn if the planned path leaves the finest level (built for another path)."""
        m = self.model
        if getattr(m, "hier", None) is None:
            return True
        lv = m.path_levels(self.entry, self.target)
        if lv.max() > 0:
            self.log(f"WARNING: {100.0 * (lv > 0).mean():.0f} % of the planned path is outside the finest grid level "
                     f"(the multi-level grid was refined around the path planned at Build): rebuild for accurate "
                     f"needle forces and deflection")
            return False
        return True

    def set_guide_gap(self, mm):
        """Needle guide distance before the skin along the needle (0 = touching the perineum)."""
        if self.target_locked():
            self.log("Needle inserted: withdraw to move the guide.")
            return False
        self.guide_gap_mm = max(0.0, float(mm))
        self._replan()
        self.log(f"Guide {self.guide_gap_mm:.1f} mm before the skin at {np.round(self.entry, 1)}")
        return True

    def set_entry_point(self, ras):
        """Skin entry point (RAS, planning anatomy): the needle goes from it to the target.
        None = straight line along the configured direction through the target."""
        if self.target_locked():
            self.log("Needle inserted: withdraw to change the entry point.")
            return False
        self.entry_point = None if ras is None else np.asarray(ras, float)
        self._replan()
        self.log(f"Needle direction {np.round(self.dir0, 3)}, guide at {np.round(self.entry, 1)}")
        return True

    def _check_target(self):
        """A drag of the 'MPM target' marker = picking tissue in the current state (refused,
        and snapped back, while the needle is inserted)."""
        t = np.array(self.target_node.GetNthControlPointPositionVector(0))
        if np.linalg.norm(t - self._target_prog) < 1e-3:
            return
        if self.target_locked():
            self.log("Target locked while the needle is inserted: withdraw to change it.")
            self.target_node.SetNthControlPointPosition(0, *self._target_prog)
            return
        self.set_target_pick(t)

    def _follow_target(self, x_ras):
        t = self.target_tracker.position(x_ras)
        self.target = t; self._target_prog = t.copy()
        self.target_node.SetNthControlPointPosition(0, *t)

    # ---------- run control ----------
    def start(self):
        self._running = True
        self._rt_last, self._rt_budget = time.time(), 0.0
        self.timer.start()

    def stop(self):
        self._running = False; self.timer.stop()

    def is_running(self): return self._running

    def reset(self):
        self.sim.reset_state()
        prev = self.needle
        self.needle = Needle(self.ncfg, self.entry, self.dir0)
        if prev is not None:
            self.needle.bevel_deg, self.needle.vmax = prev.bevel_deg, prev.vmax
        self.sim.set_needle(self.needle)
        self.depth_cmd = 0.0
        self._trace, self._motion = [], []
        if self.target_tracker.p0 is not None:
            self._follow_target(self.model.ras0)
        self._update_display()
        if self._field_active():
            self._update_field(force=True)
        self._report(0.0)

    def punctures(self):
        return self.sim.punctured()

    def force_table(self):
        """Columns: time ms, depth mm, tip N, friction N, total N, tip deflection mm."""
        log = np.array(self.needle.log)
        if len(log) == 0:
            return None
        return np.column_stack([log[:, 0] * 1000.0, log[:, 1], log[:, 3], log[:, 4], log[:, 2], log[:, 5]])

    def set_show_field(self, on=True):
        """Deformation field on/off: a grid transform node ('MPM deformation field', reference -> deformed,
        particle displacements resampled on a regular grid) shown with Slicer's transform display (arrows
        coloured by magnitude in the slice views), updated while the simulation runs (at most every
        display.field_refresh_ms). Off hides it and stops the updates; the node is kept, so nodes placed
        under it stay deformed. Other modes (grid, contours, 3D) are in the Transforms module."""
        self.show_field = bool(on)
        node = getattr(self, "_field_node", None)
        if self.show_field:
            self._update_field(force=True)
        elif node is not None and slicer.mrmlScene.GetNodeByID(node.GetID()) is not None:
            node.GetDisplayNode().SetVisibility(False)

    def _field_active(self):
        """The field is kept up to date while its arrows are shown or a volume is deformed with it."""
        return bool(getattr(self, "show_field", False)) or getattr(self, "_warp_volume", None) is not None

    def set_warp_volume(self, volume_node=None):
        """Deform a scalar volume with the tissue: the volume is placed under the deformation field
        transform ('MPM deformation field', updated while the simulation runs), so Slicer shows it resampled
        in the deformed state; the volume's voxels are not changed. None restores the previous volume's
        parent transform. A transform the volume was already under is replaced while it is deformed."""
        old = getattr(self, "_warp_volume", None)
        if old is not None and slicer.mrmlScene.GetNodeByID(old.GetID()) is not None:
            old.SetAndObserveTransformNodeID(self._warp_parent)
        self._warp_volume, self._warp_parent = None, None
        if volume_node is None:
            return None
        self._warp_parent = volume_node.GetTransformNodeID()
        if self._warp_parent:
            tn = slicer.mrmlScene.GetNodeByID(self._warp_parent)
            self.log(f"Volume '{volume_node.GetName()}' was under transform '{tn.GetName() if tn else self._warp_parent}': "
                     "replaced by the deformation field while deformed (restored when switched off).")
        self._warp_volume = volume_node
        node = self._update_field(force=True)
        volume_node.SetAndObserveTransformNodeID(node.GetID())
        self.log(f"Volume '{volume_node.GetName()}' deformed with the tissue (shown resampled; voxels unchanged)")
        return node

    def show_deformation_field(self, spacing_mm=None):
        """One snapshot of the current deformation (see set_show_field); returns the transform node."""
        return self._update_field(force=True, spacing_mm=spacing_mm)

    def _update_field(self, force=False, spacing_mm=None):
        dcfg = self.model.cfg.get("display", {})
        now = time.time()
        if not force and now - getattr(self, "_field_t", 0.0) < float(dcfg.get("field_refresh_ms", 500)) / 1000.0:
            return getattr(self, "_field_node", None)
        self._field_t = now
        sp = float(spacing_mm or dcfg.get("field_spacing_mm", 3.0))
        f = getattr(self, "_field", None)
        node = getattr(self, "_field_node", None)
        new_grid = f is None or f.spacing != sp
        if new_grid:
            f = self._field = DisplacementField(self.model, sp)
        u = f.evaluate(self.sim.displacement_mm())
        if node is None or slicer.mrmlScene.GetNodeByID(node.GetID()) is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLGridTransformNode", "MPM deformation field")
            node.CreateDefaultDisplayNodes()
            dn = node.GetDisplayNode()
            dn.SetVisibility2D(True); dn.SetVisibility3D(False)
            dn.SetVisualizationMode(dn.VIS_MODE_GLYPH)
            dn.SetGlyphSpacingMm(float(dcfg.get("field_glyph_spacing_mm", 2.0 * sp)))
            self._field_node = node
            new_grid = True
        if new_grid:
            img = vtk.vtkImageData()
            img.SetOrigin(*f.origin); img.SetSpacing(sp, sp, sp); img.SetDimensions(*[int(v) for v in f.dims])
            arr = numpy_support.numpy_to_vtk(u.reshape(-1, 3).astype(np.float64), deep=1)
            arr.SetNumberOfComponents(3); arr.SetName("displacement")
            img.GetPointData().SetScalars(arr)
            gt = slicer.vtkOrientedGridTransform()
            gt.SetDisplacementGridData(img); gt.SetInterpolationModeToCubic()
            self._field_gt, self._field_arr = gt, numpy_support.vtk_to_numpy(arr)
        else:                                                   # same grid: write the values in place
            gt = self._field_gt
            self._field_arr[:] = u.reshape(-1, 3)
            img = gt.GetDisplacementGrid()
            img.GetPointData().GetScalars().Modified(); img.Modified(); gt.Modified()
        node.SetAndObserveTransformToParent(gt)
        node.GetDisplayNode().SetVisibility(bool(getattr(self, "show_field", False)))
        return node

    def insertion_window(self):
        """(t0, t1) of the last insertion: the last run of increasing depth in the needle log, from the
        start of the advance to the stop (planned depth reached); None before any insertion."""
        arr = self.force_table()
        if arr is None:
            return None
        D = arr[:, 1]
        inc = np.flatnonzero(np.diff(D) > 1e-7)
        if len(inc) == 0:
            return None
        k1 = inc[-1] + 1
        k0 = inc[-1]
        while k0 > 0 and D[k0] - D[k0 - 1] > 1e-7:
            k0 -= 1
        return arr[k0, 0] / 1000.0, arr[k1, 0] / 1000.0

    def plot_forces(self):          # backwards compatible: show the needle plots
        return self.set_show_plots(True)

    def cleanup(self):
        self.stop()
        self.set_show_plots(False)
        self.set_warp_volume(None)
        self._remove_status_line()
        sdisp = self.seg_node.GetDisplayNode()
        if sdisp is not None:
            for sid in self._hidden:
                sdisp.SetSegmentVisibility(sid, True)
        self._remove_nodes()

    # ---------- loop ----------
    def _tick(self):
        self._check_target()
        self.needle.tip_cmd = self.needle.T + self.depth_cmd * self.needle.dir
        n = self._n_tick
        t0 = time.time()
        wall = t0 - self._rt_last if self._rt_last is not None else 0.0
        self._rt_last = t0
        if self.real_time and self._running:
            # steps allowed = wall time since the last tick (plus unspent remainder), at most one tick's
            # worth, so a solver that falls behind does not catch up in bursts
            dt = float(self.sim.dt)
            self._rt_budget = min(self._rt_budget + wall, n * dt)
            n = min(n, int(self._rt_budget / dt))
            self._rt_budget -= n * dt
        ms = getattr(self, "_last_ms", 0.0)
        if n > 0:
            sim_t = self.sim.time
            self.sim.step(n)                # ends with a device sync (needle force read-back)
            self._trace.append((float(self.sim.time), self.needle.depth_mm(), *self.needle.tip))
            ms = (time.time() - t0) * 1e3 / n
            self._last_ms = ms
            if wall > 0.0:                  # simulated / wall time over this tick (1 = real time)
                self.rt_ratio = 0.8 * self.rt_ratio + 0.2 * (self.sim.time - sim_t) / wall
            if self.steps_per_tick is None and n == self._n_tick:
                self._n_tick = int(np.clip(round(self.tick_budget_ms / max(ms, 1e-3)), 1, 5000))
        elif wall > 0.0:
            self.rt_ratio = 0.8 * self.rt_ratio
        # screen refresh at most every refresh_ms (wall clock): each refresh costs Slicer ~0.1-0.3 s
        # (model updates, slice cutting, render), so the solver runs several ticks in between
        now = time.time()
        if (now - self._last_refresh) * 1e3 >= self.refresh_ms or not self._running:
            self._update_display()
            self.display_ms = (time.time() - now) * 1e3
            self._last_refresh = time.time()
        self._report(ms)
        if self._running:
            self.timer.start()

    def status(self, ms_per_step=0.0):
        nd, sim = self.needle, self.sim
        ft, ff = sim.needle_force
        where = self.model.labels[sim.tip_label]["name"] if sim.tip_label >= 0 else "-"
        tmove = (np.linalg.norm(self.target - self.target_tracker.reference_position())
                 if self.target_tracker.idx is not None else 0.0)
        err = nd.tip - self.target
        lat = err - np.dot(err, nd.dir) * nd.dir
        # planned depth: fixed when Insert was pressed; before that, the depth to the target now
        planned = self.depth_cmd if self.depth_cmd > 0.0 else self.target_depth()
        return dict(time_ms=sim.time * 1e3, depth_mm=nd.depth_mm(), target_depth_mm=self.target_depth(),
                    planned_depth_mm=float(planned),
                    tip_mode=sim.tip_mode, tip_structure=where, tip_force_N=float(ft), friction_N=float(ff),
                    deflection_mm=nd.tip_deflection_mm(), to_target_mm=float(np.linalg.norm(err)),
                    lateral_error_mm=float(np.linalg.norm(lat)), target_moved_mm=float(tmove),
                    roll_deg=nd.bevel_deg, speed_mm_s=nd.vmax * 1000.0, punctures=len(sim.punctured()),
                    target_ras=[float(v) for v in self.target], target_structure=self.target_tracker.structure,
                    target_ref_ras=[float(v) for v in self.target_tracker.reference_position()],
                    target_locked=self.target_locked(),
                    entry_ras=[float(v) for v in self.entry], guide_gap_mm=self.guide_gap_mm,
                    direction=[float(v) for v in self.dir0],
                    ms_per_step=ms_per_step, steps_per_tick=getattr(self, '_n_tick', 0),
                    display_ms=getattr(self, 'display_ms', 0.0), running=self.is_running(),
                    real_time=self.real_time, real_time_ratio=float(self.rt_ratio))

    def _report(self, ms_per_step):
        s = self.status(ms_per_step)
        line = (f"t {s['time_ms']:6.0f} ms | depth {s['depth_mm']:5.1f}/{s['planned_depth_mm']:.1f} mm | "
                f"tip: {s['tip_mode']} {s['tip_structure']} | tip {s['tip_force_N']:4.2f} N  friction {s['friction_N']:5.2f} N | "
                f"deflection {s['deflection_mm']:4.2f} mm | to target {s['to_target_mm']:5.1f} mm "
                f"(lateral {s['lateral_error_mm']:4.2f}; target moved {s['target_moved_mm']:4.2f}) | "
                f"roll {s['roll_deg']:.0f} | {s['speed_mm_s']:.0f} mm/s | {s['ms_per_step']:4.1f} ms/step x {self._n_tick} | {s['real_time_ratio']:.2f}x real time"
                f"{' (paced)' if self.real_time else ''} | display {self.display_ms:.0f} ms")
        self._show_status_line(line)
        if self.status_callback is not None:
            self.status_callback(s)

    def _show_status_line(self, line):
        """The status line in Slicer's bottom status bar, centred under the view area (the layout of 3D and
        slice views, right of the module panel). showStatusMessage would put it on the left."""
        mw = slicer.util.mainWindow()
        if mw is None:
            slicer.util.showStatusMessage(line)
            return
        sb = mw.statusBar()
        lbl = getattr(self, "_status_label", None)
        if lbl is None:
            lbl = qt.QLabel()
            lbl.setAlignment(qt.Qt.AlignHCenter | qt.Qt.AlignVCenter)
            sb.addWidget(lbl, 1)                                # stretches over the free part of the bar
            sb.clearMessage()                                   # an earlier line on the left (older versions)
            self._status_label = lbl
        lbl.text = line
        # margins so that the label's centre is the view area's centre (recomputed: the panel can be resized)
        try:
            vp = slicer.app.layoutManager().viewport()
            vx = vp.mapTo(mw, qt.QPoint(0, 0)).x()
            lx = lbl.mapTo(mw, qt.QPoint(0, 0)).x()
            gap = 24                                            # keep clear of the corner buttons
            c = vx + vp.width / 2.0                             # view area centre (window x)
            half = max(0.0, min(c - lx, (lx + lbl.width - gap) - c))   # widest box centred on c inside the label
            lbl.setContentsMargins(int(round(c - half - lx)), 0, int(round(lx + lbl.width - (c + half))), 0)
        except Exception:
            lbl.setContentsMargins(0, 0, 24, 0)

    def _remove_status_line(self):
        lbl = getattr(self, "_status_label", None)
        if lbl is not None:
            mw = slicer.util.mainWindow()
            if mw is not None:
                mw.statusBar().removeWidget(lbl)
            lbl.hide(); lbl.deleteLater()
            self._status_label = None

    def _set_watch(self):
        """Set the solver's display buffers: positions of the shown particles (plus the target's
        neighbours) and IDW displacements of the surface vertices, both computed on the device,
        so each update copies only what is drawn."""
        shown = [p for p in self.particle_sets if p["node"].GetDisplayNode().GetVisibility3D()]
        parts, o = [], 0
        for p in self.particle_sets:
            p["sl"] = None
        for p in shown:
            p["sl"] = slice(o, o + len(p["idx"])); parts.append(p["idx"]); o += len(p["idx"])
        pidx = self.model._label_particles(self.motion_structure)
        self._pro_sl = None
        if len(pidx) >= 4:
            self._pro_sl = slice(o, o + len(pidx)); parts.append(pidx); o += len(pidx)
            self._pro_X0 = self.model.ras0[pidx].astype(float)
        tidx = self.target_tracker.idx
        self._target_sl = None
        if tidx is not None:
            self._target_sl = slice(o, o + len(tidx)); parts.append(np.asarray(tidx)); o += len(tidx)
        K = 8
        vidx, vw, o = [], [], 0
        for sf in self.surfaces:
            wr = sf["warper"]; i, w = wr.idx, wr.w
            if i.shape[1] < K:                      # pad small segments (k < 8) with zero weights
                pad = K - i.shape[1]
                i = np.hstack([i, np.repeat(i[:, :1], pad, 1)]); w = np.hstack([w, np.zeros((len(w), pad), w.dtype)])
            sf["sl"] = slice(o, o + len(i)); vidx.append(i); vw.append(w); o += len(i)
        self.sim.set_display(np.concatenate(parts) if parts else np.zeros(0, np.int64),
                             np.vstack(vidx) if vidx else np.zeros((0, K), np.int64),
                             np.vstack(vw) if vw else np.zeros((0, K), np.float32))
        self._ras = self.model.ras0.copy()          # full array: only the target's particles are refreshed

    @property
    def motion_structure(self):
        return self.model.cfg.get("display", {}).get("motion_structure", "prostate")

    def _log_motion(self, pts):
        """One row per display refresh: time, depth, target now (3), target planned (3),
        structure centroid displacement (3), structure rotation angles about R, A, S (deg)."""
        t = float(self.sim.time)
        if self._motion and abs(self._motion[-1][0] - t) < 1e-12:
            return
        cd, ang = np.zeros(3), np.zeros(3)
        if getattr(self, "_pro_sl", None) is not None:
            X, X0 = pts[self._pro_sl].astype(float), self._pro_X0
            c0, c1 = X0.mean(0), X.mean(0)
            U, _, Vt = np.linalg.svd((X0 - c0).T @ (X - c1))
            Rm = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            ang = np.degrees(np.arctan2([Rm[2, 1], Rm[0, 2], Rm[1, 0]], [Rm[2, 2], Rm[0, 0], Rm[1, 1]]))
            cd = c1 - c0
        ref = (self.target_tracker.reference_position() if self.target_tracker.p0 is not None
               else np.asarray(self.target, float))
        self._motion.append((t, self.needle.depth_mm(), *np.asarray(self.target, float), *ref, *cd, *ang))
        if self.plots is not None:
            self.plots.update()

    def set_show_plots(self, on=True):
        """Needle plots on/off: a layout with the 3D view and four stacked plots against insertion depth
        (axial force, tip deviation from the planned line, target / structure motion, structure rotation),
        updated while the simulation runs. Off restores the previous layout."""
        from .plots import NeedlePlots
        if on and self.plots is None:
            self.plots = NeedlePlots(self)
            self.plots.show()
        elif not on and self.plots is not None:
            self.plots.hide()
            self.plots = None
        return self.plots is not None

    def _update_display(self):
        pts, dv = self.sim.display_data()
        if self.target_tracker.p0 is not None:
            if self._target_sl is not None:
                self._ras[self.target_tracker.idx] = pts[self._target_sl]
            self._follow_target(self._ras)
        self._log_motion(pts)
        for p in self.particle_sets:
            if p["sl"] is not None and p["node"].GetDisplayNode().GetVisibility3D():
                p["view"][:] = pts[p["sl"]]
                p["points"].Modified(); p["poly"].Modified()
        for sf in self.surfaces:
            d = dv[sf["sl"]]
            np.add(sf["warper"].rest, d, out=sf["view"], casting="unsafe")
            sf["disp"][:] = np.sqrt((d * d).sum(1))
            sf["points"].Modified(); sf["disp_vtk"].Modified(); sf["poly"].Modified()
        self._set_needle_polyline(self.needle.centerline())
        if getattr(self, "follow_tip", False):
            self._jump_slices_to_tip()
        if self._field_active():
            self._update_field()
        if self.clip_behind_tip:
            self._update_tip_plane()
            self._apply_clip()
