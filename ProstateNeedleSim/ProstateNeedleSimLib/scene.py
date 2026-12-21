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
from .needle import Needle, needle_config
from .tracking import SurfaceWarper, TissuePoint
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
    def __init__(self, seg_node, config_path, slicertissue_path, dx_mm=None, solver="mpm_explicit",
                 needle_model="flexible", roll_deg=None, speed_mm_s=None, target_ras=None,
                 steps_per_tick=10, tick_ms=20, particle_point_size=4, surfaces_in_3d=False,
                 status_callback=None, log=print):
        import warp as wp
        wp.config.quiet = True
        wp.init()
        self.log = log
        self.status_callback = status_callback
        self.steps_per_tick, self.particle_point_size, self.surfaces_in_3d = steps_per_tick, particle_point_size, surfaces_in_3d
        # device: CUDA if available (PNS_DEVICE overrides); dx: per-device default from the config
        cfg, self.device, dx, _ = load_config(config_path, dx_mm=dx_mm)
        self.seg_node = seg_node
        if seg_node.GetParentTransformNode() is not None:
            log("WARNING: the segmentation is under a transform; the simulation uses its untransformed coordinates")
        tmp = os.path.join(tempfile.gettempdir(), "ProstateNeedleSim_segmentation.seg.nrrd")
        write_segmentation(seg_node, tmp)
        self.model = PelvisModel(tmp, cfg, dx_mm=dx, log=log)
        self.sim = create_solver(solver, self.model, slicertissue_path, device=self.device)
        self.solver_key, self.needle_model = solver, needle_model
        self.ncfg = needle_config(self.model.cfg.get("needle", {}), needle_model,
                                  bevel_angle_deg=roll_deg, insertion_speed_mm_s=speed_mm_s)
        ecfg = self.ncfg.get("entry", {})
        self._ecfg = ecfg
        self.dir0 = np.asarray(ecfg.get("direction", [0, 0, 1]), float); self.dir0 /= np.linalg.norm(self.dir0)
        # target_ras is given in the undeformed (planning) anatomy, like the default
        self.target = np.asarray(target_ras, float) if target_ras is not None else self.default_target()
        self.entry = self._entry_for(self.target)
        self.depth_cmd = 0.0
        self.target_tracker = TissuePoint(self.model)
        where = self.target_tracker.attach(self.target, self.model.ras0)
        log(f"Target {np.round(self.target, 1)} attached to: {where or 'nothing (fixed point in space)'}")
        self._target_prog = self.target.copy()
        self.needle = None
        self._make_nodes()
        self.timer = qt.QTimer()
        self.timer.setInterval(tick_ms)
        self.timer.connect("timeout()", self._tick)
        self.reset()

    # ---------- planning ----------
    def default_target(self):
        dt = self.ncfg.get("default_target", {"segment": "prostate", "offset_mm": [0, 0, 0]})
        P = self.model.ras0[self.model._label_particles(dt.get("segment", "prostate"))]
        return P.mean(0) + np.asarray(dt.get("offset_mm", [0, 0, 0]), float)

    def _entry_for(self, target):
        e = self.model.find_skin_entry(target, self.dir0, skin=self._ecfg.get("skin_segment", "skin"),
                                       gap_mm=float(self._ecfg.get("gap_mm", 2.0)))
        if e is None:
            self.log("No skin on the line through the target: starting just below the lowest modelled tissue")
            e = self.model.find_needle_entry(target, self.dir0)
        return e

    def target_depth(self):
        return float(np.dot(self.target - self.entry, self.dir0))

    # ---------- scene nodes ----------
    def _remove_nodes(self):
        for name in NODE_PREFIXES:
            for n in list(slicer.util.getNodes(name).values()):
                slicer.mrmlScene.RemoveNode(n)

    def _hidden_by_config(self, seg_name, view):
        """True if the configuration's display section hides this segment in view ('3d' or '2d')."""
        pats = self.model.cfg.get("display", {}).get(f"hide_{view}", [])
        return any(p.lower() in seg_name.lower() for p in pats)

    def _make_nodes(self):
        self._remove_nodes()
        self._make_surfaces()
        m = self.model
        self.particle_sets = []
        for li, L in enumerate(m.labels):
            idx = np.flatnonzero(m.label == li)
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
            d.SetColor(*L["color"]); d.SetScalarVisibility(False)
            d.SetRepresentation(0); d.SetPointSize(self.particle_point_size)
            try:
                d.SetRenderPointsAsSpheres(True)
            except AttributeError:
                pass
            hidden = self._hidden_by_config(L["seg"]["name"], "3d")
            d.SetVisibility2D(False); d.SetVisibility3D(not hidden)
            self.particle_sets.append(dict(idx=idx, points=pts, view=view, poly=poly, node=node, hidden=hidden))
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
            surf = vtk.vtkPolyData(); surf.DeepCopy(poly)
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
            d.SetColor(*seg.GetSegment(sid).GetColor()); d.SetScalarVisibility(False)
            d.SetVisibility2D(True); d.SetSliceIntersectionThickness(2)
            d.SetVisibility3D(self.surfaces_in_3d)
            self.surfaces.append(dict(warper=warper, points=pts_vtk, view=view, disp=dv, disp_vtk=da,
                                      poly=surf, node=node))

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
            d = s["node"].GetDisplayNode()
            if what == "segment":
                d.SetScalarVisibility(False)
            else:
                d.SetActiveScalar("displacement_mm", vtk.vtkAssignAttribute.POINT_DATA)
                d.SetAndObserveColorNodeID("vtkMRMLColorTableNodeFileViridis.txt")
                d.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
                d.SetScalarRange(0.0, 6.0)
                d.SetScalarVisibility(True)

    def show_particles(self, show=True, include_hidden=False):
        """Particles in 3D; segments hidden by the configuration (e.g. fascia) stay hidden
        unless include_hidden=True."""
        for p in self.particle_sets:
            if p["hidden"] and not include_hidden:
                continue
            p["node"].GetDisplayNode().SetVisibility3D(bool(show))
        if show:
            self._update_display()

    def show_surfaces_3d(self, show=True):
        for s in self.surfaces:
            s["node"].GetDisplayNode().SetVisibility3D(bool(show))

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
        if reference:
            where = self.target_tracker.attach_reference(ras)
        else:
            where = self.target_tracker.attach(ras, self.sim.positions_ras())
        self._follow_target(self.sim.positions_ras())
        ref = self.target_tracker.reference_position()
        self.log(f"Target: planned (undeformed) {np.round(ref, 1)}, now {np.round(self.target, 1)}, "
                 f"in {where or 'no tissue (fixed point)'}")
        self.entry = self._entry_for(self.target)           # aim at where the target is now
        self.entry_node.SetNthControlPointPosition(0, *self.entry)
        self.needle.T = self.entry.copy(); self.needle.template_cmd = self.entry.copy()
        self.depth_cmd = min(self.depth_cmd, 0.0)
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
    def start(self): self.timer.start()
    def stop(self): self.timer.stop()
    def is_running(self): return self.timer.isActive()

    def reset(self):
        self.sim.reset_state()
        prev = self.needle
        self.needle = Needle(self.ncfg, self.entry, self.dir0)
        if prev is not None:
            self.needle.bevel_deg, self.needle.vmax = prev.bevel_deg, prev.vmax
        self.sim.set_needle(self.needle)
        self.depth_cmd = 0.0
        if self.target_tracker.p0 is not None:
            self._follow_target(self.model.ras0)
        self._update_display()
        self._report(0.0)

    def punctures(self):
        return self.sim.punctured()

    def force_table(self):
        """Columns: time ms, depth mm, tip N, friction N, total N, tip deflection mm."""
        log = np.array(self.needle.log)
        if len(log) == 0:
            return None
        return np.column_stack([log[:, 0] * 1000.0, log[:, 1], log[:, 3], log[:, 4], log[:, 2], log[:, 5]])

    def plot_forces(self):
        arr = self.force_table()
        if arr is None:
            self.log("no needle data yet"); return None
        names = ["time (ms)", "depth (mm)", "tip force (N)", "friction (N)", "total (N)", "tip deflection (mm)"]
        try:
            slicer.util.plot(arr, xColumnIndex=0, columnNames=names, title="Needle forces")
        except Exception as e:
            self.log(f"plot failed: {e}")
        return arr

    def cleanup(self):
        self.stop()
        sdisp = self.seg_node.GetDisplayNode()
        if sdisp is not None:
            for sid in self._hidden:
                sdisp.SetSegmentVisibility(sid, True)
        self._remove_nodes()

    # ---------- loop ----------
    def _tick(self):
        t0 = time.time()
        self._check_target()
        self.needle.tip_cmd = self.needle.T + self.depth_cmd * self.needle.dir
        self.sim.step(self.steps_per_tick)
        self._update_display()
        self._report((time.time() - t0) * 1e3 / self.steps_per_tick)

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
                    entry_ras=[float(v) for v in self.entry],
                    ms_per_step=ms_per_step, running=self.is_running())

    def _report(self, ms_per_step):
        s = self.status(ms_per_step)
        line = (f"t {s['time_ms']:6.0f} ms | depth {s['depth_mm']:5.1f}/{s['planned_depth_mm']:.1f} mm | "
                f"tip: {s['tip_mode']} {s['tip_structure']} | tip {s['tip_force_N']:4.2f} N  friction {s['friction_N']:5.2f} N | "
                f"deflection {s['deflection_mm']:4.2f} mm | to target {s['to_target_mm']:5.1f} mm "
                f"(lateral {s['lateral_error_mm']:4.2f}; target moved {s['target_moved_mm']:4.2f}) | "
                f"roll {s['roll_deg']:.0f} | {s['speed_mm_s']:.0f} mm/s | {s['ms_per_step']:4.1f} ms/step")
        slicer.util.showStatusMessage(line)
        if self.status_callback is not None:
            self.status_callback(s)

    def _update_display(self):
        ras = self.sim.positions_ras()
        u = self.sim.displacement_mm()
        if self.target_tracker.p0 is not None:
            self._follow_target(ras)
        for p in self.particle_sets:
            if p["node"].GetDisplayNode().GetVisibility3D():
                p["view"][:] = ras[p["idx"]]
                p["points"].Modified(); p["poly"].Modified()
        for s in self.surfaces:
            v = s["warper"].warp(u)
            s["view"][:] = v
            s["disp"][:] = np.linalg.norm(v - s["warper"].rest, axis=1)
            s["points"].Modified(); s["disp_vtk"].Modified(); s["poly"].Modified()
        self._set_needle_polyline(self.needle.centerline())
