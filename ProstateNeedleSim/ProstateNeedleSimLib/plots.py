"""Needle plots: a Slicer layout with the 3D view and four stacked charts against insertion depth,
for the last insertion (start of the advance to the stop):

1. axial force resisting insertion (total = tip + shaft friction, tip, friction) and the punctures;
2. tip deviation from the planned straight line (patient right/left, anterior/posterior);
3. target and structure motion (target along the needle and off the needle line, structure centroid);
4. structure rotation about the R, A and S axes.

Data come from the scene's logs (needle log per solver call, tip trace per tick, motion per display
refresh). Charts are refreshed at most every display.plot_refresh_ms while shown.
"""
import time

import numpy as np
import slicer
import vtk

LAYOUT_ID = 9731
TAGS = ("PNSPlot1", "PNSPlot2", "PNSPlot3", "PNSPlot4")
LAYOUT_XML = (
    '<layout type="horizontal" split="true">'
    '<item splitSize="500"><view class="vtkMRMLViewNode" singletontag="1">'
    '<property name="viewlabel" action="default">1</property></view></item>'
    '<item splitSize="500"><layout type="vertical">'
    + "".join(f'<item><view class="vtkMRMLPlotViewNode" singletontag="{t}">'
              f'<property name="viewlabel" action="default">P{i + 1}</property></view></item>'
              for i, t in enumerate(TAGS))
    + "</layout></item></layout>")

COL = {"total": (0.15, 0.15, 0.15), "tip": (0.12, 0.47, 0.71), "friction": (1.0, 0.5, 0.05),
       "punct": (0.84, 0.15, 0.16), "rl": (0.12, 0.47, 0.71), "ap": (1.0, 0.5, 0.05),
       "along": (0.12, 0.47, 0.71), "lat": (0.84, 0.15, 0.16), "cen": (0.17, 0.63, 0.17),
       "rx": (0.12, 0.47, 0.71), "ry": (0.84, 0.15, 0.16), "rz": (0.17, 0.63, 0.17)}


def lateral_basis(d):
    """Unit vectors perpendicular to the needle direction d: e_r (toward patient right, +R) and
    e_a (toward anterior, +A); for an I-S needle these are R and A."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    r = np.array([1.0, 0.0, 0.0]) - d[0] * d
    if np.linalg.norm(r) < 1e-6:
        r = np.array([0.0, 1.0, 0.0]) - d[1] * d
    r /= np.linalg.norm(r)
    a = np.cross(d, r)
    if a[1] < 0:
        a = -a
    return r, a


class NeedlePlots:
    def __init__(self, scene):
        self.sc = scene
        self.prev_layout = None
        self._t = 0.0
        self.charts, self.tables, self.series = {}, {}, {}

    # ---------- nodes ----------
    def _chart(self, key, title, ytitle):
        c = self.charts.get(key)
        if c is None:
            c = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLPlotChartNode", f"MPM plot {key}")
            c.SetXAxisTitle("insertion depth (mm)")
            c.SetYAxisTitle(ytitle)
            c.SetLegendFontSize(11); c.SetAxisTitleFontSize(11); c.SetTitleFontSize(12)
            self.charts[key] = c
        c.SetTitle(title)
        return c

    def _table(self, key):
        t = self.tables.get(key)
        if t is None:
            t = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", f"MPM plot {key} table")
            self.tables[key] = t
        return t

    def _fill(self, key, cols, names, strings=None):
        """Set the table's columns in place (same array objects, so plot views keep their links):
        cols (n, k) floats with names, plus optional string columns {name: values}."""
        tn = self._table(key)
        tab = tn.GetTable()
        want = list(names) + list(strings or {})
        have = [tab.GetColumn(j).GetName() for j in range(tab.GetNumberOfColumns())]
        if have != want:
            tab.Initialize()
            for nm in names:
                a = vtk.vtkDoubleArray(); a.SetName(nm); tab.AddColumn(a)
            for nm in (strings or {}):
                a = vtk.vtkStringArray(); a.SetName(nm); tab.AddColumn(a)
        n = len(cols)
        for j, nm in enumerate(names):
            a = tab.GetColumnByName(nm)
            a.SetNumberOfTuples(n)
            for i in range(n):
                a.SetValue(i, float(cols[i, j]))
            a.Modified()
        for nm, vals in (strings or {}).items():
            a = tab.GetColumnByName(nm)
            a.SetNumberOfValues(len(vals))
            for i, v in enumerate(vals):
                a.SetValue(i, str(v))
            a.Modified()
        tab.Modified(); tn.Modified()
        return tn

    def _series(self, chart, table, name, x, y, color, scatter=False, label=None):
        sid = (chart.GetName(), name)
        s = self.series.get(sid)
        if s is None:                                       # the legend shows the series node name
            s = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLPlotSeriesNode", name)
            chart.AddAndObservePlotSeriesNodeID(s.GetID())
            self.series[sid] = s
        s.SetAndObserveTableNodeID(table.GetID())
        s.SetXColumnName(x); s.SetYColumnName(y)
        s.SetColor(*color)
        if scatter:
            s.SetPlotType(s.PlotTypeScatter)
            s.SetLineStyle(s.LineStyleNone); s.SetMarkerStyle(s.MarkerStyleCircle); s.SetMarkerSize(9)
            if label:
                s.SetLabelColumnName(label)
        else:
            s.SetPlotType(s.PlotTypeScatter)
            s.SetLineStyle(s.LineStyleSolid); s.SetMarkerStyle(s.MarkerStyleNone); s.SetLineWidth(2)
        s.Modified()                                        # redraw with the new table values
        return s

    # ---------- show / hide ----------
    def show(self):
        lm = slicer.app.layoutManager()
        ln = lm.layoutLogic().GetLayoutNode()
        if not ln.IsLayoutDescription(LAYOUT_ID):
            ln.AddLayoutDescription(LAYOUT_ID, LAYOUT_XML)
        else:
            ln.SetLayoutDescription(LAYOUT_ID, LAYOUT_XML)
        if lm.layout != LAYOUT_ID:
            self.prev_layout = lm.layout
        lm.setLayout(LAYOUT_ID)
        self.update(force=True)

    def hide(self):
        lm = slicer.app.layoutManager()
        if lm.layout == LAYOUT_ID and self.prev_layout is not None:
            lm.setLayout(self.prev_layout)
        for n in list(self.series.values()) + list(self.charts.values()) + list(self.tables.values()):
            slicer.mrmlScene.RemoveNode(n)
        for n in list(slicer.util.getNodes("MPM plot *").values()):
            slicer.mrmlScene.RemoveNode(n)
        self.charts, self.tables, self.series = {}, {}, {}

    def _attach_views(self):
        for c in self.charts.values():                      # axes follow the data (auto range on each refresh)
            c.SetXAxisRangeAuto(True); c.SetYAxisRangeAuto(True); c.Modified()
        views = {v.GetSingletonTag(): v for v in slicer.util.getNodesByClass("vtkMRMLPlotViewNode")}
        for tag, key in zip(TAGS, ("force", "deviation", "motion", "rotation")):
            if tag in views and key in self.charts:
                views[tag].SetPlotChartNodeID(self.charts[key].GetID())
        lm = slicer.app.layoutManager()
        for i in range(lm.plotViewCount):
            w = lm.plotWidget(i)
            if w is not None and w.mrmlPlotViewNode().GetSingletonTag() in TAGS:
                w.plotView().fitToContent()

    # ---------- data ----------
    def data(self):
        """Arrays for the last insertion window, or None before any insertion."""
        sc = self.sc
        win = sc.insertion_window()
        if win is None:
            return None
        t0, t1 = win
        eps = 1e-9
        F = sc.force_table()                                     # time ms, depth, tip, friction, total, defl
        F = F[(F[:, 0] / 1000.0 >= t0 - eps) & (F[:, 0] / 1000.0 <= t1 + eps)]
        d = np.asarray(sc.dir0, float); d /= np.linalg.norm(d)
        er, ea = lateral_basis(d)
        E = np.asarray(sc.entry, float)
        tr = np.array(sc._trace) if sc._trace else np.zeros((0, 5))
        tr = tr[(tr[:, 0] >= t0 - eps) & (tr[:, 0] <= t1 + eps)] if len(tr) else tr
        dev = None
        if len(tr):
            rel = tr[:, 2:5] - E
            dev = np.column_stack([tr[:, 1], rel @ er, rel @ ea])
        mo = np.array(sc._motion) if sc._motion else np.zeros((0, 17))
        mo = mo[(mo[:, 0] >= t0 - eps) & (mo[:, 0] <= t1 + eps)] if len(mo) else mo
        mot = rot = None
        if len(mo):
            tg = mo[:, 2:5]
            along = (tg - tg[0]) @ d
            off = tg - E - np.outer((tg - E) @ d, d)
            mot = np.column_stack([mo[:, 1], along, np.linalg.norm(off, axis=1),
                                   np.linalg.norm(mo[:, 8:11], axis=1)])
            rot = np.column_stack([mo[:, 1], mo[:, 11], mo[:, 12], mo[:, 13]])
            # targeting error at the end, perpendicular to the needle: tip offset - target offset
            if len(tr):
                tip_lat = tr[-1, 2:5] - E - np.dot(tr[-1, 2:5] - E, d) * d
                tg_lat = off[-1]
                self.summary = (np.linalg.norm(tip_lat - tg_lat), np.linalg.norm(tip_lat), np.linalg.norm(tg_lat))
        punct = [e for e in sc.sim.punctured() if t0 - eps <= e[0] <= t1 + eps]
        return dict(F=F, dev=dev, mot=mot, rot=rot, punct=punct, er=er, ea=ea)

    def update(self, force=False):
        now = time.time()
        ms = float(self.sc.model.cfg.get("display", {}).get("plot_refresh_ms", 1000))
        if not force and now - self._t < ms / 1000.0:
            return
        self._t = now
        self.summary = None
        D = self.data()
        if D is not None and len(D["F"]) < 2:              # a line needs two points
            D = None
        if D is None:
            for key, title, yt in (("force", "Axial force (no insertion yet)", "force (N)"),
                                   ("deviation", "Tip deviation from the planned line", "mm"),
                                   ("motion", "Target and prostate motion", "mm"),
                                   ("rotation", "Prostate rotation", "deg")):
                self._chart(key, title, yt)
            self._attach_views()
            return
        name = self.sc.motion_structure
        F = D["F"]
        c = self._chart("force", "Axial force resisting insertion (N)", "force (N)")
        t = self._fill("force", F[:, [1, 4, 2, 3]], ["depth", "total", "tip", "friction"])
        self._series(c, t, "Total = tip + shaft friction", "depth", "total", COL["total"])
        self._series(c, t, "Tip (press / puncture / cutting)", "depth", "tip", COL["tip"])
        self._series(c, t, "Shaft friction", "depth", "friction", COL["friction"])
        P = D["punct"]
        pc = np.array([[e[1], e[3]] for e in P]) if P else np.zeros((0, 2))
        tp = self._fill("punct", pc, ["depth", "force"], strings={"structure": [e[2] for e in P]})
        self._series(c, tp, "Punctures (tip force; hover: structure)", "depth", "force", COL["punct"],
                     scatter=True, label="structure")
        if D["dev"] is not None and len(D["dev"]) >= 2:
            dv = D["dev"]
            title = (f"Tip deviation from the planned line (mm): end R/L {dv[-1, 1]:+.1f}, "
                     f"A/P {dv[-1, 2]:+.1f}")
            c = self._chart("deviation", title, "deviation (mm)")
            t = self._fill("deviation", dv, ["depth", "rl", "ap"])
            self._series(c, t, "Right (+) / left (-)", "depth", "rl", COL["rl"])
            self._series(c, t, "Anterior (+) / posterior (-)", "depth", "ap", COL["ap"])
        if D["mot"] is not None and len(D["mot"]) >= 2:
            title = f"Target and {name} motion (mm)"
            if self.summary is not None:
                e, p, g = self.summary
                title += f": end lateral error {e:.1f} (needle off line {p:.1f}, target off line {g:.1f})"
            c = self._chart("motion", title, "displacement (mm)")
            t = self._fill("motion", D["mot"], ["depth", "along", "lat", "cen"])
            self._series(c, t, "Target along the needle (+ = pushed deeper)", "depth", "along", COL["along"])
            self._series(c, t, "Target off the planned line", "depth", "lat", COL["lat"])
            self._series(c, t, f"{name.capitalize()} centroid displacement", "depth", "cen", COL["cen"])
            c = self._chart("rotation", f"{name.capitalize()} rotation from rest (deg)", "rotation (deg)")
            t = self._fill("rotation", D["rot"], ["depth", "rx", "ry", "rz"])
            self._series(c, t, "About R (sagittal tilt)", "depth", "rx", COL["rx"])
            self._series(c, t, "About A (coronal, Lagerburg)", "depth", "ry", COL["ry"])
            self._series(c, t, "About S (axial)", "depth", "rz", COL["rz"])
        self._attach_views()
