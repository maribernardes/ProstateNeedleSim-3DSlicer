"""ProstateNeedleSim: transperineal prostate needle insertion with deformable pelvic anatomy.

Scripted module. The simulation core is in ProstateNeedleSimLib (no Slicer dependency except
ProstateNeedleSimLib.scene). Tissue mechanics uses kernels from Steve Pieper's SlicerTissue
(https://github.com/pieper/SlicerTissue), located through the "SlicerTissue folder" setting.
"""
import importlib, json, os

import ctk, qt, slicer
from slicer.ScriptedLoadableModule import (ScriptedLoadableModule, ScriptedLoadableModuleWidget,
                                           ScriptedLoadableModuleLogic, ScriptedLoadableModuleTest)

SETTINGS = "ProstateNeedleSim"
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(MODULE_DIR, "Resources", "Configs", "default_config.json")


def ensure_dependencies():
    """Install Python packages the simulation needs into Slicer's Python, if missing."""
    for pkg, mod in (("warp-lang", "warp"), ("scipy", "scipy")):
        try:
            __import__(mod)
        except ImportError:
            if not slicer.util.confirmOkCancelDisplay(f"ProstateNeedleSim needs the Python package '{pkg}'. Install it now?"):
                raise ImportError(f"{pkg} is required")
            slicer.util.pip_install(pkg)


class ProstateNeedleSim(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        parent.title = "Prostate Needle Sim"
        parent.categories = ["Simulation"]
        parent.dependencies = []
        parent.contributors = ["ProstateNeedleSim authors"]
        parent.helpText = (
            "Physics-based simulation of transperineal prostate needle insertion: deformable pelvic "
            "anatomy (material point method, built from a segmentation) and a flexible bevel-tip needle. "
            "Set the SlicerTissue folder, choose the segmentation, build, then insert the needle.")
        parent.acknowledgementText = (
            "Tissue mechanics kernels from SlicerTissue by Steve Pieper (https://github.com/pieper/SlicerTissue).")


class ProstateNeedleSimWidget(ScriptedLoadableModuleWidget):
    @staticmethod
    def _initialSlicerTissuePath(saved):
        """The saved path if it is a usable SlicerTissue checkout; otherwise a 'SlicerTissue' folder
        next to this repository (development layout), if present; otherwise the saved value."""
        from ProstateNeedleSimLib.slicertissue import check_slicertissue_path
        if saved and check_slicertissue_path(saved) is None:
            return saved
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        guess = os.path.join(os.path.dirname(repo), "SlicerTissue")
        if check_slicertissue_path(guess) is None:
            if saved:
                print(f"ProstateNeedleSim: saved SlicerTissue folder {saved} is not usable; using {guess}")
            return guess
        return saved

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = ProstateNeedleSimLogic()
        s = qt.QSettings()

        # Two tabs: configuration (Setup) and running (Run)
        self.tabs = qt.QTabWidget()
        self.layout.addWidget(self.tabs)
        setupTab = qt.QWidget(); setupLay = qt.QVBoxLayout(setupTab)
        runTab = qt.QWidget(); runLay = qt.QVBoxLayout(runTab)
        self.tabs.addTab(setupTab, "1. Setup")
        self.tabs.addTab(runTab, "2. Run")
        self.runTabIndex = 1
        intro = qt.QLabel("Choose the segmentation, target and model, then build.")
        intro.wordWrap = True; setupLay.addWidget(intro)

        # --- Inputs ---
        box = ctk.ctkCollapsibleButton(); box.text = "Inputs"; setupLay.addWidget(box)
        form = qt.QFormLayout(box)
        self.segSelector = slicer.qMRMLNodeComboBox()
        self.segSelector.nodeTypes = ["vtkMRMLSegmentationNode"]
        self.segSelector.noneEnabled = False; self.segSelector.addEnabled = False; self.segSelector.removeEnabled = False
        self.segSelector.setMRMLScene(slicer.mrmlScene)
        self.segSelector.toolTip = "Pelvic segmentation (segment names are matched by the configuration)"
        form.addRow("Segmentation:", self.segSelector)
        self.tissuePath = ctk.ctkPathLineEdit()
        self.tissuePath.filters = ctk.ctkPathLineEdit.Dirs
        self.tissuePath.currentPath = self._initialSlicerTissuePath(s.value(f"{SETTINGS}/SlicerTissuePath", ""))
        self.tissuePath.toolTip = "Folder of your SlicerTissue checkout (https://github.com/pieper/SlicerTissue)"
        form.addRow("SlicerTissue folder:", self.tissuePath)
        self.configPath = ctk.ctkPathLineEdit()
        self.configPath.filters = ctk.ctkPathLineEdit.Files
        self.configPath.nameFilters = ["*.json"]
        self.configPath.currentPath = s.value(f"{SETTINGS}/ConfigPath", DEFAULT_CONFIG)
        self.configPath.toolTip = "Anatomy / material / needle configuration (JSON)"
        form.addRow("Configuration:", self.configPath)

        # --- Target ---
        box = ctk.ctkCollapsibleButton(); box.text = "Target"; setupLay.addWidget(box)
        form = qt.QFormLayout(box)
        self.rasRadio = qt.QRadioButton("RAS coordinates")
        self.markupRadio = qt.QRadioButton("Markup point")
        self.rasRadio.checked = True
        self.targetGroup = qt.QButtonGroup(); self.targetGroup.addButton(self.rasRadio); self.targetGroup.addButton(self.markupRadio)
        row = qt.QHBoxLayout(); row.addWidget(self.rasRadio); row.addWidget(self.markupRadio); row.addStretch(1)
        form.addRow("Target type:", row)
        self.rasWidget = ctk.ctkCoordinatesWidget()
        self.rasWidget.dimension = 3; self.rasWidget.decimals = 1; self.rasWidget.singleStep = 0.5
        self.rasWidget.minimum = -1000.0; self.rasWidget.maximum = 1000.0
        self.rasWidget.coordinates = "0,0,0"
        self.rasWidget.toolTip = "Target R, A, S (mm) in the undeformed (planning) anatomy"
        self.centroidButton = qt.QPushButton("Prostate centroid")
        self.centroidButton.toolTip = "Fill in the default target from the configuration (centroid of the prostate segment)"
        row = qt.QHBoxLayout(); row.addWidget(self.rasWidget, 1); row.addWidget(self.centroidButton)
        form.addRow("R, A, S (mm):", row)
        self.markupSelector = slicer.qMRMLNodeComboBox()
        self.markupSelector.nodeTypes = ["vtkMRMLMarkupsFiducialNode"]
        self.markupSelector.noneEnabled = True; self.markupSelector.addEnabled = True
        self.markupSelector.removeEnabled = False; self.markupSelector.renameEnabled = True
        self.markupSelector.baseName = "Needle target"
        self.markupSelector.setMRMLScene(slicer.mrmlScene)
        self.markupSelector.toolTip = "Point list whose first point is the target"
        self.placeWidget = slicer.qSlicerMarkupsPlaceWidget()
        self.placeWidget.setMRMLScene(slicer.mrmlScene)
        self.placeWidget.placeMultipleMarkups = slicer.qSlicerMarkupsPlaceWidget.ForcePlaceSingleMarkup
        self.placeWidget.buttonsVisible = False; self.placeWidget.placeButton().show()
        row = qt.QHBoxLayout(); row.addWidget(self.markupSelector, 1); row.addWidget(self.placeWidget)
        form.addRow("Markup point:", row)
        self.targetReadout = qt.QLabel("Current target: (build first)"); self.targetReadout.wordWrap = True
        form.addRow(self.targetReadout)
        self._rasEdited = False

        # --- Needle path (guide) ---
        box = ctk.ctkCollapsibleButton(); box.text = "Needle path"; setupLay.addWidget(box)
        form = qt.QFormLayout(box)
        self.straightRadio = qt.QRadioButton("Straight (config direction, I-S)")
        self.entryRadio = qt.QRadioButton("Through skin entry point")
        self.straightRadio.checked = True
        self.entryGroup = qt.QButtonGroup(); self.entryGroup.addButton(self.straightRadio); self.entryGroup.addButton(self.entryRadio)
        row = qt.QHBoxLayout(); row.addWidget(self.straightRadio); row.addWidget(self.entryRadio); row.addStretch(1)
        form.addRow("Path:", row)
        self.entrySelector = slicer.qMRMLNodeComboBox()
        self.entrySelector.nodeTypes = ["vtkMRMLMarkupsFiducialNode"]
        self.entrySelector.noneEnabled = True; self.entrySelector.addEnabled = True
        self.entrySelector.removeEnabled = False; self.entrySelector.renameEnabled = True
        self.entrySelector.baseName = "Needle skin entry"
        self.entrySelector.setMRMLScene(slicer.mrmlScene)
        self.entrySelector.toolTip = "Point list whose first point is the skin entry point (planning anatomy): the needle goes from it to the target"
        self.entryPlaceWidget = slicer.qSlicerMarkupsPlaceWidget()
        self.entryPlaceWidget.setMRMLScene(slicer.mrmlScene)
        self.entryPlaceWidget.placeMultipleMarkups = slicer.qSlicerMarkupsPlaceWidget.ForcePlaceSingleMarkup
        self.entryPlaceWidget.buttonsVisible = False; self.entryPlaceWidget.placeButton().show()
        row = qt.QHBoxLayout(); row.addWidget(self.entrySelector, 1); row.addWidget(self.entryPlaceWidget)
        form.addRow("Skin entry point:", row)
        self.guideGapSpin = qt.QDoubleSpinBox(); self.guideGapSpin.setRange(-1.0, 100.0); self.guideGapSpin.setDecimals(1)
        self.guideGapSpin.setSuffix(" mm"); self.guideGapSpin.singleStep = 1.0
        self.guideGapSpin.value = -1.0          # lowest value = the configuration's value (shown by _updateGuideGapDefault)
        self.guideGapSpin.toolTip = ("Distance from the needle guide (template, where the needle is held) to the skin, "
                                     "along the needle. 0 = guide touching the perineum. The lowest setting uses the configuration's value, "
                                     "shown with the file and key it comes from.")
        form.addRow("Guide to skin:", self.guideGapSpin)

        # --- Model ---
        box = ctk.ctkCollapsibleButton(); box.text = "Model"; setupLay.addWidget(box)
        form = qt.QFormLayout(box)
        from ProstateNeedleSimLib import SOLVERS, NEEDLE_MODELS
        self.solverCombo = qt.QComboBox()
        for key, d in SOLVERS.items():
            self.solverCombo.addItem(d["label"], key)
            self.solverCombo.setItemData(self.solverCombo.count - 1, d["description"], qt.Qt.ToolTipRole)
        form.addRow("Tissue model:", self.solverCombo)
        self.needleModelCombo = qt.QComboBox()
        for key, d in NEEDLE_MODELS.items():
            self.needleModelCombo.addItem(d["label"], key)
        form.addRow("Needle model:", self.needleModelCombo)
        self.dxSpin = qt.QDoubleSpinBox()
        self.dxSpin.setRange(0.0, 10.0); self.dxSpin.setSingleStep(0.5); self.dxSpin.setDecimals(1)
        self.dxSpin.setSuffix(" mm"); self.dxSpin.setSpecialValueText("auto (config: 8 mm CPU / 3 mm GPU)")
        self.dxSpin.value = 0.0
        self.dxSpin.toolTip = "MPM grid spacing (particles are placed at half this spacing)"
        form.addRow("Grid spacing:", self.dxSpin)
        self.gridCombo = qt.QComboBox()
        self.gridCombo.addItem("from configuration (multi-level at 3 mm, uniform at 8 mm)", "config")
        self.gridCombo.addItem("uniform", "uniform")
        self.gridCombo.addItem("multi-level (fine around the planned path)", "multilevel")
        self.gridCombo.toolTip = ("Multi-level grid: the grid spacing around the planned needle path and the prostate, "
                                  "2x and 4x coarser further away (config 'refinement'; about 15x fewer particles at "
                                  "3 mm). It is refined around the target and entry chosen here: re-picking a target "
                                  "far from it after Build needs a rebuild.")
        form.addRow("Grid levels:", self.gridCombo)
        self.buildButton = qt.QPushButton("Build simulation")
        self.buildButton.toolTip = "Build particles, bone surface, anchors and needle from the segmentation (rebuilds if one exists)"
        self.buildButton.minimumHeight = 32
        setupLay.addWidget(self.buildButton)
        setupLay.addStretch(1)

        # Run tab: summary of what is built
        summaryBox = qt.QGroupBox("Built simulation"); runLay.addWidget(summaryBox)
        sl = qt.QVBoxLayout(summaryBox)
        self.modelSummary = qt.QLabel("Nothing built yet: use the Setup tab."); self.modelSummary.wordWrap = True
        self.targetRunReadout = qt.QLabel(""); self.targetRunReadout.wordWrap = True
        sl.addWidget(self.modelSummary); sl.addWidget(self.targetRunReadout)

        # --- Simulation ---
        box = ctk.ctkCollapsibleButton(); box.text = "Simulation"; runLay.addWidget(box)
        lay = qt.QHBoxLayout(box)
        self.runButton = qt.QPushButton("Pause"); self.runButton.checkable = True
        self.resetButton = qt.QPushButton("Reset")
        self.cleanupButton = qt.QPushButton("Remove simulation")
        for b in (self.runButton, self.resetButton, self.cleanupButton):
            lay.addWidget(b)

        # --- Needle ---
        box = ctk.ctkCollapsibleButton(); box.text = "Needle"; runLay.addWidget(box)
        form = qt.QFormLayout(box)
        self.rollSpin = qt.QSpinBox(); self.rollSpin.setRange(0, 359); self.rollSpin.setWrapping(True)
        self.rollSpin.setSuffix(" deg"); self.rollSpin.singleStep = 15
        self.rollSpin.toolTip = ("Tip orientation alpha (Ma et al., IEEE EMBC 2025): direction the bevel face looks. "
                                 "0 = 12 o'clock (anterior), clockwise as seen by the operator (90 = 3 o'clock = patient left). "
                                 "The sharp point is opposite, at alpha + 180.")
        self.rollLabel = qt.QLabel("")
        row = qt.QHBoxLayout(); row.addWidget(self.rollSpin); row.addWidget(self.rollLabel)
        form.addRow("Roll:", row)
        self.speedSpin = qt.QDoubleSpinBox(); self.speedSpin.setRange(1.0, 200.0); self.speedSpin.setSuffix(" mm/s")
        self.speedSpin.value = 50.0
        form.addRow("Insertion speed:", self.speedSpin)
        self.depthSpin = qt.QDoubleSpinBox(); self.depthSpin.setRange(0.0, 200.0); self.depthSpin.setSuffix(" mm")
        self.depthSpin.toolTip = "Depth beyond the entry point"
        self.depthButton = qt.QPushButton("Go to depth")
        row = qt.QHBoxLayout(); row.addWidget(self.depthSpin); row.addWidget(self.depthButton)
        form.addRow("Depth:", row)
        self.insertButton = qt.QPushButton("Insert to planned depth")
        self.insertButton.toolTip = "Insert to the target depth computed now (the needle does not follow the target afterwards)"
        self.withdrawButton = qt.QPushButton("Withdraw")
        row = qt.QHBoxLayout(); row.addWidget(self.insertButton); row.addWidget(self.withdrawButton)
        form.addRow(row)

        # --- Display ---
        box = ctk.ctkCollapsibleButton(); box.text = "Display"; box.collapsed = True; runLay.addWidget(box)
        form = qt.QFormLayout(box)
        self.view3dCombo = qt.QComboBox()
        for text, key in (("Config default", ""), ("Particles", "particles"), ("Surfaces", "surfaces"), ("Both", "both")):
            self.view3dCombo.addItem(text, key)
        self.view3dCombo.toolTip = ("What the 3D view shows: the MPM particles, the deforming segment surfaces "
                                    "(lighter: particle positions are then not copied from the device), or both. "
                                    "Slice views always show the deforming surfaces.")
        self.view3dLabel = qt.QLabel("")
        row = qt.QHBoxLayout(); row.addWidget(self.view3dCombo); row.addWidget(self.view3dLabel)
        form.addRow("3D view:", row)
        self.opacitySlider = ctk.ctkSliderWidget()
        self.opacitySlider.minimum, self.opacitySlider.maximum = 0, 100
        self.opacitySlider.singleStep, self.opacitySlider.decimals, self.opacitySlider.value = 5, 0, 100
        self.opacitySlider.suffix = " %"
        self.opacitySlider.toolTip = ("Opacity of the deforming surfaces in the 3D view, applied on top of each segment's "
                                      "own opacity (display.opacity_3d: the skin stays lighter). Slice views are not affected.")
        form.addRow("Surface opacity (3D):", self.opacitySlider)
        self.clipCheck = qt.QCheckBox("Hide tissue behind the needle tip (3D)")
        self.clipCheck.toolTip = ("Clip the 3D view with a plane through the needle tip, perpendicular to the needle "
                                  "at the tip: only tissue ahead of the tip is shown. Slice views are not clipped.")
        self.dispCheck = qt.QCheckBox("Colour surfaces by displacement (0-6 mm)")
        self.followCheck = qt.QCheckBox("Slice views follow the needle tip")
        self.followCheck.toolTip = ("Move each slice view along its normal so that it passes through the needle tip "
                                    "while the needle moves (orientation and zoom are kept).")
        form.addRow(self.clipCheck)
        form.addRow(self.followCheck)
        form.addRow(self.dispCheck)
        self.fieldCheck = qt.QCheckBox("Show deformation field (slice views)")
        self.fieldCheck.toolTip = ("The tissue deformation as a transform node ('MPM deformation field'): arrows "
                                   "coloured by displacement in the slice views, updated while the simulation runs. "
                                   "Display modes (grid, contours, 3D) are in the Transforms module; a node placed "
                                   "under the transform is shown deformed.")
        form.addRow(self.fieldCheck)
        self.warpCheck = qt.QCheckBox("Deform volume:")
        self.warpCheck.toolTip = ("Show the selected scalar volume deformed with the tissue: it is placed under the "
                                  "deformation field transform (updated while the simulation runs) and resampled by "
                                  "Slicer for display; its voxels are not changed. Unticking restores its previous "
                                  "transform. Outside the tissue the field is zero.")
        self.warpSelector = slicer.qMRMLNodeComboBox()
        self.warpSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.warpSelector.noneEnabled = True; self.warpSelector.addEnabled = False
        self.warpSelector.removeEnabled = False
        self.warpSelector.setMRMLScene(slicer.mrmlScene)
        self.warpSelector.toolTip = "Scalar volume (for example the planning image) to deform with the tissue"
        row = qt.QHBoxLayout(); row.addWidget(self.warpCheck); row.addWidget(self.warpSelector, 1)
        form.addRow(row)
        self.plotCheck = qt.QCheckBox("Show needle plots (3D view + plots layout)")
        self.plotCheck.toolTip = ("Switch to a layout with the 3D view and four plots against insertion depth, for the "
                                  "last insertion: axial force (total, tip, shaft friction, punctures), tip deviation "
                                  "from the planned line, target and prostate motion, prostate rotation. Updated "
                                  "while the simulation runs; unchecking restores the previous layout.")
        form.addRow(self.plotCheck)
        self.punctureButton = qt.QPushButton("List punctures")
        form.addRow(self.punctureButton)

        # --- Status ---
        box = ctk.ctkCollapsibleButton(); box.text = "Status"; runLay.addWidget(box)
        lay = qt.QVBoxLayout(box)
        self.statusLabel = qt.QLabel("Not built."); self.statusLabel.wordWrap = True
        self.statusLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        lay.addWidget(self.statusLabel)
        runLay.addStretch(1)

        # connections
        self.buildButton.connect("clicked()", self.onBuild)
        self.rollSpin.connect("valueChanged(int)", self.onRoll)
        self.speedSpin.connect("valueChanged(double)", self.onSpeed)
        self.depthButton.connect("clicked()", lambda: self._do(lambda sc: sc.set_depth(self.depthSpin.value)))
        self.insertButton.connect("clicked()", lambda: self._do(lambda sc: sc.insert()))
        self.withdrawButton.connect("clicked()", lambda: self._do(lambda sc: sc.withdraw()))
        self.runButton.connect("toggled(bool)", self.onPauseToggled)
        self.resetButton.connect("clicked()", lambda: self._do(lambda sc: sc.reset()))
        self.cleanupButton.connect("clicked()", self.onCleanup)
        self.view3dCombo.connect("currentIndexChanged(int)", self.onView3d)
        self.clipCheck.connect("toggled(bool)", lambda v: self._do(lambda sc: sc.set_clip_behind_tip(v), quiet=True))
        self.opacitySlider.connect("valueChanged(double)",
                                   lambda v: self._do(lambda sc: sc.set_surface_opacity(v / 100.0), quiet=True))
        self.followCheck.connect("toggled(bool)", lambda v: self._do(lambda sc: sc.set_follow_tip(v), quiet=True))
        self.dispCheck.connect("toggled(bool)", lambda v: self._do(lambda sc: sc.color_by("displacement" if v else "segment"), quiet=True))
        self.fieldCheck.connect("toggled(bool)", lambda v: self._do(lambda sc: sc.set_show_field(v), quiet=True))
        self.warpCheck.connect("toggled(bool)", lambda v: self.onWarpVolume())
        self.warpSelector.connect("currentNodeChanged(vtkMRMLNode*)", lambda n: self.onWarpVolume())
        self.plotCheck.connect("toggled(bool)", lambda v: self._do(lambda sc: sc.set_show_plots(v), quiet=True))
        self.punctureButton.connect("clicked()", self.onPunctures)
        self.rasRadio.connect("toggled(bool)", lambda v: self.onTargetType())
        self.markupSelector.connect("currentNodeChanged(vtkMRMLNode*)", lambda n: self.placeWidget.setCurrentNode(n))
        self.straightRadio.connect("toggled(bool)", lambda v: self.onEntryType())
        self.entrySelector.connect("currentNodeChanged(vtkMRMLNode*)", lambda n: self.entryPlaceWidget.setCurrentNode(n))
        self.onEntryType()
        self.configPath.connect("currentPathChanged(QString)", lambda p: self._updateGuideGapDefault())
        self._updateGuideGapDefault()
        self.centroidButton.connect("clicked()", lambda: self.fillCentroid(quiet=False))
        self.segSelector.connect("currentNodeChanged(vtkMRMLNode*)", lambda n: self.fillCentroid(quiet=True, only_if_unset=True))
        self.rasWidget.connect("coordinatesChanged(double*)", lambda *a: setattr(self, "_rasEdited", True))
        self.onTargetType()
        self._updateButtons()
        # the segmentation selector may already hold a node (e.g. after a module reload), in which case
        # currentNodeChanged has fired before the connection: fill the default target now
        self.fillCentroid(quiet=True, only_if_unset=True)

    # ---------- helpers ----------
    def _do(self, fn, quiet=False):
        sc = self.logic.scene
        if sc is None:
            if not quiet:
                slicer.util.warningDisplay("Build the simulation first.")
            return
        fn(sc)
        self._updateButtons()

    def _updateButtons(self):
        built = self.logic.scene is not None
        for w in (self.rollSpin, self.speedSpin, self.depthSpin, self.depthButton, self.insertButton,
                  self.withdrawButton, self.runButton, self.resetButton, self.cleanupButton,
                  self.punctureButton):
            w.enabled = built
        if built:
            running = self.logic.scene.is_running()
            self.runButton.blockSignals(True)
            self.runButton.checked = not running
            started = getattr(self.logic.scene.sim, "time", 0.0) > 0.0
            self.runButton.text = "Pause" if running else ("Resume" if started else "Start")
            self.runButton.blockSignals(False)

    # ---------- slots ----------
    def onWarpVolume(self):
        vol = self.warpSelector.currentNode() if self.warpCheck.checked else None
        self._do(lambda sc: sc.set_warp_volume(vol), quiet=True)

    def onBuild(self):
        from ProstateNeedleSimLib import check_slicertissue_path
        seg = self.segSelector.currentNode()
        if seg is None:
            slicer.util.errorDisplay("Select a segmentation."); return
        err = check_slicertissue_path(self.tissuePath.currentPath)
        if err:
            slicer.util.errorDisplay(f"SlicerTissue folder: {err}"); return
        if not os.path.isfile(self.configPath.currentPath):
            slicer.util.errorDisplay("Configuration file not found."); return
        s = qt.QSettings()
        s.setValue(f"{SETTINGS}/SlicerTissuePath", self.tissuePath.currentPath)
        s.setValue(f"{SETTINGS}/ConfigPath", self.configPath.currentPath)
        try:
            ensure_dependencies()
        except ImportError as e:
            slicer.util.errorDisplay(str(e)); return
        target = self._guiTarget()
        if target is None:
            return
        entry_pt = None
        if self.entryRadio.checked:
            entry_pt = self._markupPoint(self.entrySelector, "Path is 'Through skin entry point'")
            if entry_pt is None:
                return
        self.statusLabel.text = "Building... (Slicer is busy for a few seconds)"
        slicer.app.processEvents()
        with slicer.util.tryWithErrorDisplay("Could not build the simulation.", waitCursor=True):
            sc = self.logic.build(
                seg, self.configPath.currentPath, self.tissuePath.currentPath,
                dx_mm=self.dxSpin.value or None, solver=self.solverCombo.currentData,
                needle_model=self.needleModelCombo.currentData, target_ras=target,
                guide_gap_mm=(self.guideGapSpin.value if self.guideGapSpin.value >= 0.0 else None),
                entry_point_ras=entry_pt, multilevel={"uniform": False, "multilevel": True}.get(self.gridCombo.currentData),
                status_callback=self.onStatus, log=print,
                view_3d=self.view3dCombo.currentData or None)
            self.rollSpin.blockSignals(True); self.rollSpin.value = int(round(sc.needle.bevel_deg)); self.rollSpin.blockSignals(False)
            self.onRoll(self.rollSpin.value, apply=False)
            self.speedSpin.blockSignals(True); self.speedSpin.value = sc.needle.vmax * 1000.0; self.speedSpin.blockSignals(False)
            self.depthSpin.value = round(sc.target_depth(), 1)
            self._sync_view3d(sc)
            self.clipCheck.blockSignals(True); self.clipCheck.checked = sc.clip_behind_tip; self.clipCheck.blockSignals(False)
            sc.set_surface_opacity(self.opacitySlider.value / 100.0)  # keep the slider's value across rebuilds
            if self.fieldCheck.checked:                         # keep the user's choice across rebuilds
                sc.set_show_field(True)
            else:
                self.fieldCheck.blockSignals(True); self.fieldCheck.checked = sc.show_field; self.fieldCheck.blockSignals(False)
            self.onWarpVolume()                                # keep the deformed volume across rebuilds
            if self.plotCheck.checked:
                sc.set_show_plots(True)
            else:
                self.plotCheck.blockSignals(True); self.plotCheck.checked = sc.plots is not None; self.plotCheck.blockSignals(False)
            if self.followCheck.checked:                        # keep the user's choice across rebuilds
                sc.set_follow_tip(True)
            else:
                self.followCheck.blockSignals(True); self.followCheck.checked = sc.follow_tip; self.followCheck.blockSignals(False)
            m = sc.model
            self.modelSummary.text = (f"{self.solverCombo.currentText}, needle: {self.needleModelCombo.currentText}. "
                                      f"{m.n:,} particles, {m.level_summary()}, on {sc.device}. "
                                      f"Segmentation: {seg.GetName()}.")
            self.rasWidget.blockSignals(True)
            self.rasWidget.coordinates = ",".join(f"{v:.1f}" for v in sc.target_tracker.reference_position())
            self.rasWidget.blockSignals(False)
            self._showTarget(sc.status())
            # the simulation waits after Build: it starts with Start (Simulation) or Insert / Go to depth
            self.tabs.setCurrentIndex(self.runTabIndex)
        self._updateButtons()

    # ---------- target ----------
    def onTargetType(self):
        ras = self.rasRadio.checked
        self.rasWidget.enabled = ras
        self.centroidButton.enabled = ras
        self.markupSelector.enabled = not ras
        self.placeWidget.enabled = not ras

    def _updateGuideGapDefault(self):
        """Show the configuration's guide gap, and where it comes from, as the spin box's lowest value."""
        path = self.configPath.currentPath
        try:
            ecfg = json.load(open(path)).get("needle", {}).get("entry", {})
            key = "guide_gap_mm" if "guide_gap_mm" in ecfg else "gap_mm"
            g = float(ecfg.get(key, 2.0))
            src = f"{os.path.basename(path)}: needle.entry.{key}" if key in ecfg else "built-in default"
            self.guideGapSpin.specialValueText = f"{g:g} mm ({src})"
        except Exception:
            self.guideGapSpin.specialValueText = "configuration value (file not readable)"

    def onEntryType(self):
        on = self.entryRadio.checked
        self.entrySelector.enabled = on
        self.entryPlaceWidget.enabled = on

    def _markupPoint(self, selector, what):
        """First point of the selected point list (RAS mm), or None with a message."""
        node = selector.currentNode()
        if node is None or node.GetNumberOfDefinedControlPoints() < 1:
            slicer.util.warningDisplay(f"{what}: select a point list and place a point first.")
            return None
        p = [0.0, 0.0, 0.0]
        node.GetNthControlPointPositionWorld(0, p)
        return p

    def _guiTarget(self):
        """Active target (RAS mm), or None (with a message) if the markup point is missing."""
        if self.rasRadio.checked:
            return [float(v) for v in self.rasWidget.coordinates.split(",")]
        node = self.markupSelector.currentNode()
        if node is None or node.GetNumberOfDefinedControlPoints() < 1:
            slicer.util.warningDisplay("Target type is 'Markup point': select a point list and place a point first.")
            return None
        p = [0.0, 0.0, 0.0]
        node.GetNthControlPointPositionWorld(0, p)
        return p

    def fillCentroid(self, quiet=False, only_if_unset=False):
        """Fill the RAS fields with the configuration's default target (segment centroid + offset)."""
        if only_if_unset and self._rasEdited:
            return
        seg = self.segSelector.currentNode()
        if seg is None or not os.path.isfile(self.configPath.currentPath):
            if not quiet:
                slicer.util.warningDisplay("Select a segmentation (and a configuration file) first.")
            return
        try:
            c = self.logic.default_target(seg, self.configPath.currentPath)
        except Exception as e:
            if not quiet:
                slicer.util.warningDisplay(f"Could not compute the default target: {e}")
            return
        self.rasWidget.blockSignals(True)
        self.rasWidget.coordinates = ",".join(f"{v:.1f}" for v in c)
        self.rasWidget.blockSignals(False)
        self._rasEdited = False

    def _showTarget(self, s):
        t, r = s["target_ras"], s["target_ref_ras"]
        where = s["target_structure"] or "no tissue (fixed point)"
        lock = "  [locked: needle inserted]" if s["target_locked"] else ""
        self.targetRunReadout.text = (f"Target in {where}: planned R {r[0]:.1f}, A {r[1]:.1f}, S {r[2]:.1f}; "
                                      f"now R {t[0]:.1f}, A {t[1]:.1f}, S {t[2]:.1f} (moved {s['target_moved_mm']:.2f} mm). "
                                      f"Planned depth {s['planned_depth_mm']:.1f} mm.{lock}")
        self.targetReadout.text = (f"Target in {where}.\n"
                                   f"Planned (undeformed): R {r[0]:.1f}, A {r[1]:.1f}, S {r[2]:.1f} mm\n"
                                   f"Now: R {t[0]:.1f}, A {t[1]:.1f}, S {t[2]:.1f} mm (moved {s['target_moved_mm']:.2f} mm)\n"
                                   f"Entry R {s['entry_ras'][0]:.1f}, A {s['entry_ras'][1]:.1f}, S {s['entry_ras'][2]:.1f}; "
                                   f"planned depth {s['planned_depth_mm']:.1f} mm.{lock}")

    def onRoll(self, value, apply=True):
        face = (value / 30.0) % 12 or 12
        point = ((value + 180) / 30.0) % 12 or 12
        self.rollLabel.text = f"face {face:.1f}, point {point:.1f} o'clock"
        if apply:
            self._do(lambda sc: sc.set_roll(value), quiet=True)

    def onSpeed(self, value):
        self._do(lambda sc: sc.set_speed(value), quiet=True)

    def onPauseToggled(self, paused):
        self._do(lambda sc: sc.stop() if paused else sc.start())

    def onCleanup(self):
        self.logic.cleanup()
        self.statusLabel.text = "Not built."
        self.targetReadout.text = "Current target: (build first)"
        self.modelSummary.text = "Nothing built yet: use the Setup tab."
        self.targetRunReadout.text = ""
        self.tabs.setCurrentIndex(0)
        self._updateButtons()

    def onPunctures(self):
        sc = self.logic.scene
        if sc is None:
            return
        ev = sc.punctures()
        text = "\n".join(f"{t * 1e3:7.1f} ms   depth {d:6.1f} mm   {n}   {f:.2f} N" for t, d, n, f in ev) or "No punctures yet."
        slicer.util.infoDisplay(text, windowTitle="Punctures")

    def onView3d(self, index):
        key = self.view3dCombo.itemData(index)
        if not key or self.logic.scene is None:
            return
        self._do(lambda sc: sc.set_view_3d(key), quiet=True)
        self._sync_view3d(self.logic.scene)

    def _sync_view3d(self, sc):
        """Show the mode in use and where it came from (config display.view_3d or this menu)."""
        self.view3dCombo.blockSignals(True)
        self.view3dCombo.setCurrentIndex(max(0, self.view3dCombo.findData(sc.view_3d)))
        self.view3dCombo.blockSignals(False)
        self.view3dLabel.text = f"({sc.view_3d}, from {sc.view_3d_source})"

    def onStatus(self, s):
        self.statusLabel.text = (
            f"{'Running' if s['running'] else 'Paused'}  |  simulated time {s['time_ms']:.0f} ms  |  {s['ms_per_step']:.1f} ms/step x {s['steps_per_tick']}  |  display {s['display_ms']:.0f} ms\n"
            f"Depth {s['depth_mm']:.1f} / {s['planned_depth_mm']:.1f} mm (planned)  |  tip: {s['tip_mode']} in {s['tip_structure']}\n"
            f"Tip force {s['tip_force_N']:.2f} N  |  friction {s['friction_N']:.2f} N  |  punctures {s['punctures']}\n"
            f"Tip deflection {s['deflection_mm']:.2f} mm  |  to target {s['to_target_mm']:.1f} mm "
            f"(lateral {s['lateral_error_mm']:.2f} mm)  |  target moved {s['target_moved_mm']:.2f} mm\n"
            f"Roll {s['roll_deg']:.0f} deg  |  speed {s['speed_mm_s']:.0f} mm/s")
        self._showTarget(s)

    def cleanup(self):
        self.logic.cleanup()

    def enter(self):
        self._updateButtons()


class ProstateNeedleSimLogic(ScriptedLoadableModuleLogic):
    def __init__(self):
        ScriptedLoadableModuleLogic.__init__(self)
        self.scene = None

    def build(self, seg_node, config_path, slicertissue_path, **kw):
        import ProstateNeedleSimLib
        from ProstateNeedleSimLib import scene as scene_mod
        if self.scene is not None:
            self.cleanup()
        # pick up code edits without restarting Slicer
        for mod in ("config", "seg_io", "anatomy", "needle", "tracking", "slicertissue", "solvers.multilevel",
                    "solvers.mpm_explicit", "solvers", "plots"):
            importlib.reload(importlib.import_module(f"ProstateNeedleSimLib.{mod}"))
        importlib.reload(ProstateNeedleSimLib)
        importlib.reload(scene_mod)
        self.scene = scene_mod.SimulationScene(seg_node, config_path, slicertissue_path, **kw)
        slicer.prostateNeedleSim = self.scene      # console access: slicer.prostateNeedleSim.insert() ...
        return self.scene

    def default_target(self, seg_node, config_path):
        """Default target from the configuration (centroid of its segment + offset), RAS mm,
        computed from the segmentation voxels (no simulation needed)."""
        import json, tempfile
        import numpy as np
        from ProstateNeedleSimLib import read_seg_nrrd
        from ProstateNeedleSimLib.scene import write_segmentation
        cfg = json.load(open(config_path)).get("needle", {}).get("default_target", {"segment": "prostate", "offset_mm": [0, 0, 0]})
        tmp = os.path.join(tempfile.gettempdir(), "ProstateNeedleSim_centroid.seg.nrrd")
        write_segmentation(seg_node, tmp)
        data, ijk2lps, segs = read_seg_nrrd(tmp)
        s = next((s for s in segs if cfg.get("segment", "prostate").lower() in s["name"].lower()), None)
        if s is None:
            raise ValueError(f"no segment named like '{cfg.get('segment')}'")
        ijk = np.argwhere(data[s["layer"]] == s["value"]).mean(0)
        lps = ijk2lps[:3, :3] @ ijk + ijk2lps[:3, 3]
        return np.array([-lps[0], -lps[1], lps[2]]) + np.asarray(cfg.get("offset_mm", [0, 0, 0]), float)

    def cleanup(self):
        if self.scene is not None:
            self.scene.cleanup()
            self.scene = None


class ProstateNeedleSimTest(ScriptedLoadableModuleTest):
    def runTest(self):
        self.setUp()
        self.test_registries()

    def setUp(self):
        slicer.mrmlScene.Clear()

    def test_registries(self):
        from ProstateNeedleSimLib import SOLVERS, NEEDLE_MODELS, Needle
        import numpy as np
        self.assertIn("mpm_explicit", SOLVERS)
        self.assertIn("flexible", NEEDLE_MODELS)
        nd = Needle({}, [0, 0, 0], [0, 0, 1])
        z = nd.beam.nodes(0.1)
        w, _ = nd.beam.solve(z, np.zeros(len(z)), np.zeros((len(z), 2)), np.array([0.3, 0.0]))
        self.assertAlmostEqual(w[-1, 0], 0.3 * 0.1 ** 3 / (3 * nd.EI), places=6)
        self.delayDisplay("ProstateNeedleSim core checks passed")
