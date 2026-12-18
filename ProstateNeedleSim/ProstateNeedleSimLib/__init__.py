"""ProstateNeedleSimLib: simulation core for the ProstateNeedleSim Slicer extension.

Modules
  seg_io        read .seg.nrrd segmentations (numpy only)
  anatomy       PelvisModel: particles, materials, bone surface, anchors from segmentation + config
  needle        Needle (flexible beam through a template, bevel), NeedleBeam, NEEDLE_MODELS
  tracking      SurfaceWarper (deforming surfaces), TissuePoint (tissue-fixed target)
  solvers       solver registry (SOLVERS, create_solver); mpm_explicit = current MPM solver
  slicertissue  bridge to Steve Pieper's SlicerTissue code (path setting)
  scene         Slicer scene controller (only inside Slicer)
"""
from .seg_io import read_seg_nrrd
from .anatomy import PelvisModel, lame, wave_speed
from .needle import Needle, NeedleBeam, NEEDLE_MODELS, needle_config, needle_label_params
from .tracking import SurfaceWarper, TissuePoint
from .solvers import SOLVERS, create_solver
from .slicertissue import import_slicertissue_mpm, check_slicertissue_path
