#-----------------------------------------------------------------------------
set(MODULE_NAME ProstateNeedleSim)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  ${MODULE_NAME}Lib/__init__.py
  ${MODULE_NAME}Lib/config.py
  ${MODULE_NAME}Lib/seg_io.py
  ${MODULE_NAME}Lib/anatomy.py
  ${MODULE_NAME}Lib/needle.py
  ${MODULE_NAME}Lib/tracking.py
  ${MODULE_NAME}Lib/plots.py
  ${MODULE_NAME}Lib/slicertissue.py
  ${MODULE_NAME}Lib/scene.py
  ${MODULE_NAME}Lib/solvers/__init__.py
  ${MODULE_NAME}Lib/solvers/mpm_explicit.py
  ${MODULE_NAME}Lib/solvers/multilevel.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  Resources/Configs/default_config.json
  )

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )
