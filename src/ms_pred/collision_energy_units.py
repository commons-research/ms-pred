"""The collision energy units a checkpoint can declare (torch-free, so CLI option definitions can import it)."""

COLLISION_ENERGY_UNITS = ("ev", "nce")
# A declaration without a unit predates the declared unit: every such checkpoint takes eV.
DEFAULT_COLLISION_ENERGY_UNIT = "ev"
