"""The scene's constants the Python side needs, as `src/scene.rs` has them (a Rust test,
`scene::tests::python_constants_match`, checks the two agree), and the reference's own."""

# the pool's mosaic and the deck's pavers (linear albedo)
MOSAIC = 0.075
MOSAIC_GROUT = 0.0035
TILE_COLOR = (0.03, 0.14, 0.17)
GROUT_COLOR = (0.28, 0.31, 0.31)
TILE_VARIATION = 0.15
PAVER = (0.6, 0.3)
PAVER_JOINT = 0.004
PAVER_COLOR = (0.34, 0.3, 0.25)
JOINT_COLOR = (0.13, 0.12, 0.11)
PAVER_VARIATION = 0.12
COPING_COLOR = (0.5, 0.47, 0.42)
WALL_COLOR = (0.32, 0.3, 0.28)
GROUND_COLOR = (0.1, 0.16, 0.06)
TORUS_TUBE = 0.35

# the reference's key light: its colour, and its irradiance at the origin facing it (W/m²): its
# power grows with the square of its distance, so the scene is as bright wherever it is
LIGHT_COLOR = (1.0, 0.82, 0.62)
KEY_IRRADIANCE = 6.0
# the environment (Poly Haven's kloppenheim_06_puresky, CC0) and its strength
HDRI = 'kloppenheim_06_puresky_2k.hdr'
HDRI_STRENGTH = 0.35
WATER_TINT = (0.94, 0.98, 1.0)
WATER_IOR = 1.333

# the network's targets: log(1 + radiance * TARGET_SCALE)
TARGET_SCALE = 1.0
