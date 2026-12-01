"""The scene's constants the Python side needs, as `src/scene.rs` has them (a Rust test,
`scene::tests::python_constants_match`, checks the two agree), and the reference's own."""

TILE = 0.15
GROUT = 0.006
TILE_COLOR = (0.58, 0.76, 0.8)
GROUT_COLOR = (0.26, 0.3, 0.32)
DECK_COLOR = (0.5, 0.47, 0.43)
TORUS_TUBE = 0.35

# the reference's light and sky (linear radiance; Cycles' units), and indices of refraction
LIGHT_POWER = 500.0
SKY_ZENITH = (0.16, 0.28, 0.55)
SKY_HORIZON = (0.5, 0.56, 0.62)
SKY_GROUND = (0.09, 0.085, 0.08)
WATER_TINT = (0.97, 0.99, 1.0)
WATER_IOR = 1.333
GLASS_IOR = 1.5

# the network's targets: log(1 + radiance * TARGET_SCALE)
TARGET_SCALE = 1.0
