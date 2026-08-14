"""ARCHER -- amortized reference-conditioned pose estimation for single-particle cryo-EM.

A single set of weights poses particles of proteins it has never seen, because the reference
volume enters as an INPUT rather than being absorbed into the parameters.

    from archer.model import RefConditionedPoseNet, make_input, render_templates
    from archer.so3_grid import so3_grid_rotmats

Read `archer.conventions` before writing anything geometric: rotation origin, CTF sign and
shift sign are each decided exactly once there, and getting one wrong is invisible in a
synthetic test but drives real-particle results to chance.
"""

__version__ = "1.0.0"
