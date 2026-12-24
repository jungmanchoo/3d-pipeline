# usage: from seat import seat_bounds  (calculators/common on sys.path, or loaded by path as motion/key_poses.py does)
"""The seat block under a sitting body, shared by the offline key pose (server/wedit/motion/key_poses.py) and the live
chair proxy (calculators/live/chair.py). cm, Y up, the body facing +Z. numpy only."""
import numpy as np

SEAT_GAP_CM = 0.6  # under the thighs, so cloth fits between body and seat (3x the 0.2 cm push_out gap)
SEAT_SIDE_CM = 4.0  # past the outer thigh
SEAT_BACK_CM = 3.0  # past the buttocks
SEAT_CALF_CM = 2.0  # clear of the shins


def seat_bounds(thighs, pelvis, shins):
    """(lo, hi) of the box from the floor to just under the thigh points, centred on x = 0; shins: points of every frame
    the seat must stay clear of."""
    top = thighs[:, 1].min() - SEAT_GAP_CM
    half_x = np.abs(thighs[:, 0]).max() + SEAT_SIDE_CM
    low = shins[shins[:, 1] < top]
    front = (low if len(low) else shins)[:, 2].min() - SEAT_CALF_CM
    return np.array([-half_x, 0.0, pelvis[:, 2].min() - SEAT_BACK_CM]), np.array([half_x, top, front])
