"""Frozen R423 course profiles and camera measurements shared by SIM and LIVE."""
import cv2
import numpy as np

PROFILES = {"official": "R10", "backup": "R8"}
SQUARE_PROFILES = {"official": "S16", "backup": "S18"}
LASER_PROFILES = {"official": "L63", "backup": "L65", "new": "L68", "evening": "L67", "previous": "L66",
                  "next_safe": "L69S", "next_fast": "L69F", "next_ultra": "L69U",      # L69 in three paces
                  "auto_safe": "L70S", "auto_fast": "L70F", "auto_ultra": "L70U",      # L70 = L69 + auto camera pose + front-edge probe
                  "auto71_safe": "L71S", "auto71_fast": "L71F", "auto71_ultra": "L71U",# L71 = L70 without 4 cm arc depression
                  "mine": "MY"}                                                       # profiles/my_laser.yaml
ROLES = {"circle": PROFILES, "square": SQUARE_PROFILES}
CONFIGS = {"circle": "config.yaml", "square": "square.yaml"}
HANDOFF_DELAY_S = 2.9
SQUARE_DELAY_S = 2.50
START_X_CM = 50.


def apply_square_trial(cfg, code):
    """The two right-launch controllers, in board-normal centimetres."""
    if code not in SQUARE_PROFILES.values():
        raise ValueError(f"Unknown square profile: {code}")
    axes = cfg["drone"]["axis_mapping"]
    if axes["x_channel"] != "roll" or axes.get("hold_pitch", 0) != 0:
        raise ValueError("Square control requires x_channel=roll and zero pitch trim")
    cfg["project"].update(trial=code, launch_edge="right", early_after_send_s=SQUARE_DELAY_S)
    pred = dict(recover_width=True, climb_entry=True, pitch_lead=.26,
                smooth=[9.,16.], brake=[1.,1.], kp=[5.5,10.], damping=[1.7,1.2],
                # delay, time constant, +RC gain, power, -RC gain, drift
                model=[[.43,.51,.93,1.62,2.,3.8],[.24,.195,.485,1.73,.521,.6]])
    # Physical order for both arrays is BR, TR, TL, BL.
    if code == "S16":
        pred.update(label="S14 + upper left", release_cm=[4.8,0.,4.2,0.],
                    lead_s=[.045,.17,.04,.18])
    else:
        pred.update(label="integrated + apex", release_cm=[4.8,0.,0.,0.],
                    lead_s=[.045,.17,.04,.16], bottom_trim=1.,
                    bottom_pitch_lead=.32, apex_entry=True)
    cfg["controller"]["square"]["predict"] = pred


def apply_trial(cfg, code):
    """Freeze the two flight-tested profiles. Only R10 adds right roll trim."""
    if code not in PROFILES.values():
        raise ValueError(f"Unknown circle profile: {code}")
    axes = cfg["drone"]["axis_mapping"]
    if (axes["x_channel"] != "roll" or axes.get("hold_pitch", 0) != 0
            or axes["z_sign"] != -1 or axes["z_channel"] != "throttle"
            or cfg["camera"]["flip_horizontal"]):
        raise ValueError("Use the standard R423 axis mapping and unmirrored StreamCam.")
    geometry = cfg["circle_geometry"]
    radius = geometry["diameter_cm"] / 2
    if not radius > START_X_CM:
        raise ValueError("Right entry must be inside the circle's horizontal span")
    height = geometry["bottom_cm"] + float(radius - np.sqrt(radius**2 - START_X_CM**2))
    cfg["project"].update(trial=code, projection="width", early_after_send_s=HANDOFF_DELAY_S,
                          launch=dict(x_cm=START_X_CM, target_height_cm=height))
    entry = dict(mode="momentum", duration_s=.78, preview_s=.30, reduction=.70, gap_gain=.095,
                 left_offset_cm=1.15, left_gain=1., left_preview_deg=18., upper_left_extra_rc=3.)
    if code == "R10":
        entry["right_roll_rc"] = 1.65
    cfg["controller"].update(finish_lead_relief=.75, right_entry=entry)


def draw_field_drone(frame, x, y, span):
    """Front view for the field presets. Match 152811 span and ~14 px height."""
    width = max(8, round(span))
    left = round(x-(width-1)/2)
    right = left+width-1
    cy = round(y)
    half = max(2, round(span*.15))
    dark = (21, 23, 25)
    cv2.rectangle(frame, (left, cy-1), (right, cy+1), dark, -1)
    for motor in (left+width//5, right-width//5):
        cv2.ellipse(frame, (motor, cy-2), (width//6, max(2, half//2)), 0, 0, 360, dark, 1)
        cv2.line(frame, (motor, cy), (motor, cy+half), dark, 2)
    cv2.ellipse(frame, (round(x), cy), (width//5, half-1), 0, 0, 360, dark, -1)


def measure_span(frame, background, center, contrast=24, half_width=33, half_height=None):
    """Estimate silhouette span independently of the grayscale tracker.

    R stays bright across white and red portions of the board. Require two
    darkened pixels per column and three adjacent columns to suppress speckles.
    """
    if center is None or background is None:
        return None
    x, y = map(round, center)
    h, w = frame.shape[:2]
    r = half_width
    x0, x1 = max(0,x-r), min(w,x+r+1)
    if not (0 <= x < w and 0 <= y < h):
        return None
    ry = r//2 if half_height is None else half_height
    roi = np.s_[max(0,y-ry):min(h,y+ry+1), x0:x1, 2]
    darker = cv2.subtract(background[roi], frame[roi])
    valid = (darker > contrast).sum(axis=0) >= 2
    run = np.flatnonzero(valid[:-2] & valid[1:-1] & valid[2:])
    if not run.size:
        return None
    left, right = int(run[0]), int(run[-1])+2
    width = right-left+1
    if left == 0 or right == x1-x0-1 or width < 12 or abs((left+right)/2+x0-x) > .16*width:
        return None
    if valid.sum() < .64*width or np.count_nonzero(darker > contrast + 20) < 18:
        return None
    return float(width)


def floor_hint(frame, start_x, include_board_edge=False, half_width=90):
    """Display-only placement cue for a dark Tello on the R423 floor.

    A stationary drone can be part of the learned background. This cue must
    never seed the tracker or supply measurements to the flight controller.
    """
    h, w = frame.shape[:2]
    left, right = max(0, round(start_x)-half_width), min(w, round(start_x)+half_width)
    top = int(h*(.78 if include_board_edge else .873))
    if right <= left or top >= h:
        return None
    gray = cv2.cvtColor(frame[top:, left:right], cv2.COLOR_BGR2GRAY)
    mask = cv2.morphologyEx((gray < 58).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3,5),np.uint8))
    if include_board_edge:
        # The long, dark floor seam obscured the original placement cue on S3/T1.
        mask[mask.sum(axis=1) > (right-left)*.46] = 0
    candidates = []
    for x,y,bw,bh,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if (30 <= bw <= 70 and 9 <= bh <= 36 and 1.4 <= bw/bh <= 5 and
                area >= 120 and x > 0 and x+bw < right-left and y > 0):
            candidates.append((left+x+(bw-1)/2, top+y+(bh-1)/2, bool(top+y+bh >= h-1)))
    return candidates[0] if len(candidates) == 1 else None


def placement_reference(root, session, camera, hint=None, *, shape="circle"):
    """First observed preflight placement in this menu session. Display only."""
    import json
    import re
    if not session or not re.fullmatch(r"[0-9]{8}_[0-9]{6}", session):
        return None
    if shape not in ROLES:
        raise ValueError(shape)
    file = root / f"placement_{session}_{shape}_right.json"
    view = [camera.get(k) for k in ("index","width","height","roi","flip_horizontal")]
    try:
        if hint and not hint[2] and not file.exists():
            with file.open("x",encoding="utf8") as f:
                json.dump(dict(view=view,xy=[float(hint[0]),float(hint[1])]),f)
        if file.exists():
            saved = json.loads(file.read_text(encoding="utf8"))
            if saved["view"] == view:
                x,y = map(float,saved["xy"])
                if 0 <= x < camera["width"] and 0 <= y < camera["height"]:
                    return x,y
    except (ValueError,KeyError,TypeError,OSError):
        pass
    return None


def field_span(frame, background, center, settings):
    """Retry horizontally only. Never accept a clipped or off-centre silhouette."""
    contrast = settings.get("contrast", 24)
    span = measure_span(frame, background, center, contrast)
    radius = settings.get("retry_half_width", 0)
    if span is None and radius > 33:
        return measure_span(frame, background, center, contrast, radius, 16), radius
    return span, 33
