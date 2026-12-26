"""R423 board survey. Camera only, no flight code or network connection."""
from math import ceil, floor
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "python"))
from camera_health import FrameRate

WIN = "R423 Laser | Camera only"
CORNER = ("TOP LEFT", "TOP RIGHT", "BOTTOM RIGHT", "BOTTOM LEFT")


def settings():
    return yaml.safe_load((ROOT / "laser.yaml").read_text(encoding="utf8"))


def geometry(cfg, points, w, h):
    if not points:
        return dict(roi=[0, 0, w, h], board_pixels=None)
    p = np.array(points, np.float32)
    tl, tr, br, bl = p
    if not (cv2.isContourConvex(p) and cv2.contourArea(p) > 4000
            and tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1]):
        raise ValueError("Check corner order. Press R to reset.")
    g = cfg["geometry"]
    a, b = g["board_width"]/2, g["board_height"]
    M = cv2.getPerspectiveTransform(np.float32([[-a,b],[a,b],[a,0],[-a,0]]), p)
    # Project the nominal flight plane onto the board, then into full-frame pixels.
    eye = np.array([g["camera_right"], g["camera_height"]])
    scale = g["camera_board"] / (g["camera_board"] - g["body_board"])
    plane = np.float32([[-a,g["B_height"]],[a,g["B_height"]],[a,0],[-a,0]])
    corners = cv2.perspectiveTransform(np.float32([eye+(plane-eye)*scale]), M)[0]
    pad = .30 * float(np.ptp(p[:, 0]))
    x0 = max(0, 2 * floor((float(p[:,0].min()) - pad) / 2))
    x1 = min(w, 2 * ceil((float(p[:,0].max()) + pad) / 2))
    from auto_align import pose_from_matrix
    pose = pose_from_matrix(M, w, h)
    pose["source"] = "manual_homography"
    return dict(roi=[x0, 0, x1-x0, h], board_pixels=p.tolist(),
                board_cm_to_full_px=M.tolist(), plane_outline_px=corners.tolist(),
                top_margin_px=round(float(corners[:2,1].min())),
                floor_margin_px=round(float(h-1-corners[2:,1].max())),
                camera_pose=pose)


def display(frame, points, info, title, detail, color=(166,245,190)):
    h, w = frame.shape[:2]
    width = 960
    height = round(h*width/w)
    view = cv2.resize(frame, (width,height), interpolation=cv2.INTER_AREA)
    def xy(p):
        return round(p[0]*width/w), round(p[1]*height/h)
    if info:
        x, _, size, _ = info["roi"]
        cv2.rectangle(view, xy((x,0)), xy((x+size-1,h-1)), (90,245,110), 2)
        if info.get("plane_outline_px"):
            line = np.array([xy(p) for p in info["plane_outline_px"]],np.int32)
            cv2.polylines(view,[line],True,(255,80,230),1,cv2.LINE_AA)
    for n, pt in enumerate(points):
        if n:
            cv2.line(view,xy(points[n-1]),xy(pt),(0,210,255),1)
        cv2.circle(view,xy(pt),4,(0,210,255),-1)
    if len(points)==4:
        cv2.line(view,xy(points[-1]),xy(points[0]),(0,210,255),1)
    view = cv2.copyMakeBorder(view,0,76,0,0,cv2.BORDER_CONSTANT,value=(32,25,16))
    for text, dy, ink, font in [(title,29,color,.69),(detail,60,(230,230,230),.54)]:
        cv2.putText(view,text,(13,height+dy),0,font,ink,1,cv2.LINE_AA)
    cv2.imshow(WIN,view)
    key = cv2.waitKey(1) & 255
    try:
        visible = cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return 27
    if visible < 1:
        return 27
    return key


def _show_frame(view, title, detail, color=(166,245,190)):
    height = view.shape[0]
    view = cv2.copyMakeBorder(view,0,76,0,0,cv2.BORDER_CONSTANT,value=(32,25,16))
    for text, dy, ink, font in [(title,29,color,.66),(detail,60,(230,230,230),.52)]:
        cv2.putText(view,text,(13,height+dy),0,font,ink,1,cv2.LINE_AA)
    cv2.imshow(WIN,view)
    key = cv2.waitKey(1) & 255
    try:
        visible = cv2.getWindowProperty(WIN,cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return 27
    if visible < 1:
        return 27
    return key


def select(cap, cfg):
    from auto_align import board_model, detect_board, draw_overlay
    points = []
    mode = "auto"
    model = board_model(cfg)
    last_res = None
    last_detect_t = -1.0
    w, h = cfg["camera"]["width"], cfg["camera"]["height"]
    def click(event,x,y,flags,param):
        if mode=="manual" and event == cv2.EVENT_LBUTTONDOWN and 0<=x<960 and 0<=y<round(h*960/w) and len(points)<4:
            points.append([round(x*w/960),round(y*h/round(h*960/w))])
    cv2.namedWindow(WIN,cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN,click)
    rate = FrameRate()
    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("No camera image. Check USB and camera number.")
        h,w = frame.shape[:2]
        now = time.perf_counter()
        fps = rate.observe(now,now)
        hz = f"{fps:.1f}" if fps is not None else "..."
        fmt = cfg["readback"].get("fourcc") or "?"
        if mode == "auto":
            if last_res is None or now - last_detect_t >= 0.35:
                last_res = detect_board(frame, cfg)
                last_detect_t = now
            width = 960
            height = round(h*width/w)
            view = cv2.resize(frame, (width,height), interpolation=cv2.INTER_AREA)
            draw_overlay(view, last_res, model, width/w, height/h)
            if last_res.ok and last_res.camera_pose:
                p = last_res.camera_pose
                color = (166,245,190)
                title = (f"AUTO OK  dist {p['camera_board']:.0f}cm  h {p['camera_height']:.0f}cm  "
                         f"x {p['camera_right']:+.0f}cm  err {last_res.rmse_px:.1f}px  |  SPACE accept")
            else:
                color = (70,160,255)
                title = f"AUTO: {last_res.reason}  |  Press M for manual 4-corners"
            detail = (f"Cam #{cfg['camera']['index']} {w}x{h} {fmt} {hz}fps  "
                      f"R retry  M manual  0-9 cam  Q exit")
            key = _show_frame(view, title, detail, color)
            if key in (27,ord("q"),ord("Q")):
                return None
            if ord("0")<=key<=ord("9"):
                return key-ord("0")
            if key in (ord("m"),ord("M")):
                mode = "manual"
                points.clear()
                continue
            if key in (ord("r"),ord("R")):
                last_res = None
                last_detect_t = -1.0
                continue
            if key==32 and last_res is not None and last_res.ok and last_res.info is not None:
                cv2.setMouseCallback(WIN,lambda *args: None)
                cfg["observed_size"] = [w, h]
                return last_res.info
            continue

        info = None
        color = (166,245,190)
        if len(points)==4:
            try:
                info = geometry(cfg,points,w,h)
                p = info["camera_pose"]
                title = (f"SPACE save | dist {p['camera_board']:.0f} h {p['camera_height']:.0f} "
                         f"B {info['top_margin_px']} F {info['floor_margin_px']}")
                if info["top_margin_px"] < 24 or info["floor_margin_px"] < 16:
                    color = (70,160,255)
                    title += " | Margins!"
            except ValueError as exc:
                title = str(exc)
        else:
            title = f"MANUAL Click WHITE BOARD  {len(points)+1}/4   {CORNER[len(points)]}"
        detail = f"Cam #{cfg['camera']['index']} {w}x{h} {fmt} {hz}fps  R reset  A auto  0-9 cam  Q exit"
        key = display(frame,points,info,title,detail,color)
        if key in (27,ord("q"),ord("Q")):
            return None
        if ord("0")<=key<=ord("9"):
            return key-ord("0")
        if key in (ord("a"),ord("A")):
            mode = "auto"
            last_res = None
            last_detect_t = -1.0
            continue
        if key in (ord("r"),ord("R")):
            points.clear()
        if key==32 and info:
            cv2.setMouseCallback(WIN,lambda *args: None)
            cfg["observed_size"] = [w, h]
            return info
