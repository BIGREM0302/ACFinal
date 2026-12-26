"""Result of a circle / square flight on the last picture of the flight window. It stays until G is pressed.

Only shown after the landing, when all data are on the disk already: nothing here can touch the flight or lose a record.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK, MUTED, BACK = (240, 240, 240), (165, 172, 180), (24, 28, 34)
GOOD, WARN, BAD = (95, 215, 140), (255, 200, 80), (255, 120, 110)
FONTS = ("msjh.ttc", "msjhbd.ttc", "mingliu.ttc", "kaiu.ttf")


def _font(size: int, bold: bool = False) -> Any:
    for name in (("msjhbd.ttc",) if bold else ()) + FONTS:
        try:
            return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def card(r: Optional[Dict[str, Any]], info: Dict[str, Any]) -> List[Tuple[str, str, Tuple[int, int, int], int]]:
    """Rows of the result: name, value, colour, size of the letters."""
    rows: List[Tuple[str, str, Tuple[int, int, int], int]] = []
    v = "camera" if r is not None and r["view"] == "camera" else "board"
    a = r[v] if r is not None else None
    if a is None:
        rows.append(("成績", "無法計分", BAD, 34))
        rows.append(("", "飛機沒有碰到紅線，或影像沒抓到飛機", MUTED, 17))
    else:
        g = a["grade"]
        rows.append(("估計成績", f"{g:.1f} 分", GOOD if g >= 98 else WARN if g >= 90 else BAD, 46))
        rows.append(("一圈秒數", f"{a['time_s']:.1f} 秒" if a["finished"] else "沒有飛滿一圈", INK if a["finished"] else BAD, 27))
        rows.append(("RMSE", f"{a['rmse_cm']:.2f} cm", INK, 27))
        rows.append(("最大偏離", f"{a['max_cm']:.1f} cm", INK, 21))
        rows.append(("完成", f"{a['part'] * 100:.0f} %", INK if a["finished"] else BAD, 21))
        rows.append(("精確度／時間", f"{a['accuracy']:.1f}／70　{a['time']:.1f}／30", INK, 19))
        b = r["camera" if v == "board" else "board"]
        rows.append(("助教沒投影時" if v == "board" else "助教有投影時", f"{b['grade']:.1f} 分" if b is not None else "約 75 分", MUTED, 19))
    if info.get("gap_cm") is not None:
        off = info.get("gap_off_cm") or 0.0
        rows.append(("離板距離", f"平均 {info['gap_cm']:.0f} cm、偏差 {off:.0f} cm", WARN if off > 20.0 or abs(info["gap_cm"] - 65.0) > 20.0 else INK, 19))
    if info.get("battery_end") is not None:
        rows.append(("電量", f"{info.get('battery_start')} → {info['battery_end']} %", WARN if info["battery_end"] < 50 else INK, 19))
    return rows


def draw(hud: np.ndarray, r: Optional[Dict[str, Any]], info: Dict[str, Any]) -> np.ndarray:
    """The camera picture with the flown path stays visible, the result covers the telemetry panel."""
    h, w = hud.shape[:2]
    wide = min(w, max(400, int(info.get("panel_px") or 440)))
    x0 = w - wide
    im = Image.fromarray(cv2.cvtColor(hud, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    d.rectangle((x0, 0, w, h), fill=BACK)
    head = f"{info.get('figure_label', '')}　{info.get('speed_label', '')}　{info.get('lap_version', 'P1')}　{info.get('drone_label', '')}"
    if info.get("dry_run"):
        head = "模擬　" + head
    d.text((x0 + 22, 16), head, font=_font(21, True), fill=INK)
    d.text((x0 + 22, 46), str(info.get("view_label", "")) + ("" if info.get("experiment", "full") == "full" else f"　{info.get('experiment_label')}"), font=_font(15), fill=MUTED)
    rows = card(r, info)
    k = min(1.0, (h - 160) / sum(1.62 * q[3] + 5 for q in rows))   # a small camera picture: smaller rows
    y = 82.0
    for name, value, colour, size in rows:
        n = max(13, int(size * k))
        step = 1.62 * size * k + 5 * k
        if name:
            d.text((x0 + 22, y + step / 2), name, font=_font(max(13, int(18 * k))), fill=MUTED, anchor="lm")
            f = _font(n, True)
            while n > 13 and d.textlength(value, font=f) > wide - 170:
                n -= 1
                f = _font(n, True)
            d.text((w - 22, y + step / 2), value, font=f, fill=colour, anchor="rm")
        else:
            d.text((x0 + 22, y + step / 2), value, font=_font(n), fill=colour, anchor="lm")
        y += step
    d.rectangle((x0 + 22, h - 64, w - 22, h - 28), fill=(58, 118, 220))
    d.text(((x0 + w) / 2, h - 46), "按 G 關閉，回到選單", font=_font(19, True), fill=(255, 255, 255), anchor="mm")
    d.text((x0 + 22, h - 13), "自己估的分數，正式成績以助教系統為準", font=_font(12), fill=MUTED, anchor="lm")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def on_board(hud: np.ndarray, cam: Any, x: np.ndarray, y: np.ndarray, lap: Dict[str, Any],
             white: Optional[np.ndarray] = None) -> np.ndarray:
    """The scored path on the board (green). The red path is where the camera sees the drone, 65 cm in front of the board."""
    p = np.column_stack([x, y])
    p = p[np.isfinite(p).all(1)][lap["i0"]:lap["i1"] + 1]        # i0, i1 count the pictures in which the drone was seen
    out = hud.copy()
    if white is not None:
        cv2.polylines(out, [np.round(cam.to_picture(white)).astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 0), 2, cv2.LINE_AA)
    if len(p) > 1:
        cv2.polylines(out, [np.round(cam.to_picture(p)).astype(np.int32).reshape(-1, 1, 2)], False, (80, 230, 80), 2, cv2.LINE_AA)
    im = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    h = out.shape[0]
    d.rectangle((0, h - 30, 560, h), fill=BACK)
    at = 10
    for text, colour in (("綠：投影到板子（計分）", (80, 230, 80)), ("青：白線（計分標準）", (0, 255, 255)), ("紅：鏡頭看到的飛機", (255, 90, 90))):
        d.text((at, h - 15), text, font=_font(15, True), fill=colour, anchor="lm")
        at += int(d.textlength(text, font=_font(15, True))) + 18
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def show(window: str, picture: np.ndarray) -> None:
    """Waits for G (or Enter, or closing the window). Keys pressed before the picture was visible do not count."""
    cv2.imshow(window, picture)
    t0 = time.perf_counter()
    while True:
        key = cv2.waitKey(40) & 0xFF
        if time.perf_counter() - t0 < 0.6:
            continue
        if key in (ord("g"), ord("G"), 13):
            return
        try:
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return
        except cv2.error:
            return


def after_flight(window: str, hud: np.ndarray, run: Path, records: List[Dict[str, Any]], info: Dict[str, Any], panel_px: int,
                 scene: Any = None) -> None:
    """Reads the stored flight (the same numbers as in the menu) and keeps the result in the window."""
    import score

    gap = [q["gap_cm"] for q in records if q.get("phase") == "TRACKING" and math.isfinite(q.get("gap_cm", math.nan))]
    r = score.flight(run)
    print(f"\n  ★ {score.text(r) if r is not None else score.NO_LAP}")
    print("  影像視窗會停在成績畫面。點一下視窗，按 G 關閉。")
    span = [q["gap_span_cm"] for q in records if q.get("phase") == "TRACKING" and math.isfinite(q.get("gap_span_cm", math.nan))]
    gap = span or gap
    away = float(np.sqrt(np.mean((np.array(gap) - 65.0) ** 2))) if gap else None
    if r is not None and r["view"] != "camera" and r.get("exact") and scene is not None:
        hud = on_board(hud, scene.cam, *r["path"], r["board"], scene.white)
    show(window, draw(hud, r, {**info, "gap_cm": float(np.mean(gap)) if gap else None, "gap_off_cm": away, "panel_px": panel_px}))
