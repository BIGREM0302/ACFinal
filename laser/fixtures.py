"""Synthetic camera and human pen inputs for the offline bench only."""
import cv2 as cv
import numpy as np

from course import Course, setup
from capture import geometry


def scene(day=False, shift=None):
    cfg = setup()
    points = [[425,75],[820,72],[821,629],[425,627]] if day else [[415,44],[841,44],[849,644],[420,651]]
    cal = geometry(cfg, points, 1280, 720)
    x,y,w,h = cal["roi"]
    bg = np.full((h,w,3), 155, np.uint8)

    def pixels(points):
        pts = cv.perspectiveTransform(np.float32([points]), np.array(cal["board_cm_to_full_px"]))
        return np.rint(pts[0]-[x,y]).astype(np.int32)

    def box(x0,h0,x1,h1,color):
        cv.fillConvexPoly(bg, pixels([[x0,h0],[x1,h0],[x1,h1],[x0,h1]]), color)

    box(-87.5,0,87.5,250,(213,212,213))
    a = np.linspace(0,np.pi/2,100)
    arc = np.column_stack((-19+75*np.cos(a),160+75*np.sin(a)))
    red = np.vstack(([[71,25],[71,85],[1,85],[1,150],[56,150]],arc,[-29.5,235]))
    cv.polylines(bg,[pixels(red)],False,(42,38,178),48)
    box(-39.5,225,-19.5,245,(185,72,43))
    box(-83,56,-63,76,(185,72,43))
    box(-65.5,185,-15.5,205,(34,35,38))
    if shift is not None:
        c = Course(cfg,cal,bg)
        dx,dy = shift
        uv = tuple(np.rint(c.pixels(c.D+[dx,0.],c.deck_depth+dy)).astype(int))
        cv.ellipse(bg,uv,(26,7),0,0,360,(36,36,36),2,cv.LINE_AA)
        for yy in (-3,3):
            cv.line(bg,(uv[0]-12,uv[1]+yy),(uv[0]+12,uv[1]+yy),(50,50,50),1)
        cv.line(bg,(uv[0],uv[1]-3),(uv[0],uv[1]+3),(50,50,50),2)
    return cfg,Course(cfg,cal,bg),bg,cal


def pen(c, elapsed, fast=False, seed=0):
    # Only the simulated operator knows this script. The race controller
    # receives an individual observed dot or no measurement each frame.
    if elapsed < 0:
        return c.B.copy()
    travel = elapsed*(1.5 if fast else 1.)
    times = [0.,.18,.95,1.35,3.6,4.]
    pts = np.array([c.B,c.B,[-80,-233],[-81,-215],[-81,-83],c.C])
    if seed%4 == 2 and (1.52 < travel < 1.69 or 3.12 < travel < 3.27):
        return None
    return np.array([np.interp(travel,times,v) for v in pts.T]) + .6*np.sin([18*elapsed,21*elapsed])


def dot(frame,c,spot):
    if spot is not None:
        uv=tuple(np.rint(c.pixels(spot,c.board_cm)).astype(int))
        cv.circle(frame,uv,3,(155,245,110),-1)
    return frame
