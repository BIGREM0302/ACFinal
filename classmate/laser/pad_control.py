"""Final approach feedback only. The race owns the original LAND decision."""
from dataclasses import dataclass, fields
from math import isfinite

from pad_survey import guards, patch
from field_profile import field_span


@dataclass
class Observation:
    # All pixel distances are corrected for the course's oblique view.
    guard: float | None = None
    quality: float = 0.
    red: float | None = None
    tof: float | None = None
    tof_at: float | None = None
    pitch: float | None = None
    roll: float | None = None


@dataclass
class Diagnostics:
    pad_guard_px: float | None = None
    pad_quality: float | None = None
    pad_red_px: float | None = None
    pad_surface_cm: float | None = None
    pad_raw_y: float | None = None
    pad_guard_y: float | None = None
    pad_weight: float = 0.
    pad_active_y: float | None = None
    range_s: float | None = None
    range_cm: float | None = None
    range_pitch: float | None = None
    range_roll: float | None = None
    axis_y: float | None = None
    axis_target: float | None = None
    axis_meas: float | None = None
    axis_sigma: float | None = None
    axis_innovation: float | None = None
    axis_bias: float | None = None
    axis_speed: float | None = None
    axis_acc: float | None = None
    axis_request: float | None = None
    axis_ff: float | None = None
    axis_mode: str | None = None
    landing_coast_x: float | None = None
    landing_coast_y: float | None = None
    landing_guard_rate: float | None = None
    landing_x_shift: float = 0.
    landing_y_shift: float = 0.
    landing_z_lead: float = 0.
    landing_speed_limit: float | None = None


COLUMNS=tuple(f.name for f in fields(Diagnostics))


class PadControl:
    def __init__(self,r):
        self.c=r.c
        self.data=getattr(r.c,"pad_ref",None)
        self.ready=bool(r.marker and self.data)
        self.status=getattr(r.c,"pad_status","NO PAD REF")
        self.reference=self.data[0] if self.ready else {}
        self.scale=self.reference.get("scale_px",r.deck_ref)
        self.depth=r.deck_depth
        self.log=Diagnostics()
        self.matches=self.uses=0

    def observation(self,frame,uv,state):
        if frame is None or self.data[1] is None:
            return Observation()
        sample=patch(frame,uv)
        guard,q=guards(self.data[1],sample)
        red,_=field_span(frame,self.c.pad_background,uv,{"contrast":24,"retry_half_width":52})
        tof=state.get("tof")
        if not tof or not 0<tof<300 or state.get("state_age_ms",999)>165:
            tof=None
        return Observation(self.c.front_span(uv,guard), q, self.c.front_span(uv,red), tof)

    def read(self,r,t,dt,uv,width,valid,frame,driver,observation,captured=None):
        log=self.log=Diagnostics()
        if not self.ready or r.phase not in ("GUIDE","ALIGN"):
            return width
        if not valid or uv is None or not width or not isfinite(width):
            return width
        height=-float(r.pos[1])
        if height>155 or (r.phase=="GUIDE" and not r.guide.path):
            return width
        h=-float(self.c.position(uv,self.depth)[1])
        range_clock=t
        if observation is None:
            state=driver.get_state() if driver is not None else {}
            o=self.observation(frame,uv,state)
            if state.get('tof_sample') and captured is not None:
                # Keep both timestamps on perf_counter for deduplication.
                # Control-loop scheduling jitter must not create new packets.
                stamp,raw,o.pitch,o.roll=state['tof_sample']
                range_clock=captured
                o.tof_at=stamp
                # Keep the exact packet timestamp for diagnostics.
                log.range_cm=raw
        else:
            o=observation
        log.pad_guard_px,log.pad_quality,log.pad_red_px=o.guard,o.quality,o.red
        log.pad_raw_y=self.depth*(self.scale/width-1.)
        if o.tof is not None:
            log.pad_surface_cm=h-o.tof
        ref=self.reference['guard_px']
        if o.guard and .83*ref<o.guard<1.16*ref and o.quality>.56:
            log.pad_guard_y=self.depth*(ref/o.guard-1.)
            self.matches+=1
        # Diagnostics only. No ToF-derived pitch, bias or edge decisions.
        log.range_cm=log.range_cm if log.range_cm is not None else o.tof
        log.range_s=t+(o.tof_at-range_clock) if o.tof_at is not None else None
        log.range_pitch,log.range_roll=o.pitch,o.roll
        return width
