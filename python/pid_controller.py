"""Discrete PIDF controller with first-order derivative filter and anti-windup (Lab 3 integration)."""

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple


@dataclass
class PIDFParams:
    kp: float
    ki: float
    kd: float
    tf: float = 0.05
    integral_limit: float = 120.0
    error_deadband_cm: float = 0.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PIDFParams":
        return cls(
            kp=float(d["kp"]),
            ki=float(d["ki"]),
            kd=float(d["kd"]),
            tf=float(d.get("tf", 0.05)),
            integral_limit=float(d.get("integral_limit", 120.0)),
            error_deadband_cm=float(d.get("error_deadband_cm", 0.0)),
        )


class PIDFController:
    """Parallel PIDF controller: C(s) = Kp + Ki/s + Kd*s/(Tf*s + 1)."""

    def __init__(self, params: PIDFParams):
        self.params = params
        self.integral = 0.0
        self.prev_error = 0.0
        self.d_filtered = 0.0
        self.initialized = False

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = 0.0
        self.d_filtered = 0.0
        self.initialized = False

    def update(
        self,
        error: float,
        dt: float,
        output_limit: float,
        feedforward: float = 0.0,
        deadband_rc: float = 0.0,
        min_effective_rc: float = 0.0,
        output_min: Optional[float] = None,
        output_max: Optional[float] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute PIDF control output with anti-windup and (optionally asymmetric) saturation."""
        dt = max(float(dt), 1e-3)
        p = self.params
        lo_lim = -float(output_limit) if output_min is None else float(output_min)
        hi_lim = float(output_limit) if output_max is None else float(output_max)

        # Deadband on small position error to avoid hovering jitter
        eff_err = 0.0 if abs(error) < p.error_deadband_cm else float(error)

        # Proportional
        p_term = p.kp * eff_err

        # Filtered Derivative: low-pass filter alpha = dt / (Tf + dt)
        if not self.initialized:
            raw_deriv = 0.0
            self.initialized = True
        else:
            raw_deriv = (eff_err - self.prev_error) / dt
        self.prev_error = eff_err

        if p.tf > 1e-6:
            alpha = dt / (p.tf + dt)
            self.d_filtered = (1.0 - alpha) * self.d_filtered + alpha * raw_deriv
        else:
            self.d_filtered = raw_deriv
        d_term = p.kd * self.d_filtered

        # Provisional integral with anti-windup clamping
        next_integral = self.integral + eff_err * dt
        next_integral = max(-p.integral_limit, min(p.integral_limit, next_integral))
        i_term = p.ki * next_integral

        u_unsat = p_term + i_term + d_term + feedforward

        # Conditional integration anti-windup: if saturated and error pushes deeper into saturation, freeze I
        if u_unsat > hi_lim and eff_err > 0:
            i_term = p.ki * self.integral
            u_unsat = p_term + i_term + d_term + feedforward
        elif u_unsat < lo_lim and eff_err < 0:
            i_term = p.ki * self.integral
            u_unsat = p_term + i_term + d_term + feedforward
        else:
            self.integral = next_integral

        u = max(lo_lim, min(hi_lim, u_unsat))

        if abs(u) < deadband_rc:
            u = 0.0
        elif min_effective_rc > 0.0 and 0.0 < abs(u) < min_effective_rc and abs(eff_err) > 0.0:
            u = min_effective_rc if u > 0 else -min_effective_rc
            u = max(lo_lim, min(hi_lim, u))

        terms = {
            "p": p_term,
            "i": i_term,
            "d": d_term,
            "ff": feedforward,
            "u_raw": u_unsat,
            "u_sat": u,
        }
        return u, terms


class BiquadCompensator:
    """Tustin-discretized biquad pole-zero compensator for active resonance damping.

    H(s) = (wd^2 / wz^2) * (s^2 + 2*zz*wz*s + wz^2) / (s^2 + 2*zd*wd*s + wd^2)
    - DC gain = 1.0 (zero steady-state distortion)
    - Bounded high-frequency gain = (wd / wz)^2
    - Cancels underdamped X-axis resonance (wz=1.0, zz=0.45) and places critically damped poles (wd, zd).
    """

    def __init__(
        self,
        enabled: bool = False,
        wz: float = 1.0,
        zz: float = 0.45,
        wd: float = 1.50,
        zd: float = 0.90,
    ):
        self.enabled = bool(enabled)
        self.wz = float(wz)
        self.zz = float(zz)
        self.wd = float(wd)
        self.zd = float(zd)
        self.x1 = 0.0
        self.x2 = 0.0
        self.y1 = 0.0
        self.y2 = 0.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any] | None) -> "BiquadCompensator":
        if not d:
            return cls(enabled=False)
        return cls(
            enabled=bool(d.get("enabled", False)),
            wz=float(d.get("wz", 1.0)),
            zz=float(d.get("zz", 0.45)),
            wd=float(d.get("wd", 1.50)),
            zd=float(d.get("zd", 0.90)),
        )

    def reset(self) -> None:
        self.x1 = 0.0
        self.x2 = 0.0
        self.y1 = 0.0
        self.y2 = 0.0

    def step(self, x: float, dt: float) -> float:
        if not self.enabled:
            return float(x)
        dt = max(1e-3, float(dt))
        k = 2.0 / dt
        k2 = k * k
        wz2 = self.wz * self.wz
        wd2 = self.wd * self.wd
        gain = wd2 / max(1e-9, wz2)

        b0 = gain * (k2 + 2.0 * self.zz * self.wz * k + wz2)
        b1 = gain * (2.0 * wz2 - 2.0 * k2)
        b2 = gain * (k2 - 2.0 * self.zz * self.wz * k + wz2)

        a0 = k2 + 2.0 * self.zd * self.wd * k + wd2
        a1 = 2.0 * wd2 - 2.0 * k2
        a2 = k2 - 2.0 * self.zd * self.wd * k + wd2

        x = float(x)
        y = (b0 * x + b1 * self.x1 + b2 * self.x2 - a1 * self.y1 - a2 * self.y2) / a0
        self.x2, self.x1 = self.x1, x
        self.y2, self.y1 = self.y1, y
        return y
