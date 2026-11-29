"""Discrete PIDF controller with first-order derivative filter and anti-windup (Lab 3 integration)."""

from dataclasses import dataclass
from typing import Dict, Any, Tuple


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
    ) -> Tuple[float, Dict[str, float]]:
        """Compute PIDF control output with anti-windup and saturation."""
        dt = max(float(dt), 1e-3)
        p = self.params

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
        if abs(u_unsat) > output_limit:
            if (u_unsat > 0 and eff_err > 0) or (u_unsat < 0 and eff_err < 0):
                i_term = p.ki * self.integral
                u_unsat = p_term + i_term + d_term + feedforward
            else:
                self.integral = next_integral
        else:
            self.integral = next_integral

        u = max(-output_limit, min(output_limit, u_unsat))

        if abs(u) < deadband_rc:
            u = 0.0
        elif min_effective_rc > 0.0 and 0.0 < abs(u) < min_effective_rc and abs(eff_err) > 0.0:
            u = min_effective_rc if u > 0 else -min_effective_rc

        terms = {
            "p": p_term,
            "i": i_term,
            "d": d_term,
            "ff": feedforward,
            "u_raw": u_unsat,
            "u_sat": u,
        }
        return u, terms
