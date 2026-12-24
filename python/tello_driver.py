"""Tello SDK 3.0 UDP driver and Lab1-based Dry-Run physics simulator."""

import csv
import socket
from collections import deque
import math
import threading
import time
from typing import Dict, Any, Optional, Tuple
import numpy as np


class BaseDroneDriver:
    """Common interface for real Tello UDP driver and dry-run simulator."""

    def connect(self) -> bool:
        raise NotImplementedError

    def takeoff(self) -> bool:
        raise NotImplementedError

    def takeoff_async(self, initial_up_cm: int = 0) -> None:
        if self.takeoff() and initial_up_cm >= 20:
            self.move_up(initial_up_cm)

    def land(self) -> bool:
        raise NotImplementedError

    def emergency(self) -> None:
        raise NotImplementedError

    def move_up(self, cm: int) -> bool:
        raise NotImplementedError

    def send_rc(self, a: int, b: int, c: int, d: int) -> None:
        raise NotImplementedError

    def get_state(self) -> Dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class TelloUDPDriver(BaseDroneDriver):
    """Direct Tello SDK 3.0 UDP driver (Port 8889 commands + Port 8890 telemetry)."""

    def __init__(self, cfg: Dict[str, Any]):
        dcfg = cfg["drone"]
        self.ip = str(dcfg.get("ip", "192.168.10.1"))
        self.cmd_port = int(dcfg.get("cmd_port", 8889))
        self.state_port = int(dcfg.get("state_port", 8890))
        self.timeout = float(dcfg.get("cmd_timeout_s", 0.5))

        self.cmd_sock: Optional[socket.socket] = None
        self.state_sock: Optional[socket.socket] = None
        self._state_thread: Optional[threading.Thread] = None
        self._running = False
        self._state_lock = threading.Lock()
        self._last_state_time: Optional[float] = None
        self._cmd_lock = threading.Lock()
        self._land_retry = threading.Event()
        self._state: Dict[str, Any] = {
            "rc_send_errors": 0,
            "last_rc_errno": 0,
            "bat": 100,
            "h": 0,
            "tof": 0,
            "pitch": 0,
            "roll": 0,
            "yaw": 0,
            "vgx": 0,
            "vgy": 0,
            "vgz": 0,
            "connected": False,
        }
        self.is_flying = False
        self.takeoff_pending = False
        self._takeoff_ok: Optional[bool] = None
        self._events = []
        self._event_lock = threading.Lock()
        self._generation = 0
        self.takeoff_attempted = False
        self.takeoff_result = ""
        self._last_rc_send = None
        self._rc_count = 0
        self._rc_gap_ms = 0.
        self.early_lap = None  # only set by an explicit full-lap Z selection
        self._motion_sent = False

    def _event(self, kind, command, detail="", peer=None):
        with self._event_lock:
            self._events.append((time.perf_counter(),kind,command,str(detail)[:160],
                                 peer[0] if peer else "",peer[1] if peer else ""))

    def save_command_log(self, path, video_start):
        with self._event_lock:
            events = list(self._events)
        with path.open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(("video_s","event","command","detail","peer_ip","peer_port"))
            for when,*row in events:
                w.writerow((round(when-video_start,6),*row))

    def connect(self) -> bool:
        # Check if PC has an IP on the Tello subnet (192.168.10.x) when using default IP
        local_bind_ip = ""
        if self.ip.startswith("192.168.10."):
            try:
                probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                probe.connect((self.ip, self.cmd_port))
                src_ip = probe.getsockname()[0]
                probe.close()
                if src_ip.startswith("192.168.10."):
                    local_bind_ip = src_ip
                else:
                    print(
                        f"[Tello] 警告：電腦目前用來連 {self.ip} 的網卡 IP 為 {src_ip}（非 192.168.10.x）！\n"
                        "        請檢查電腦 Wi-Fi 是否真的連在 TELLO-xxxxxx（Windows 常因無網際網路自動切回原本 Wi-Fi）。"
                    )
            except OSError:
                pass

        self.cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd_sock.settimeout(1.5)
        try:
            self.cmd_sock.bind((local_bind_ip, self.cmd_port))
        except OSError:
            self.cmd_sock.bind((local_bind_ip, 0))

        self.state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.state_sock.settimeout(0.5)
        try:
            self.state_sock.bind(("0.0.0.0", self.state_port))
        except OSError as exc:
            print(f"[Tello] 警告：無法綁定狀態埠 {self.state_port} ({exc})，將僅使用指令埠。")
            self.state_sock.close()
            self.state_sock = None

        self._running = True
        if self.state_sock is not None:
            self._state_thread = threading.Thread(target=self._state_loop, daemon=True)
            self._state_thread.start()

        ok = False
        for attempt in range(1, 4):
            resp = self._send_command("command", wait_timeout=1.5)
            if resp == "ok":
                ok = True
                break
            print(f"[Tello] 第 {attempt}/3 次握手無回應 (response={resp})...")
            time.sleep(0.3)

        with self._state_lock:
            self._state["connected"] = ok

        if ok:
            bat_resp = self._send_command("battery?", wait_timeout=2.0)
            if bat_resp and bat_resp.strip().isdigit():
                with self._state_lock:
                    self._state["bat"] = int(bat_resp.strip())
        return ok

    def _state_loop(self) -> None:
        while self._running and self.state_sock is not None:
            try:
                data, peer = self.state_sock.recvfrom(1024)
                stamp = time.perf_counter()
                text = data.decode("utf-8", errors="ignore").strip()
                parsed = {}
                for item in text.split(";"):
                    if ":" in item:
                        k, v = item.split(":", 1)
                        try:
                            parsed[k.strip()] = float(v) if "." in v else int(v)
                        except ValueError:
                            pass
                if parsed:
                    if self.early_lap is not None and peer[0] == self.ip:
                        self.early_lap.state(stamp,parsed)
                    with self._state_lock:
                        self._state.update(parsed)
                        # A new height-only packet must not refresh the age of
                        # an older range. Keep the original time for diagnostics.
                        if "tof" in parsed and peer[0] == self.ip:
                            self._state["tof_sample"] = (stamp, parsed["tof"],
                                                        parsed.get("pitch"), parsed.get("roll"))
                        self._last_state_time = time.monotonic()
                        self._state["connected"] = True
            except socket.timeout:
                continue
            except OSError:
                break

    def _read_pending(self, sock, command, limit=32):
        """Record already queued UDP packets before sending a new transaction."""
        sock.settimeout(0.)
        for _ in range(limit):
            try:
                data, peer = sock.recvfrom(1024)
            except (BlockingIOError, socket.timeout):
                break
            except OSError as exc:
                self._event("drain_error",command,exc)
                break
            self._event("queued_before_send",command,data.decode("utf8","replace").strip(),peer)


    def _send_command(self, cmd: str, wait_timeout: float | None = None,
                      generation=None) -> Optional[str]:
        sock = self.cmd_sock
        if sock is None:
            return None
        with self._cmd_lock:
            old_to = sock.gettimeout()
            early = self.early_lap if cmd == "takeoff" else None
            try:
                self._read_pending(sock, cmd)
                if generation is not None and generation != self._generation:
                    return None
                sock.settimeout(wait_timeout or old_to or self.timeout)
                sock.sendto(cmd.encode("utf-8"), (self.ip, self.cmd_port))
                self._event("sent",cmd)
                if early is not None:
                    early.begin(time.perf_counter())
                deadline = time.monotonic() + (wait_timeout or old_to or self.timeout)
                while True:
                    if generation is not None and generation != self._generation:
                        return None
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise socket.timeout()
                    # Don't hold the command lock for the full takeoff timeout
                    # if the operator requests landing while awaiting the ACK.
                    if cmd == "land" and self._land_retry.is_set():
                        self._land_retry.clear()
                        sock.sendto(b"land", (self.ip, self.cmd_port))
                        self._event("manual_resend",cmd)
                    poll = .10
                    sock.settimeout(min(poll,remaining) if generation is not None else remaining)
                    try:
                        data, peer = sock.recvfrom(1024)
                    except socket.timeout:
                        if generation is None:
                            raise
                        continue
                    raw = data.decode("utf8","replace").strip()
                    reply = raw.lower()
                    # A numeric battery reply must not consume a takeoff ACK.
                    if peer != (self.ip,self.cmd_port):
                        self._event("other_source",cmd,raw,peer)
                        continue
                    if reply.startswith(("error","out of range","unknown command")):
                        mixed = early is not None and early.finish()
                        self._event("candidate" if mixed else "rejected",cmd,raw,peer)
                        return reply
                    if cmd == "battery?":
                        valid = reply.isascii() and reply.isdigit() and 0 <= int(reply) <= 100
                    elif cmd.endswith("?"):
                        valid = bool(reply)
                    else:
                        valid = reply == "ok"
                    if valid:
                        mixed = early is not None and early.finish()
                        self._event("candidate" if mixed else "reply",cmd,raw,peer)
                        return reply
                    self._event("unexpected_reply",cmd,raw,peer)
            except socket.timeout:
                self._event("timeout",cmd)
                return None
            except OSError as exc:
                self._event("io_error",cmd,exc)
                return None
            finally:
                if early is not None:
                    early.finish()
                try:
                    sock.settimeout(old_to)
                except OSError:
                    pass

    def takeoff(self) -> bool:
        return self._takeoff(self._generation)

    def try_early_lap(self, captured, offset_cm, width, ref):
        early = self.early_lap
        if (early is None or not self.takeoff_pending or self.is_flying):
            return False
        if not early.claim(time.perf_counter(),captured,offset_cm,width,ref):
            return False
        # Flight was observed. Keep the SDK transaction independent and never
        # synthesize a successful takeoff response or issue an extra up command.
        self.is_flying = True
        self._event("early_handoff","takeoff",f"{early.claimed_at-early.sent_at:.4f}")
        return True

    def _takeoff(self, generation) -> bool:
        print("[Tello] 發送 takeoff 指令...")
        self.takeoff_attempted = True
        resp = self._send_command("takeoff", wait_timeout=10.0, generation=generation)
        if generation != self._generation:
            self._event("cancelled","takeoff",resp)
            return False
        if self.early_lap is not None and self.early_lap.claimed_at is not None:
            self.takeoff_result = "candidate_" + resp if resp else "no_ack"
            print(f"[Tello] Early lap active. Overlapping response: {self.takeoff_result}")
            return False
        self.takeoff_result = resp or "no_ack"
        ok = resp == "ok"
        if ok:
            self.is_flying = True
        print(f"[Tello] takeoff 回應：{resp}")
        return ok

    def takeoff_async(self, initial_up_cm: int = 0) -> None:
        """Send takeoff in background thread so camera tracking and HUD never freeze."""
        if self.is_flying or self.takeoff_pending or self.takeoff_attempted:
            return
        self.takeoff_attempted = True
        generation = self._generation
        self._event("requested","takeoff")
        self.takeoff_pending = True
        self._takeoff_ok = None

        def _worker() -> None:
            try:
                ok = self._takeoff(generation)
                if ok and initial_up_cm >= 20 and generation == self._generation:
                    self.move_up(initial_up_cm, generation=generation)
                self._takeoff_ok = ok
            finally:
                self.takeoff_pending = False

        threading.Thread(target=_worker, daemon=True).start()

    def retry_pending_land(self):
        """Only used on an explicit L press in the landing view."""
        self._land_retry.set()

    def land(self) -> bool:
        self._land_retry.clear()
        if self.early_lap is not None:
            self.early_lap.finish()
        self._generation += 1
        generation = self._generation
        self._event("requested","land")
        self.send_rc(0, 0, 0, 0)
        time.sleep(0.05)
        print("[Tello] 發送 land 指令...")
        resp = self._send_command("land", wait_timeout=8.0, generation=generation)
        self.is_flying = False
        self.takeoff_pending = False
        print(f"[Tello] land 回應：{resp}")
        return resp == "ok"

    def emergency(self) -> None:
        if self.early_lap is not None:
            self.early_lap.finish()
        self._generation += 1
        self._event("requested","emergency")
        print("[Tello] !!! 緊急斷電 emergency !!!")
        if self.cmd_sock is not None:
            try:
                self.cmd_sock.sendto(b"emergency", (self.ip, self.cmd_port))
            except OSError:
                pass
        self.is_flying = False
        self.takeoff_pending = False

    def move_up(self, cm: int, generation=None) -> bool:
        cm = int(max(20, min(500, cm)))
        resp = self._send_command(f"up {cm}", wait_timeout=6.0, generation=generation)
        return resp is not None and "ok" in resp.lower()

    def send_rc(self, a: int, b: int, c: int, d: int) -> None:
        if self.cmd_sock is None:
            return
        a = int(max(-100, min(100, round(a))))
        b = int(max(-100, min(100, round(b))))
        c = int(max(-100, min(100, round(c))))
        d = int(max(-100, min(100, round(d))))
        msg = f"rc {a} {b} {c} {d}".encode("utf-8")
        try:
            self.cmd_sock.sendto(msg, (self.ip, self.cmd_port))
            when = time.perf_counter()
            if self._last_rc_send is not None:
                self._rc_gap_ms = (when-self._last_rc_send)*1000
            self._last_rc_send = when
            self._rc_count += 1
            if self._rc_count == 1:
                self._event("first_sent","rc",msg)
            if self.early_lap is not None and not self._motion_sent and any((a,b,c,d)):
                self._motion_sent = True
                self._event("first_nonzero","rc",msg)
            # Some firmwares report RC errors asynchronously. Never steal
            # replies from a synchronous command or block the control loop.
            if self._rc_count % 3 == 0 and self._cmd_lock.acquire(blocking=False):
                try:
                    timeout = self.cmd_sock.gettimeout()
                    try:
                        self._read_pending(self.cmd_sock, "rc", limit=8)
                    finally:
                        self.cmd_sock.settimeout(timeout)
                finally:
                    self._cmd_lock.release()
        except OSError as exc:
            self._event("send_error","rc",exc)
            with self._state_lock:
                self._state["rc_send_errors"] += 1
                self._state["last_rc_errno"] = getattr(exc, "winerror", None) or exc.errno or -1

    def get_state(self) -> Dict[str, Any]:
        with self._state_lock:
            state = dict(self._state)
            state.update(rc_packets_sent=self._rc_count,rc_gap_ms=self._rc_gap_ms)
            if self._last_state_time is not None:
                state["state_age_ms"] = (time.monotonic() - self._last_state_time) * 1000
            return state

    def close(self) -> None:
        if self.is_flying:
            try:
                self.land()
            except Exception:
                pass
        self._running = False
        if self.cmd_sock is not None:
            try:
                self.cmd_sock.close()
            except OSError:
                pass
            self.cmd_sock = None
        if self.state_sock is not None:
            try:
                self.state_sock.close()
            except OSError:
                pass
            self.state_sock = None


class _SecondOrderPlant:
    """Continuous 2nd-order transfer function G(s) = num0 / (s^2 + a1*s + a0) discretized via Euler."""

    def __init__(self, num0: float, a1: float, a0: float):
        self.num0 = float(num0)
        self.a1 = float(a1)
        self.a0 = float(a0)
        self.y = 0.0
        self.dy = 0.0

    def step(self, u: float, dt: float) -> float:
        ddy = self.num0 * u - self.a1 * self.dy - self.a0 * self.y
        self.dy += ddy * dt
        self.y += self.dy * dt
        return self.y


class FieldVelocity:
    """Delayed first-order speed response, fitted to the R423 camera plane."""
    def __init__(self, gain, delay_s, tau_s, power=1.):
        self.gain, self.delay_s, self.tau_s = gain, delay_s, tau_s
        self.power = power
        self.reset()

    def reset(self):
        self.clock = self.command = self.y = 0.
        self.pending = deque()

    def step(self, value, dt):
        if self.power != 1.:
            # 18:55 M fits. Gain is measured at RC 30, with lower response
            # to small commands. Keep the original linear model for A-M.
            value = math.copysign(30.*(abs(value)/30.)**self.power,value)
        self.pending.append((self.clock+self.delay_s,value))
        while self.pending and self.pending[0][0] <= self.clock+1e-9:
            self.command = self.pending.popleft()[1]
        self.clock += dt
        alpha = -math.expm1(-dt/self.tau_s)
        self.y += alpha*(self.gain*self.command-self.y)
        return self.y


class SimulatedTelloDriver(BaseDroneDriver):
    """R423 simulation with measured X/Z response and Lab 1 pitch dynamics."""

    def __init__(self, cfg: Dict[str, Any], slow=False):
        self.square = "square_geometry" in cfg
        if self.square:
            from square_sim import SquareSim
            self.plant = SquareSim()
        else:
            from right_sim import RightSim
            self.right_sim = RightSim(slow=slow)
        self.cfg = cfg
        ref = cfg["lab1_lab3_reference"]
        gy_den = ref.get("Gy_den", [1.0, 2.4, 4.0])
        # Normalized velocity response G(s) with unit DC gain: G_norm(s) = G(s) / G(0)
        self.vy_filter = _SecondOrderPlant(gy_den[2], gy_den[1], gy_den[2])
        self.rc_to_vel = float(ref.get("sim_rc_to_vel_cm_s", 1.4))
        if self.square:
            self.vx_filter, self.vz_filter = [
                FieldVelocity(gain, delay, tau, power)
                for delay,tau,gain,power,_,_ in self.plant.axes
            ]
        else:
            self.vx_filter = FieldVelocity(*ref["sim_x_response"])
            self.vz_filter = FieldVelocity(*ref["sim_z_response"])
        self.noise_cm = float(ref.get("sim_noise_cm", 0.3))

        # 3D depth-axis (Y) drift simulation for testing monocular bbox-width depth_hold
        self.depth_disturb_enabled = bool(ref.get("sim_depth_disturbance_enabled", False))
        g = cfg["square_geometry" if self.square else "circle_geometry"]
        self.depth_ref_cm = float(g["camera_board_cm"] - g["body_board_cm"])
        self.depth_wind_cm_s = float(ref.get("sim_depth_wind_cm_s", 10.0))
        self.depth_cm = self.depth_ref_cm
        self.plane_scale = 1.
        self.span_product = None  # Set by configure_projection for the actual image.
        self._depth_gust = 0.0
        self._flight_elapsed_s = 0.0

        self.x_cm = 0.0
        self.y_cm = 0.0
        self.early_lap = None
        self.takeoff_attempted = False
        self.takeoff_result = ""
        self.climb_clock = 0.
        self.last_sim_state = -1.
        self.is_flying = False
        self.takeoff_pending = False
        self._takeoff_ok: Optional[bool] = None
        self.last_rc = (0, 0, 0, 0)
        self.last_t = time.perf_counter()

    def configure_projection(self, geometry):
        if self.square:
            self.depth_ref_cm = self.depth_cm = geometry.nominal
            span = self.cfg["square_geometry"]["sim_span_cm"]
            self.geometry = geometry
            self.launch_x = geometry.start_x
            z = -geometry.bottom
            ends = geometry.pixels([[-span/2,z],[span/2,z]],geometry.nominal)
            self.span_product = float(np.linalg.norm(ends[1]-ends[0]))*geometry.nominal
            self.x_cm = self.launch_x
            return
        # The field model was fitted to apparent centimetres on the board.
        # Convert lateral/vertical dynamics once, leaving pitch in depth cm.
        self.depth_ref_cm = self.depth_cm = geometry.nominal
        self.plane_scale = geometry.nominal / geometry.board_cm
        span = self.cfg["circle_geometry"]["sim_span_cm"]
        z = -geometry.center_height + geometry.radius
        ends = geometry.pixels([[-span/2,z], [span/2,z]])
        self.span_product = float(np.linalg.norm(ends[1]-ends[0])) * geometry.nominal

        self.right_sim.plane_scale = self.plane_scale
        self.x_cm = self.right_sim.x

    def connect(self) -> bool:
        return True

    def takeoff(self) -> bool:
        self.depth_cm = self.depth_ref_cm
        self._depth_gust = 0.0
        self._flight_elapsed_s = 0.0
        if self.square:
            self.plant.residual = [0.,0.]
            self._sim_leg,self._leg_begin = 0,0.
        self.vy_filter.y = 0.0
        self.vy_filter.dy = 0.0
        self.vx_filter.reset()
        self.vz_filter.reset()
        self.last_t = time.perf_counter()
        self.climb_clock = 0.
        self.last_sim_state = -1.
        if self.square:
            self.x_cm = self.launch_x
            self.y_cm = -self.plant.climb_cm[0]
        else:
            self.right_sim.started = None
            self.x_cm = self.right_sim.x
            self.y_cm = -self.right_sim.climb_cm[0]
        self.takeoff_attempted = self.takeoff_pending = True
        self.is_flying = False
        self.early_lap.begin(self.last_t)
        return True

    def try_early_lap(self, captured, offset_cm, width, ref):
        if not self.takeoff_pending or self.is_flying:
            return False
        if not self.early_lap.claim(max(self.last_t,captured),captured,offset_cm,width,ref):
            return False
        self.is_flying = True
        return True

    def takeoff_async(self, initial_up_cm: int = 0) -> None:
        if self.takeoff() and initial_up_cm >= 20:
            self.move_up(initial_up_cm)

    def land(self) -> bool:
        self.is_flying = False
        self.takeoff_pending = False
        self.last_rc = (0, 0, 0, 0)
        return True

    def emergency(self) -> None:
        self.is_flying = False
        self.takeoff_pending = False
        self.last_rc = (0, 0, 0, 0)

    def move_up(self, cm: int) -> bool:
        self.y_cm -= float(cm)
        return True

    def send_rc(self, a: int, b: int, c: int, d: int) -> None:
        self.last_rc = (
            int(max(-100, min(100, round(a)))),
            int(max(-100, min(100, round(b)))),
            int(max(-100, min(100, round(c)))),
            int(max(-100, min(100, round(d)))),
        )

    def projected_span_px(self) -> float:
        if self.square:
            extra = self.geometry.side_growth*min(1.,abs(self.x_cm)/self.geometry.half)
            return self.span_product*(1.+extra)/self.depth_cm
        return self.span_product / self.depth_cm

    def step_physics(self, dt=None, *, leg=0) -> Tuple[float, float]:
        """Advance simulated 3D drone position (X right, Z down on image plane, Y depth from camera)."""
        now = time.perf_counter() if dt is None else self.last_t+dt
        dt = min(0.1, max(1e-3, now - self.last_t if dt is None else dt))
        self.last_t = now
        if self.early_lap is not None and (self.takeoff_pending or self.is_flying):
            t = self.climb_clock
            self.climb_clock += dt
            plant = self.plant if self.square else self.right_sim
            if not self.square or not self.is_flying or self._flight_elapsed_s < self.vz_filter.delay_s:
                self.y_cm -= (np.interp(t+dt,plant.climb_s,plant.climb_cm)
                              - np.interp(t,plant.climb_s,plant.climb_cm))
            if t-self.last_sim_state >= .095:
                self.last_sim_state = t
                self.early_lap.state(now,self.get_state())
            if self.takeoff_pending and t >= (self.plant.reply if self.square else 4.6):
                self.early_lap.finish()
                self.is_flying = True
                self.takeoff_pending = False
                self.takeoff_result = "SIM"
        if not self.is_flying:
            return self.x_cm, self.y_cm

        elapsed = self._flight_elapsed_s
        self._flight_elapsed_s += dt
        axis_map = self.cfg["drone"]["axis_mapping"]
        a, b, c, _ = self.last_rc
        rc_x = a if axis_map["x_channel"] == "roll" else b
        rc_x *= int(axis_map["x_sign"])
        rc_z = c * int(axis_map["z_sign"])  # in image y-down cm
        dy = 0.
        if self.square:
            if self._sim_leg != leg:
                self._sim_leg,self._leg_begin = leg,elapsed
            dx,dy,dz = self.plant.disturbance(leg,elapsed-self._leg_begin,self.x_cm)
            self.x_cm += (self.plant.axis(0,self.vx_filter,rc_x,dt)+dx)*dt
            self.y_cm += (self.plant.axis(1,self.vz_filter,rc_z,dt)+dz)*dt
        else:
            rc_x,rc_z,drift_x,drift_z = self.right_sim.response(elapsed,rc_x,rc_z)
            vx = self.vx_filter.step(rc_x, dt)
            vz = self.vz_filter.step(rc_z, dt)
            self.x_cm += (vx+drift_x) * dt * self.plane_scale
            self.y_cm += (vz+drift_z) * dt * self.plane_scale

        # Simulate Y-axis depth drift & Lab 1 Gy(s) pitch response (+rc_y moves toward wall -> increases depth_cm)
        if self.depth_disturb_enabled:
            rc_y = (b * int(axis_map.get("y_sign", 1))) if axis_map["x_channel"] != "pitch" else 0.0
            vy_cmd = self.vy_filter.step(rc_y * self.rc_to_vel, dt)
            # Ramp in continuous directional drift + small gusts after 0.35s so takeoff reference locks cleanly
            wind_cm_s = 0.0
            if abs(self.depth_wind_cm_s) > 0.0 and self._flight_elapsed_s > 0.35:
                t_w = self._flight_elapsed_s - 0.35
                ramp = min(1.0, t_w / 0.8)
                w_mag = abs(self.depth_wind_cm_s)
                gust_lim = 0.25 * w_mag
                self._depth_gust = 0.90 * self._depth_gust + float(np.random.normal(0.0, 0.15 * w_mag))
                self._depth_gust = max(-gust_lim, min(gust_lim, self._depth_gust))
                wind_cm_s = ramp * (self.depth_wind_cm_s + self._depth_gust)
            # Relative numerical bounds, not obstacles. The old 110..330 clamp
            # teleported any reference above 330 cm on the first physics step.
            depth = self.depth_cm + (vy_cmd + wind_cm_s + dy) * dt
            self.depth_cm = max(.5*self.depth_ref_cm, min(1.5*self.depth_ref_cm, depth))

        noisy_x = self.x_cm + float(np.random.normal(0.0, self.noise_cm))
        noisy_y = self.y_cm + float(np.random.normal(0.0, self.noise_cm))
        return noisy_x, noisy_y

    def get_state(self) -> Dict[str, Any]:
        height = round(-self.y_cm)
        if self.square:
            tof = height
            if self.takeoff_pending:
                tof = round(np.interp(self.climb_clock,self.plant.climb_s,self.plant.tof))
        else:
            tof = round(-self.y_cm+self.right_sim.tof_offset)
        return {
            "bat": 95,
            "h": height if self.is_flying or self.takeoff_pending else 0,
            "tof": tof if self.is_flying or self.takeoff_pending else 10,
            "pitch": 0,
            "roll": 0,
            "yaw": 0,
            "vgx": int(self.vx_filter.y / 10.0),
            "vgy": int(self.vy_filter.y / 10.0),
            "vgz": int(self.vz_filter.y / 10.0),
            "depth_cm": round(self.depth_cm, 1),
            "depth_ref_cm": round(self.depth_ref_cm, 1),
            "connected": True,
        }

    def close(self) -> None:
        self.is_flying = False
        self.takeoff_pending = False
