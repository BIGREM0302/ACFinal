"""Tello SDK 3.0 UDP driver and Lab1-based Dry-Run physics simulator."""

import socket
import threading
import time
from typing import Dict, Any, Optional, Tuple
import numpy as np

from tello_twin import TelloTwin, random_params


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
        self.early_handoff_s = float(dcfg.get("early_takeoff_handoff_s", 2.3))

        self.cmd_sock: Optional[socket.socket] = None
        self.state_sock: Optional[socket.socket] = None
        self._state_thread: Optional[threading.Thread] = None
        self._keepalive_thread: Optional[threading.Thread] = None
        self._running = False
        self._last_tx_time = 0.0
        self._state_lock = threading.Lock()
        self._cmd_lock = threading.Lock()
        self._state: Dict[str, Any] = {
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
        self._takeoff_ok_s = float("nan")  # seconds from the take-off command to the firmware's "ok" (logged)
        self.touchdown_s = float("nan")  # seconds from the land command to the touchdown
        self._abort = False                # landing or motor stop requested: the take-off thread must let go of the socket
        self._cut = False                  # motors stopped by emergency(): nothing left to land
        self._t_state = -1e9               # arrival time of the newest telemetry packet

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
        self.cmd_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.cmd_sock.settimeout(1.5)
        try:
            self.cmd_sock.bind((local_bind_ip, self.cmd_port))
        except OSError:
            self.cmd_sock.bind((local_bind_ip, 0))

        self.state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.state_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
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
        for attempt in range(1, 6):
            resp = self._send_command("command", wait_timeout=1.5)
            if resp is not None and "ok" in resp.lower():
                ok = True
                break
            print(f"[Tello] 第 {attempt}/5 次握手無回應 (response={resp})...")
            time.sleep(0.35)

        with self._state_lock:
            self._state["connected"] = ok

        if ok:
            bat_resp = self._send_command("battery?", wait_timeout=2.0)
            if bat_resp and bat_resp.strip().isdigit():
                with self._state_lock:
                    self._state["bat"] = int(bat_resp.strip())
            # Keepalive prevents Tello SDK 15-second idle timeout while sitting in WAIT_START
            self._keepalive_thread = threading.Thread(target=self._keepalive_loop, daemon=True)
            self._keepalive_thread.start()
        return ok

    def _state_loop(self) -> None:
        while self._running and self.state_sock is not None:
            try:
                data, _ = self.state_sock.recvfrom(1024)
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
                    with self._state_lock:
                        self._state.update(parsed)
                        self._state["connected"] = True
                        self._t_state = time.perf_counter()
            except socket.timeout:
                continue
            except OSError:
                break

    def _drain_cmd_buffer(self) -> None:
        """Flush any stale UDP responses before sending a new command (prevents false instant 'ok')."""
        if self.cmd_sock is None:
            return
        old_to = self.cmd_sock.gettimeout()
        try:
            self.cmd_sock.settimeout(0.0)
            while True:
                try:
                    self.cmd_sock.recvfrom(1024)
                except (BlockingIOError, socket.timeout, OSError):
                    break
        finally:
            try:
                self.cmd_sock.settimeout(old_to)
            except OSError:
                pass

    def _keepalive_loop(self) -> None:
        """Send periodic lightweight keepalive in WAIT_START so Tello SDK never hits 15s timeout."""
        while self._running:
            time.sleep(1.0)
            if not self._running or self.is_flying or self.takeoff_pending:
                continue
            if time.perf_counter() - self._last_tx_time < 5.0:
                continue
            if self._cmd_lock.acquire(blocking=False):
                try:
                    if not self.is_flying and not self.takeoff_pending and self.cmd_sock is not None:
                        self._drain_cmd_buffer()
                        old_to = self.cmd_sock.gettimeout()
                        self.cmd_sock.settimeout(0.6)
                        try:
                            self.cmd_sock.sendto(b"battery?", (self.ip, self.cmd_port))
                            self._last_tx_time = time.perf_counter()
                            data, _ = self.cmd_sock.recvfrom(1024)
                            txt = data.decode("utf-8", errors="ignore").strip()
                            if txt.isdigit():
                                with self._state_lock:
                                    self._state["bat"] = int(txt)
                        except (socket.timeout, OSError):
                            pass
                        finally:
                            try:
                                self.cmd_sock.settimeout(old_to)
                            except OSError:
                                pass
                finally:
                    self._cmd_lock.release()

    def _send_command(self, cmd: str, wait_timeout: float | None = None) -> Optional[str]:
        if self.cmd_sock is None:
            return None
        with self._cmd_lock:
            self._drain_cmd_buffer()
            old_to = self.cmd_sock.gettimeout()
            if wait_timeout is not None:
                self.cmd_sock.settimeout(wait_timeout)
            try:
                self.cmd_sock.sendto(cmd.encode("utf-8"), (self.ip, self.cmd_port))
                self._last_tx_time = time.perf_counter()
                data, _ = self.cmd_sock.recvfrom(1024)
                return data.decode("utf-8", errors="ignore").strip()
            except socket.timeout:
                return None
            except OSError:
                return None
            finally:
                try:
                    self.cmd_sock.settimeout(old_to)
                except OSError:
                    pass

    def takeoff(self) -> bool:
        print("[Tello] 發送 takeoff 指令...")
        self._abort = self._cut = False
        t0 = time.perf_counter()
        resp = self._send_command("takeoff", wait_timeout=8.0)
        self._takeoff_ok_s = float("nan") if resp is None else time.perf_counter() - t0
        ok = resp is not None and "ok" in resp.lower()
        if not ok:
            # Fallback: if UDP 'ok' reply was lost in transit but telemetry confirms Tello is airborne
            if self._airborne():
                print(f"[Tello] 警告：takeoff 回應={resp}，但高度計顯示已升空，立即接手控制！")
                ok = True
        if ok:
            self.is_flying = True
        print(f"[Tello] takeoff 回應：{resp} (is_flying={self.is_flying})")
        return ok

    def takeoff_async(self, initial_up_cm: int = 0) -> None:
        """Send takeoff in background with early airborne handoff (saves 2-3s of idle SDK hover!)."""
        if self.is_flying or self.takeoff_pending:
            return
        self.takeoff_pending = True
        self._takeoff_ok = None
        self._takeoff_ok_s = float("nan")
        self._abort = self._cut = False

        def _worker() -> None:
            try:
                if initial_up_cm >= 20 or self.early_handoff_s <= 0.0:
                    ok = self.takeoff()
                    if ok and initial_up_cm >= 20:
                        self.move_up(initial_up_cm)
                    self._takeoff_ok = ok
                    return

                # Send takeoff directly and poll both UDP reply and height telemetry at 20Hz
                if self.cmd_sock is None:
                    self._takeoff_ok = False
                    return
                with self._cmd_lock:
                    self._drain_cmd_buffer()
                    t0 = time.perf_counter()
                    print("[Tello] 發送 takeoff 指令 (啟用升空即接手加速模式)...")
                    try:
                        self.cmd_sock.sendto(b"takeoff", (self.ip, self.cmd_port))
                        self._last_tx_time = t0
                    except OSError:
                        self._takeoff_ok = False
                        return

                    old_to = self.cmd_sock.gettimeout()
                    self.cmd_sock.settimeout(0.05)
                    resp: Optional[str] = None
                    early_handed = False
                    try:
                        while self._running and not self._abort and (time.perf_counter() - t0) < 8.5:
                            try:
                                data, _ = self.cmd_sock.recvfrom(1024)
                                resp = data.decode("utf-8", errors="ignore").strip()
                                self._takeoff_ok_s = time.perf_counter() - t0
                                break
                            except socket.timeout:
                                pass
                            except OSError:
                                break

                            elapsed_to = time.perf_counter() - t0
                            if early_handed and (not self.is_flying or elapsed_to >= self.early_handoff_s + 3.5):
                                break
                            if not early_handed and elapsed_to >= self.early_handoff_s:
                                if self._airborne():
                                    self.is_flying = True
                                    early_handed = True
                                    print(f"[Tello] 升空偵測 h={self._height()}cm (t={elapsed_to:.2f}s)，提前接手 RC 控制！")
                    finally:
                        try:
                            self.cmd_sock.settimeout(old_to)
                        except (OSError, AttributeError):
                            pass
                if self._abort:
                    return

                ok = (resp is not None and "ok" in resp.lower()) or early_handed or self._airborne()
                if ok:
                    self.is_flying = True
                self._takeoff_ok = ok
                print(f"[Tello] takeoff 完成：resp={resp}, early={early_handed}, is_flying={self.is_flying}")
            finally:
                self.takeoff_pending = False

        threading.Thread(target=_worker, daemon=True).start()

    def _send_now(self, msg: bytes) -> None:
        """Send without waiting for replies to earlier commands (safety commands must not queue up)."""
        sock = self.cmd_sock
        if sock is not None:
            try:
                sock.sendto(msg, (self.ip, self.cmd_port))
                self._last_tx_time = time.perf_counter()
            except OSError:
                pass

    def _height(self) -> Optional[int]:
        """Height from the telemetry [cm], None when no fresh packet is available."""
        with self._state_lock:
            return int(self._state.get("h", 0)) if time.perf_counter() - self._t_state < 1.0 else None

    def _airborne(self) -> bool:
        """The telemetry shows the drone in the air ("h" was up to 40 cm too low after take-off, so "tof" counts as well)."""
        with self._state_lock:
            return int(self._state.get("h", 0)) >= 30 or 40 <= int(self._state.get("tof", 0)) <= 400

    def land(self) -> bool:
        """Land at once, even during take-off; repeats the command until the drone sinks (packet lost or refused).

        Only changes of the reported height are used, because its absolute value can be 40 cm too low."""
        starting = self.takeoff_pending  # still on the way up: "height 0" does not mean that it stays on the ground
        self.is_flying = False
        self.takeoff_pending = False
        self._abort = True
        self.send_rc(0, 0, 0, 0)
        time.sleep(0.05)
        print("[Tello] 發送 land 指令...")
        self._send_now(b"land")
        t0 = time.perf_counter()
        old_reply = self._takeoff_ok_s != self._takeoff_ok_s  # the reply to "takeoff" may still arrive
        high: Optional[int] = None  # highest and then lowest height since the command
        low, t_low, t_next, resp = 0, t0, t0 + 1.5, None
        with self._cmd_lock:
            sock = self.cmd_sock
            if sock is None:
                return False
            sock.settimeout(0.1)
            while self._running and not self._cut and time.perf_counter() - t0 < 12.0:
                try:
                    resp = sock.recvfrom(1024)[0].decode("utf-8", errors="ignore").strip()
                except socket.timeout:
                    resp = None
                except OSError:
                    break
                now, h, reply = time.perf_counter(), self._height(), (resp or "").lower()
                if h is not None and (high is None or h > high):
                    high, low, t_low = h, h, now
                elif h is not None and h < low:
                    low, t_low = h, now
                sank = high is not None and high - low >= 20
                if "ok" in reply and old_reply and high is not None and not sank:
                    old_reply, reply = False, ""  # this one belongs to "takeoff"
                if "ok" in reply or (sank and now - t_low > 1.2):
                    self.touchdown_s = (t_low if sank else now) - t0
                    resp = resp if "ok" in reply else "ok (高度已停止下降)"
                    break
                if not sank and not self._airborne() and (now - t0 > 8.0 if starting else "error" in reply or now - t0 > 4.0):
                    break  # it was on the ground already
                if now >= t_next:
                    if not sank:
                        print("[Tello] 尚未下降，重送 land 指令...")
                        self._send_now(b"land")
                    t_next = now + 1.5
            try:
                sock.settimeout(1.5)
            except OSError:
                pass
        print(f"[Tello] land 回應：{resp}")
        return resp is not None and "ok" in resp.lower()

    def emergency(self) -> None:
        print("[Tello] !!! 緊急斷電 emergency !!!")
        self.is_flying = False
        self.takeoff_pending = False
        self._abort = self._cut = True
        for _ in range(3):  # three packets in case one gets lost
            self._send_now(b"emergency")
            time.sleep(0.02)

    def move_up(self, cm: int) -> bool:
        cm = int(max(20, min(500, cm)))
        resp = self._send_command(f"up {cm}", wait_timeout=6.0)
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
            self._last_tx_time = time.perf_counter()
        except OSError:
            pass

    def get_state(self) -> Dict[str, Any]:
        with self._state_lock:
            st = dict(self._state)
        st["takeoff_pending"] = self.takeoff_pending
        st["takeoff_ok_s"] = self._takeoff_ok_s
        return st

    def close(self) -> None:
        if self.is_flying or self.takeoff_pending:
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


class SimulatedTelloDriver(BaseDroneDriver):
    """Dry-Run drone simulator driven by Lab 1 identified 2nd-order dynamics + velocity integration."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        ref = cfg["lab1_lab3_reference"]
        gx_den = ref["Gx_den"]
        gy_den = ref.get("Gy_den", [1.0, 2.4, 4.0])
        gz_den = ref["Gz_den"]
        # Normalized velocity response G(s) with unit DC gain: G_norm(s) = G(s) / G(0)
        self.vx_filter = _SecondOrderPlant(gx_den[2], gx_den[1], gx_den[2])
        self.vy_filter = _SecondOrderPlant(gy_den[2], gy_den[1], gy_den[2])
        self.vz_filter = _SecondOrderPlant(gz_den[2], gz_den[1], gz_den[2])
        self.rc_to_vel = float(ref.get("sim_rc_to_vel_cm_s", 1.4))
        self.noise_cm = float(ref.get("sim_noise_cm", 0.3))

        # 3D depth-axis (Y) drift simulation for testing monocular bbox-width depth_hold
        self.depth_disturb_enabled = bool(ref.get("sim_depth_disturbance_enabled", False))
        self.depth_ref_cm = float(ref.get("sim_depth_ref_cm", 220.0))
        self.depth_wind_cm_s = float(ref.get("sim_depth_wind_cm_s", 10.0))
        self.depth_cm = self.depth_ref_cm
        self._depth_gust = 0.0
        self._flight_elapsed_s = 0.0

        self.x_cm = 0.0
        self.y_cm = 0.0
        self.is_flying = False
        self.takeoff_pending = False
        self._takeoff_ok: Optional[bool] = None
        self.last_rc = (0, 0, 0, 0)
        self.last_t = time.perf_counter()

    def set_initial_position_cm(self, x_cm: float, y_cm: float) -> None:
        self.x_cm = float(x_cm)
        self.y_cm = float(y_cm)

    def set_scene(self, path_cm: np.ndarray, frame_h_cm: float) -> None:
        """Track geometry hook (only needed by the identified plant)."""

    def connect(self) -> bool:
        return True

    def takeoff(self) -> bool:
        self.is_flying = True
        self.takeoff_pending = False
        self.depth_cm = self.depth_ref_cm
        self._depth_gust = 0.0
        self._flight_elapsed_s = 0.0
        self.vy_filter.y = 0.0
        self.vy_filter.dy = 0.0
        self.last_t = time.perf_counter()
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

    def get_depth_scale(self) -> float:
        """Return pinhole perspective scale factor (D_ref / D_current): >1 closer to camera, <1 closer to wall."""
        if not self.depth_disturb_enabled:
            return 1.0
        return float(max(0.65, min(1.55, self.depth_ref_cm / max(80.0, self.depth_cm))))

    def step_physics(self) -> Tuple[float, float]:
        """Advance simulated 3D drone position (X right, Z down on image plane, Y depth from camera)."""
        now = time.perf_counter()
        dt = min(0.1, max(1e-3, now - self.last_t))
        self.last_t = now
        if not self.is_flying:
            return self.x_cm, self.y_cm

        self._flight_elapsed_s += dt
        axis_map = self.cfg["drone"]["axis_mapping"]
        a, b, c, _ = self.last_rc
        rc_x = a if axis_map["x_channel"] == "roll" else b
        rc_x *= int(axis_map["x_sign"])
        rc_z = c * int(axis_map["z_sign"])  # in image y-down cm

        # Pass RC commands through Lab 1 2nd-order velocity dynamics
        vx = self.vx_filter.step(rc_x * self.rc_to_vel, dt)
        vz = self.vz_filter.step(rc_z * self.rc_to_vel, dt)

        self.x_cm += vx * dt
        self.y_cm += vz * dt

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
            self.depth_cm = float(max(110.0, min(330.0, self.depth_cm + (vy_cmd + wind_cm_s) * dt)))

        noisy_x = self.x_cm + float(np.random.normal(0.0, self.noise_cm))
        noisy_y = self.y_cm + float(np.random.normal(0.0, self.noise_cm))
        return noisy_x, noisy_y

    def get_state(self) -> Dict[str, Any]:
        return {
            "bat": 95,
            "h": 80 if self.is_flying else 0,
            "tof": 80 if self.is_flying else 10,
            "pitch": 0,
            "roll": 0,
            "yaw": 0,
            "vgx": int(self.vx_filter.y / 10.0),
            "vgy": int(self.vy_filter.y / 10.0),
            "vgz": int(self.vz_filter.y / 10.0),
            "depth_cm": round(self.depth_cm, 1),
            "depth_ref_cm": round(self.depth_ref_cm, 1),
            "takeoff_pending": self.takeoff_pending,
            "connected": True,
        }

    def close(self) -> None:
        self.is_flying = False
        self.takeoff_pending = False


class TwinTelloDriver(SimulatedTelloDriver):
    """Real-time dry-run driver around the identified Tello model, including the firmware take-off routine."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self.early_handoff_s = max(1.0, float(cfg["drone"].get("early_takeoff_handoff_s", 2.3)))
        self._rng = np.random.default_rng()
        spread = float(cfg["lab1_lab3_reference"].get("sim_twin_spread", 0.6))
        self._params = random_params(self._rng, spread)
        self._path = np.array([[0.0, 195.0]])
        self._floor = 255.0
        self._twin: Optional[TelloTwin] = None
        self._t0 = 0.0

    def set_scene(self, path_cm: np.ndarray, frame_h_cm: float) -> None:
        self._path = np.asarray(path_cm, dtype=np.float64)
        self._floor = max(float(self._path[:, 1].max()) + 25.0, min(float(self._path[:, 1].max()) + 60.0, float(frame_h_cm) - 6.0))

    def takeoff(self) -> bool:
        self.takeoff_async()
        return True

    def takeoff_async(self, initial_up_cm: int = 0) -> None:
        start = (float(self._path[0, 0]), float(self._path[0, 1]))
        self._twin = TelloTwin(self._params, start, self._floor, float(self._path[:, 1].max()), self._rng)
        self._t0 = time.perf_counter()
        self.takeoff_pending = True
        self.is_flying = False

    def send_rc(self, a: int, b: int, c: int, d: int) -> None:
        super().send_rc(a, b, c, d)
        if self._twin is not None:
            m = self.cfg["drone"]["axis_mapping"]
            self._twin.command(
                time.perf_counter() - self._t0,
                (self.last_rc[0] * int(m["x_sign"]), self.last_rc[1] * int(m.get("y_sign", 1)), self.last_rc[2] * -int(m["z_sign"]), 0),
            )

    def step_physics(self) -> Tuple[float, float]:
        if self._twin is None:
            return self.x_cm, self.y_cm
        t = time.perf_counter() - self._t0
        self._twin.advance(t)
        if self.takeoff_pending and t >= self.early_handoff_s:
            self.takeoff_pending = False
            self.is_flying = True
        self.x_cm, self.y_cm, self._w_cm = self._twin.measure()
        self.depth_cm = self._twin.p.cam_dist - self._twin.gap
        self.depth_ref_cm = self._twin.p.cam_dist - self._twin.p.wall_gap
        return self.x_cm, self.y_cm

    def apparent_width_cm(self) -> float:
        return self._twin.apparent_width_cm() if self._twin is not None else 17.0

    def shadow_offset_cm(self) -> Optional[float]:
        return self._twin.shadow_offset_cm() if self._twin is not None else None

    def get_depth_scale(self) -> float:
        return 1.0

    def get_state(self) -> Dict[str, Any]:
        st = super().get_state()
        if self._twin is not None:
            h = int(round(max(0.0, self._floor - self._twin.y) / 10.0)) * 10
            st.update(h=h, tof=int(max(10.0, self._floor - self._twin.y)), vgx=int(self._twin.vx / 10.0), vgz=int(self._twin.vz / 10.0))
        st["takeoff_pending"] = self.takeoff_pending
        return st
