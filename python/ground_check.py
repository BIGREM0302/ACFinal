"""Ground-only Tello link trace. No flight driver, RC messages or keyboard commands."""
import csv
from datetime import datetime
from pathlib import Path
import select
import socket
import time


TELLO = ("192.168.10.1", 8889)
LOGS = Path(__file__).resolve().parents[1] / "logs" / "ground_checks"


def collect(cmd, state, out, duration=25, interval=2.0):
    writer = csv.writer(out)
    writer.writerow(("elapsed_s", "event", "gap_or_rtt_ms", "payload"))
    start = time.monotonic()
    deadline = start + duration
    last = None
    count = replies = queries = 0
    longest = 0.0
    ack = False
    pending = None
    next_query = start
    next_update = start + 5
    while (now := time.monotonic()) < deadline:
        elapsed = round(now - start, 4)
        if pending and now - sent >= 1.5:
            writer.writerow((elapsed, "timeout", "", pending))
            if not ack:
                raise RuntimeError("No SDK handshake. Check Tello Wi-Fi and close other apps.")
            pending = None
        if pending is None and now >= next_query:
            # Only these two fixed messages may leave this tool.
            packet = b"battery?" if ack else b"command"
            cmd.send(packet)
            sent = time.monotonic()
            pending = packet.decode()
            queries += int(ack)
            writer.writerow((elapsed, "tx", "", pending))
            next_query = sent + interval
        if now >= next_update:
            print(f"{elapsed:.0f}s  battery replies {replies}/{queries}  state packets {count}")
            out.flush()
            next_update += 5
        ready, _, _ = select.select([cmd, state], [], [], min(0.1, deadline - now))
        for sock in ready:
            data, addr = sock.recvfrom(2048)
            if addr[0] != TELLO[0]:
                continue
            t = time.monotonic()
            value = data.decode("ascii", errors="replace").strip()
            if sock is state:
                if "bat:" not in value or "h:" not in value:
                    continue
                gap = t - (last if last is not None else start)
                longest = max(longest, gap)
                last = t
                count += 1
                writer.writerow((round(t-start, 4), "state", round(gap*1000, 2), value))
            else:
                rtt = round((t-sent)*1000, 2) if pending else ""
                writer.writerow((round(t-start, 4), "rx", rtt, value))
                if pending == "command" and value.lower() == "ok":
                    ack = True
                    print("SDK handshake OK. Measuring on the ground...")
                elif pending == "battery?" and value.isdigit() and 0 <= int(value) <= 100:
                    replies += 1
                else:
                    continue
                pending = None
    longest = max(longest, deadline - (last if last is not None else start))
    result = f"Battery replies {replies}/{queries}, state packets {count}, max state gap {longest:.3f}s"
    writer.writerow((duration, "summary", "", result))
    print(result)
    return count, replies, queries


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    path = LOGS / datetime.now().strftime("%Y%m%d_%H%M%S_ground.csv")
    print("Log:", path)
    with path.open("x", encoding="utf-8", newline="") as out:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cmd, \
                    socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as state:
                cmd.bind(("", 8889))
                cmd.connect(TELLO)
                if not cmd.getsockname()[0].startswith("192.168.10."):
                    raise RuntimeError("Connect Windows to TELLO Wi-Fi and try again.")
                state.bind(("", 8890))
                collect(cmd, state, out)
        except (RuntimeError, OSError, KeyboardInterrupt) as exc:
            csv.writer(out).writerow(("", "stopped", "", str(exc)))
            print("Stopped:", exc, "Close other Tello tools and check Wi-Fi.")
            return 1
    print("DONE. This measures the ground link only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
