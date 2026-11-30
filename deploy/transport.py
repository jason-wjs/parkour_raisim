"""Latest-only UDP transport, wire-compatible with ``bridge_g1/g1_udp_bridge.cpp``.

Datagram = header ``!4sBBHQQII`` (magic ``ULDP``, version, 0, 0, seq, send_time_ns,
meta_len, payload_len) + CRC32 + JSON meta + raw ndarray payload. Receivers drain the
socket and keep only the newest packet, so a slow consumer never acts on stale data.

Ports (all localhost by default):
    55001 state  low-level -> runtime   50 Hz  q, dq, quat_wxyz, gyro, buttons, sticks, [base_pose]
    55002 cmd    runtime -> low-level   50 Hz  q_des, qd_des, kp, kd, enable, [tau_ff], state_receive_time_ns
    55003 map    perception -> runtime  10 Hz  neural_map (26,15,4) f32, map_pose (4,), timestamp_ns
    55004 goal   external -> runtime    any    dx, dy, dyaw, active
    55005 lidar  sim2sim / Livox adapter -> perception  10 Hz  chunked points (n,3) + poses

Command enable values are 0 idle, 1 stand-up/hold, 2 active policy and 3 damping.
Each cloud chunk carries frame_seq, chunk_idx, num_chunks, timestamp_ns, lidar_pose, base_pose and points.
"""
from __future__ import annotations

import json
import os
import select
import socket
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

STATE_PORT, CMD_PORT, MAP_PORT, GOAL_PORT, LIDAR_PORT, LIVOX_PORT = 55001, 55002, 55003, 55004, 55005, 55006
BUTTONS = ("start", "stop", "A", "up", "down")
STICKS = ("lx", "ly", "rx", "ry")
CMD_IDLE, CMD_STAND, CMD_ACTIVE, CMD_DAMPING = range(4)
LIDAR_CHUNK_POINTS, LIDAR_FRAME_POINTS = 4096, 20000

_MAGIC, _VERSION = b"ULDP", 1
_HEADER = struct.Struct("!4sBBHQQII")
_CRC = struct.Struct("!I")
_TYPE = "__udp_latest_type__"
_BUF = 1 << 20
try:
    CLOCK_ID = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
except OSError:
    CLOCK_ID = None


def now_ns() -> int:
    """CLOCK_MONOTONIC ns, identical to the C++ bridge's steady_clock."""
    return time.monotonic_ns()


@dataclass(frozen=True)
class Packet:
    seq: int
    send_time_ns: int
    recv_time_ns: int
    data: Any


def acquisition_age_ns(packet: Packet, now: int | None = None) -> int | float:
    """Age on a common clock, or sender-reported age plus local residence across hosts."""
    now = now_ns() if now is None else now
    stamp = int(packet.data.get("timestamp_ns", packet.send_time_ns))
    clock_id = packet.data.get("clock_id")
    age_at_send = int(packet.data.get("acquisition_age_ns", packet.send_time_ns - stamp))
    if CLOCK_ID is not None and clock_id == CLOCK_ID:
        age = now - stamp
    elif age_at_send >= 0:
        send_clock_id = packet.data.get("sender_clock_id", clock_id)
        local_origin = packet.send_time_ns if CLOCK_ID is not None and send_clock_id == CLOCK_ID else packet.recv_time_ns
        age = age_at_send + now - local_origin
    else:
        # A legacy adapter may omit its sensor clock domain.
        age = now - packet.recv_time_ns if clock_id is None else -1
    return age if age >= 0 else float("inf")


def _pack(value: Any, chunks: list[bytes], offset: list[int]) -> Any:
    if isinstance(value, np.ndarray):
        raw = np.ascontiguousarray(value).tobytes()
        meta = {_TYPE: "ndarray", "dtype": value.dtype.str, "shape": list(value.shape),
                "offset": offset[0], "nbytes": len(raw)}
        chunks.append(raw)
        offset[0] += len(raw)
        return meta
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _pack(v, chunks, offset) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_pack(v, chunks, offset) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"unsupported payload type {type(value)!r}")


def _unpack(meta: Any, payload: memoryview) -> Any:
    if isinstance(meta, list):
        return [_unpack(v, payload) for v in meta]
    if not isinstance(meta, dict):
        return meta
    if meta.get(_TYPE) == "ndarray":
        o, n = int(meta["offset"]), int(meta["nbytes"])
        return np.frombuffer(payload[o:o + n], dtype=np.dtype(meta["dtype"])).reshape(meta["shape"])
    return {k: _unpack(v, payload) for k, v in meta.items()}


def encode(data: dict, seq: int) -> bytes:
    chunks: list[bytes] = []
    meta = json.dumps(_pack(data, chunks, [0]), separators=(",", ":")).encode()
    payload = b"".join(chunks)
    header = _HEADER.pack(_MAGIC, _VERSION, 0, 0, seq, now_ns(), len(meta), len(payload))
    crc = zlib.crc32(payload, zlib.crc32(meta, zlib.crc32(header))) & 0xFFFFFFFF
    return header + _CRC.pack(crc) + meta + payload


def decode(packet: bytes, recv_time_ns: int = 0) -> Packet:
    if len(packet) < _HEADER.size + _CRC.size:
        raise ValueError("packet too short")
    magic, version, _, _, seq, send_ns, meta_len, payload_len = _HEADER.unpack_from(packet)
    if magic != _MAGIC or version != _VERSION:
        raise ValueError("bad magic/version")
    start = _HEADER.size + _CRC.size
    if len(packet) != start + meta_len + payload_len:
        raise ValueError("length mismatch")
    crc = zlib.crc32(packet[start:], zlib.crc32(packet[:_HEADER.size])) & 0xFFFFFFFF
    if crc != _CRC.unpack_from(packet, _HEADER.size)[0]:
        raise ValueError("crc mismatch")
    meta = json.loads(packet[start:start + meta_len])
    return Packet(seq, send_ns, recv_time_ns, _unpack(meta, memoryview(packet)[start + meta_len:]))


class Sender:
    def __init__(self, host: str, port: int):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, _BUF)
        self._target, self._seq, self._lock = (host, int(port)), 0, threading.Lock()

    def send(self, data: dict) -> int:
        with self._lock:
            return self._send(data)

    def _send(self, data: dict) -> int:
        seq, self._seq = self._seq, self._seq + 1
        self._sock.sendto(encode(data, seq), self._target)
        return seq

    def send_lidar_points(self, points, lidar_pose, base_pose, timestamp_ns: int | None = None) -> int:
        """Send a yaw-local XYZ frame in UDP chunks with one shared acquisition timestamp."""
        points = _f32(points)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) > LIDAR_FRAME_POINTS:
            raise ValueError("expected up to 20,000 XYZ points")
        stamp = now_ns() if timestamp_ns is None else int(timestamp_ns)
        poses = dict(lidar_pose=_f32(lidar_pose), base_pose=_f32(base_pose))
        count = max(1, (len(points) + LIDAR_CHUNK_POINTS - 1) // LIDAR_CHUNK_POINTS)
        with self._lock:
            frame_seq = self._seq
            for idx in range(count):
                first = idx * LIDAR_CHUNK_POINTS
                self._send(dict(frame_seq=frame_seq, chunk_idx=idx, num_chunks=count, timestamp_ns=stamp,
                                clock_id=CLOCK_ID, points=points[first:first + LIDAR_CHUNK_POINTS], **poses))
        return frame_seq

    def close(self) -> None:
        self._sock.close()


class Receiver:
    """Background receiver keeping the newest decoded packet (``keep_all`` calls back on every one)."""

    def __init__(self, host: str, port: int, on_packet: Callable[[Packet], None] | None = None,
                 keep_all: bool = False, reassemble_lidar: bool = False):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if os.environ.get("PARKOUR_UDP_LOCAL_ONLY") == "1":
            host = "127.0.0.1"  # isolated benchmark processes take exclusive loopback ports
        else:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * _BUF)
        self._sock.bind((host, int(port)))
        self._sock.setblocking(False)
        self._on_packet, self._keep_all = on_packet, keep_all or reassemble_lidar
        self._lidar = LidarReassembler() if reassemble_lidar else None
        self._cond = threading.Condition()
        self._latest: Packet | None = None
        self.errors = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not select.select([self._sock], [], [], 0.05)[0]:
                continue
            raws = []
            while True:
                try:
                    raws.append((self._sock.recv(65535), now_ns()))
                except (BlockingIOError, OSError):
                    break
            for raw, t in (raws if self._keep_all else reversed(raws)):
                try:
                    pkt = decode(raw, t)
                    if self._lidar is not None:
                        pkt = self._lidar.push(pkt)
                        if pkt is None:
                            continue
                except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                    self.errors += 1
                    continue
                if self._on_packet is not None:
                    self._on_packet(pkt)
                with self._cond:
                    self._latest = pkt
                    self._cond.notify_all()
                if not self._keep_all:
                    break

    def latest(self) -> Packet | None:
        with self._cond:
            return self._latest

    def wait_next(self, after_seq: int | None, timeout_s: float | None = None) -> Packet | None:
        """Block until a packet newer than ``after_seq`` arrives (sender restarts reset seq)."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._cond:
            while self._latest is None or (after_seq is not None and self._latest.seq == after_seq):
                remaining = None if deadline is None else deadline - time.monotonic()
                if self._stop.is_set() or (remaining is not None and remaining <= 0):
                    return None
                self._cond.wait(remaining)
            return self._latest

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=0.5)
        self._sock.close()


class LidarReassembler:
    """Publish complete frames only, with bounded storage for incomplete frames."""

    def __init__(self):
        self.pending = {}
        self.completed = None

    def push(self, packet: Packet) -> Packet | None:
        data = packet.data
        if not isinstance(data, dict):
            raise ValueError("expected LiDAR metadata")
        if "num_chunks" not in data:
            return packet
        frame = int(data.get("frame_seq", packet.seq))
        idx, count, stamp = (int(data[k]) for k in ("chunk_idx", "num_chunks", "timestamp_ns"))
        points = _f32(data["points"])
        arrays = tuple(_f32(data[k]) for k in ("lidar_pose", "base_pose"))
        max_chunks = (LIDAR_FRAME_POINTS + LIDAR_CHUNK_POINTS - 1) // LIDAR_CHUNK_POINTS
        if not (0 <= idx < count <= max_chunks and points.ndim == 2 and points.shape[1] == 3
                and len(points) <= LIDAR_CHUNK_POINTS
                and all(p.shape == (4,) and np.isfinite(p).all() for p in arrays)):
            raise ValueError("invalid LiDAR chunk")
        poses = tuple(tuple(p) for p in arrays)
        domain = data.get("clock_id")
        order = (stamp, frame)
        key = (domain, order)
        if self.completed is not None and domain == self.completed[0] and order <= self.completed[1]:
            return None
        now = packet.recv_time_ns
        self.pending = {k: entry for k, entry in self.pending.items() if now - entry[0] < 500_000_000}
        if key not in self.pending:
            if len(self.pending) >= 8:
                self.pending.pop(next(iter(self.pending)))
            self.pending[key] = (now, poses, [None] * count)
        _, expected_poses, chunks = self.pending[key]
        if len(chunks) != count or poses != expected_poses:
            raise ValueError("inconsistent LiDAR frame metadata")
        chunks[idx] = points
        if any(chunk is None for chunk in chunks):
            return None
        del self.pending[key]
        points = np.concatenate(chunks)
        if len(points) > LIDAR_FRAME_POINTS:
            raise ValueError("too many points in LiDAR frame")
        self.completed = key
        return Packet(packet.seq, packet.send_time_ns, now, dict(points=points, timestamp_ns=stamp, clock_id=domain,
                      lidar_pose=_f32(poses[0]), base_pose=_f32(poses[1])))


# ---------------------------------------------------------------- payload builders
def _f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def state_msg(q, dq, quat_wxyz, gyro, buttons: dict, sticks: dict, base_pose=None) -> dict:
    msg = {"q": _f32(q), "dq": _f32(dq), "quat_wxyz": _f32(quat_wxyz), "gyro": _f32(gyro),
           "linacc": np.zeros(3, np.float32),
           "buttons": {k: bool(buttons.get(k, False)) for k in BUTTONS},
           "sticks": {k: float(sticks.get(k, 0.0)) for k in STICKS},
           "state_receive_time_ns": now_ns()}
    if base_pose is not None:  # sim-only ground truth (x, y, z, yaw); real robots omit it
        msg["base_pose"] = _f32(base_pose)
    return msg


def cmd_msg(q_des, kp, kd, enable: int, state_receive_time_ns: int | None = None, qd_des=None, tau_ff=None) -> dict:
    msg = {"q_des": _f32(q_des), "qd_des": _f32(np.zeros_like(q_des) if qd_des is None else qd_des),
           "kp": _f32(kp), "kd": _f32(kd), "enable": int(enable)}
    if state_receive_time_ns is not None:
        msg["state_receive_time_ns"] = int(state_receive_time_ns)
    if tau_ff is not None:
        msg["tau_ff"] = _f32(tau_ff)
    return msg


def map_msg(neural_map, map_pose, timestamp_ns: int | None = None, *, clock_id=CLOCK_ID,
            acquisition_age_ns: int | None = None) -> dict:
    msg = {"neural_map": _f32(neural_map), "map_pose": _f32(map_pose),
           "timestamp_ns": now_ns() if timestamp_ns is None else int(timestamp_ns),
           "clock_id": clock_id, "sender_clock_id": CLOCK_ID}
    if acquisition_age_ns is not None:
        msg["acquisition_age_ns"] = int(acquisition_age_ns)
    return msg


def goal_msg(dx: float, dy: float, dyaw: float, active: bool = True) -> dict:
    return {"dx": float(dx), "dy": float(dy), "dyaw": float(dyaw), "active": bool(active)}


def lidar_msg(em, lidar_pose, base_pose, timestamp_ns: int | None = None) -> dict:
    """201x101 elevation grid as float16 (81 kB f32 would exceed one UDP datagram)."""
    return {"em": np.asarray(em, dtype=np.float16), "lidar_pose": _f32(lidar_pose),
            "base_pose": _f32(base_pose), "timestamp_ns": now_ns() if timestamp_ns is None else int(timestamp_ns),
            "clock_id": CLOCK_ID}


# ---------------------------------------------------------------- endpoints
class RobotLow:
    """Low-level side (sim2sim.py or the C++ bridge): publishes state, receives commands."""

    def __init__(self, high_host="127.0.0.1", state_port=STATE_PORT, cmd_port=CMD_PORT, on_cmd=None):
        self.state = Sender(high_host, state_port)
        self.cmd = Receiver("0.0.0.0", cmd_port, on_packet=on_cmd)

    def send_state(self, **kw) -> int:
        return self.state.send(state_msg(**kw))

    def close(self) -> None:
        self.cmd.close()
        self.state.close()


class RobotHigh:
    """High-level side (runtime.py): receives state/map/goal, sends commands."""

    def __init__(self, low_host="127.0.0.1", state_port=STATE_PORT, cmd_port=CMD_PORT,
                 map_port: int | None = MAP_PORT, goal_port: int | None = GOAL_PORT):
        self.stop_latched = threading.Event()
        self.state = Receiver("0.0.0.0", state_port, on_packet=self._observe_stop, keep_all=True)
        self.cmd = Sender(low_host, cmd_port)
        self.map = Receiver("0.0.0.0", map_port) if map_port else None
        self.goal = Receiver("0.0.0.0", goal_port) if goal_port else None

    def _observe_stop(self, packet: Packet) -> None:
        buttons = packet.data.get("buttons") if isinstance(packet.data, dict) else None
        if isinstance(buttons, dict) and buttons.get("stop") is True:
            self.stop_latched.set()

    def send_cmd(self, **kw) -> int:
        return self.cmd.send(cmd_msg(**kw))

    def close(self) -> None:
        for r in (self.state, self.map, self.goal):
            if r is not None:
                r.close()
        self.cmd.close()
