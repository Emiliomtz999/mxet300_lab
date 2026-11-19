"""SICK TiM561 CoLa-A reader with scan age and bounded shutdown.

Public API: connect(), run(), get(num_points=108), kill(thread=None).
get_snapshot() additionally supplies receive time, sequence and reader errors.
Distances are metres; angles are degrees about the sensor's forward axis.
"""
import math
import socket
import struct
import threading
import time

import numpy as np

SENSOR_IP = "192.168.6.235"  # Preserved from your original file.
STALE_S = 0.5


def datagrams_from_socket(sock, stop_event=None):
    """Frame TCP bytes; keep partial telegrams across socket timeouts."""
    buffer = bytearray()
    while stop_event is None or not stop_event.is_set():
        try:
            chunk = sock.recv(8192)
        except socket.timeout:
            continue
        if not chunk:
            raise ConnectionError("LiDAR closed the TCP connection")
        buffer.extend(chunk)
        while True:
            start = buffer.find(b"\x02")
            if start < 0:
                buffer.clear()
                break
            del buffer[:start]
            end = buffer.find(b"\x03", 1)
            if end < 0:
                break
            telegram = bytes(buffer[1:end])
            del buffer[:end + 1]
            yield telegram
        if len(buffer) > 131072:
            raise ValueError("Oversized/unterminated LiDAR telegram")


def parse_number(value):
    return int(value, 10 if value[:1] in (b"+", b"-") else 16)


def _float32(value):
    return struct.unpack(">f", int(value, 16).to_bytes(4, "big"))[0]


def decode_datagram(datagram):
    """Decode DIST1; acknowledgments return None, malformed scans raise."""
    items = datagram.split()
    if items[:2] not in ([b"sSN", b"LMDscandata"],
                        [b"sRA", b"LMDscandata"]):
        return None
    try:
        if parse_number(items[5]) or parse_number(items[6]):
            raise ValueError("LiDAR reports nonzero device status")
        channel = items.index(b"DIST1")
        scale = _float32(items[channel + 1])
        offset = _float32(items[channel + 2])
        start = parse_number(items[channel + 3])
        if start >= 0x80000000:
            start -= 0x100000000
        step = parse_number(items[channel + 4]) / 10000.0
        count = parse_number(items[channel + 5])
        values = items[channel + 6:channel + 6 + count]
        if (count < 2 or len(values) != count or not 0 < step <= 5
                or not math.isfinite(scale) or scale <= 0
                or not math.isfinite(offset)):
            raise ValueError("Invalid DIST1 count, scale or angular step")
        raw = np.array([parse_number(x) for x in values], dtype=float)
        if np.any((raw < 0) | (raw > 65535)):
            raise ValueError("Invalid 16-bit range value")
        distances = (raw * scale + offset) / 1000.0
        # Preserve the original special-code filter. Do not discard real
        # obstacles merely because they are closer than 0.15 m.
        distances[(raw <= 16) | (distances <= 0)] = np.inf
        return {
            "Data": distances,
            "StartingAngle": start / 10000.0,
            "AngularStepWidth": step,
            "NumberOfData": count,
            "ScanCounter": parse_number(items[8]),
            "TimeSinceStartup": parse_number(items[9]),
        }
    except (IndexError, ValueError, OverflowError, struct.error) as exc:
        raise ValueError("Cannot decode LMDscandata: " + str(exc)) from exc


class Lidar:
    def __init__(self, IP=SENSOR_IP, port=2112, front_angle_deg=90.0):
        self.IP, self.port = IP, port
        # CoLa angles use 90 degrees for sensor-forward; subtract it to
        # preserve the original approximately -135..+135 degree convention.
        self.front_angle_deg = float(front_angle_deg)
        self.lidar = None
        self.ds = None
        self.angles = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._received_at = None
        self._scan_key = None
        self._sequence = 0
        self._error = None

    def connect(self):
        if self.lidar is not None:
            raise RuntimeError("LiDAR already connected; close it first")
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Previous LiDAR reader has not stopped")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(5.0)
            sock.connect((self.IP, self.port))
            sock.settimeout(0.2)
            sock.sendall(b"\x02sEN LMDscandata 1\x03")
        except BaseException:
            sock.close()
            raise
        self.lidar = sock
        self._stop.clear()
        with self._lock:
            self.ds = self.angles = None
            self._received_at = self._scan_key = None
            self._sequence = 0
            self._error = None

    def _publish(self, decoded):
        # Identical distances are normal while stationary. Track the sensor's
        # scan identity and receive time, not changes in the scene.
        key = (decoded["ScanCounter"], decoded["TimeSinceStartup"])
        with self._lock:
            if key == self._scan_key:
                return
            self.ds = np.asarray(decoded["Data"], dtype=float).copy()
            self.angles = (decoded["StartingAngle"]
                           + np.arange(len(self.ds)) * decoded["AngularStepWidth"]
                           - self.front_angle_deg)
            self._scan_key = key
            self._received_at = time.monotonic()
            self._sequence += 1
            self._error = None

    def _reader(self):
        try:
            for telegram in datagrams_from_socket(self.lidar, self._stop):
                if self._stop.is_set():
                    break
                decoded = decode_datagram(telegram)
                if decoded is not None:
                    self._publish(decoded)
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"
                    self.ds = None

    def run(self):
        if self.lidar is None:
            raise RuntimeError("Call connect() before run()")
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("LiDAR reader already running")
        self._thread = threading.Thread(target=self._reader,
                                        name="lidar-reader", daemon=True)
        self._thread.start()
        return self._thread

    def get_snapshot(self, num_points=None, max_age=STALE_S):
        with self._lock:
            age = (float("inf") if self._received_at is None else
                   time.monotonic() - self._received_at)
            result = {"scan": None, "age": age, "sequence": self._sequence,
                      "error": self._error}
            if self.ds is None or self._stop.is_set() or age > max_age or self._error:
                return result
            distances, angles = self.ds.copy(), self.angles.copy()
        if num_points is None:
            result["scan"] = np.column_stack((distances, angles))
        else:
            n = int(num_points)
            if n < 1:
                raise ValueError("num_points must be positive")
            groups = np.array_split(np.arange(len(distances)), min(n, len(distances)))
            indices = [g[np.argmin(distances[g])] for g in groups]
            result["scan"] = np.column_stack((distances[indices], angles[indices]))
        return result

    def get(self, num_points=108):
        return self.get_snapshot(num_points)["scan"]

    def kill(self, processor=None):
        """Unblock recv before joining. Safe after partial initialization."""
        self._stop.set()
        sock, self.lidar = self.lidar, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            finally:
                sock.close()
        thread = processor if processor is not None else self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
            if thread.is_alive():
                raise RuntimeError("LiDAR reader did not stop within 1 second")


if __name__ == "__main__":
    sensor = Lidar()
    try:
        sensor.connect()
        sensor.run()
        while True:
            snapshot = sensor.get_snapshot(12)
            print(snapshot, flush=True)
            if snapshot["error"]:
                raise RuntimeError(snapshot["error"])
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        sensor.kill()
