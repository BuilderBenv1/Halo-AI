r"""
Halo Infinite behaviour-cloning recorder (controller).

Captures screen frames, XInput state at 250 Hz, and KBM for menus.
Passive only: no injection, no hooks, no process contact.

  python recorder.py --out D:\halo_data --fps 60

Disarming runs convert.py and sampler.py for the session automatically, and
the samples land in <out>\_dataset. The session keeps running for the next
match; the next disarm adds to the same session file.

Every frame writes a K_FRAME record carrying its real timestamp. The video
is encoded at a fixed rate, so it plays fast when capture is slow; the log
is what maps video frame N to real time. Never align on the container.

--capture crops the captured region before it reaches the encoder, which is
the difference between ~12 fps and ~80 fps at 4K. "1080" keeps the centre
quarter of the screen and loses the HUD edges; "full" keeps everything.

Hotkeys, whichever mode the F-row is in:
  F8 or Volume Up      arm / disarm
  F7 or Volume Down    match marker
  F9, F10 or Next      quit

F8 and F7 are chosen so the media-mode codes (Volume Up, Volume Down) fall on
the same action as the function-mode codes.
"""
import argparse, ctypes, json, os, re, shutil, struct, subprocess, sys, threading, time
from ctypes import wintypes
from datetime import datetime, timezone

import dxcam

CAPTURE = "1080"

user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32

WM_INPUT, WM_DESTROY = 0x00FF, 0x0002
RIDEV_INPUTSINK = 0x000100
RID_INPUT = 0x10000003
RIM_TYPEMOUSE, RIM_TYPEKEYBOARD = 0, 1
RI_KEY_BREAK = 0x01
ERROR_DEVICE_NOT_CONNECTED = 1167
ERROR_CLASS_ALREADY_EXISTS = 1410

HERE = os.path.dirname(os.path.abspath(__file__))

REC = struct.Struct("<QBiiHH")          # t_ns, kind, a, b, c, d
PAD = struct.Struct("<QBHHhhhhBB")      # t_ns, kind, packet, buttons, lx, ly, rx, ry, lt, rt

K_MARK, K_MOUSE, K_KEY, K_FG, K_STATE = 0, 1, 2, 3, 4
K_PAD, K_PADSTATE, K_FRAME = 5, 6, 7

ARM_KEYS = {0x77: "F8", 0xAF: "vol+"}
MARK_KEYS = {0x76: "F7", 0xAE: "vol-"}
QUIT_KEYS = {0x78: "F9", 0x79: "F10", 0xB0: "next"}

HALO = "halo infinite"
AUTO_DISARM_S = 90
FRAME_RE = re.compile(r"^frame=(\d+)$", re.M)

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT,
                             wintypes.WPARAM, wintypes.LPARAM)


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR)]


class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [("dwType", wintypes.DWORD), ("dwSize", wintypes.DWORD),
                ("hDevice", wintypes.HANDLE), ("wParam", wintypes.WPARAM)]

class RAWMOUSE(ctypes.Structure):
    _fields_ = [("usFlags", wintypes.USHORT), ("ulButtons", wintypes.ULONG),
                ("ulRawButtons", wintypes.ULONG), ("lLastX", ctypes.c_long),
                ("lLastY", ctypes.c_long), ("ulExtraInformation", wintypes.ULONG)]

class RAWKEYBOARD(ctypes.Structure):
    _fields_ = [("MakeCode", wintypes.USHORT), ("Flags", wintypes.USHORT),
                ("Reserved", wintypes.USHORT), ("VKey", wintypes.USHORT),
                ("Message", wintypes.UINT), ("ExtraInformation", wintypes.ULONG)]

class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", wintypes.USHORT), ("usUsage", wintypes.USHORT),
                ("dwFlags", wintypes.DWORD), ("hwndTarget", wintypes.HWND)]

class XINPUT_GAMEPAD(ctypes.Structure):
    _fields_ = [("wButtons", wintypes.WORD), ("bLeftTrigger", wintypes.BYTE),
                ("bRightTrigger", wintypes.BYTE), ("sThumbLX", ctypes.c_short),
                ("sThumbLY", ctypes.c_short), ("sThumbRX", ctypes.c_short),
                ("sThumbRY", ctypes.c_short)]

class XINPUT_STATE(ctypes.Structure):
    _fields_ = [("dwPacketNumber", wintypes.DWORD), ("Gamepad", XINPUT_GAMEPAD)]


HDR = ctypes.sizeof(RAWINPUTHEADER)
RAW_MAX = HDR + max(ctypes.sizeof(RAWMOUSE), ctypes.sizeof(RAWKEYBOARD))


kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
kernel32.GetCurrentProcess.restype = wintypes.HANDLE
kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.SetPriorityClass.restype = wintypes.BOOL

user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
user32.RegisterClassW.restype = wintypes.WORD
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
user32.CreateWindowExW.restype = wintypes.HWND
user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT,
                                  wintypes.WPARAM, wintypes.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND,
                               wintypes.UINT, wintypes.UINT]
user32.GetMessageW.restype = wintypes.BOOL
user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.DispatchMessageW.restype = LRESULT
user32.PostQuitMessage.argtypes = [ctypes.c_int]
user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(RAWINPUTDEVICE),
                                           wintypes.UINT, wintypes.UINT]
user32.RegisterRawInputDevices.restype = wintypes.BOOL
user32.GetRawInputData.argtypes = [wintypes.HANDLE, wintypes.UINT, ctypes.c_void_p,
                                   ctypes.POINTER(wintypes.UINT), wintypes.UINT]
user32.GetRawInputData.restype = wintypes.UINT
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]


def load_xinput():
    for name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
        try:
            d = ctypes.WinDLL(name)
        except OSError:
            continue
        d.XInputGetState.argtypes = [wintypes.DWORD, ctypes.POINTER(XINPUT_STATE)]
        d.XInputGetState.restype = wintypes.DWORD
        return d
    return None


def foreground_title():
    h = user32.GetForegroundWindow()
    n = user32.GetWindowTextLengthW(h)
    if not n:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(h, buf, n + 1)
    return buf.value


class Recorder:
    def __init__(self, out_root, fps, pad_hz, out_h, engine, debug_keys=False):
        self.fps = fps
        self.pad_hz = pad_hz
        self.engine = engine
        self.debug_keys = debug_keys
        self.out_root = out_root
        self.dataset = os.path.join(out_root, "_dataset")
        os.makedirs(self.dataset, exist_ok=True)
        self.dir = os.path.join(out_root, datetime.now().strftime("%Y-%m-%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=False)
        self.bin_path = os.path.join(self.dir, "inputs.bin")
        self.pad_path = os.path.join(self.dir, "pad.bin")
        self.mp4_path = os.path.join(self.dir, "frames.mp4")
        self.meta_path = os.path.join(self.dir, "meta.json")
        self.progress_path = os.path.join(self.dir, "ffmpeg_progress.txt")

        self.w, self.h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)

        self.region = None
        self.cap_w, self.cap_h = self.w, self.h
        if CAPTURE != "full":
            ch = 1080 if CAPTURE == "1080" else 1440
            cw = ch * 16 // 9
            if cw <= self.w and ch <= self.h:
                x, y = (self.w - cw) // 2, (self.h - ch) // 2
                self.region = (x, y, x + cw, y + ch)
                self.cap_w, self.cap_h = cw, ch
            else:
                print(f"  ! {cw}x{ch} region does not fit {self.w}x{self.h}; "
                      f"capturing full")

        self.t0 = time.perf_counter_ns()
        self.t0_wall = time.time_ns()
        self.lock = threading.Lock()
        self.f = open(self.bin_path, "wb", buffering=1 << 20)
        self.pf = open(self.pad_path, "wb", buffering=1 << 20)

        self.xinput = load_xinput()
        self.pad_index = None
        self.state = XINPUT_STATE()
        self._proc = WNDPROC(self._wndproc)
        self.raw_errors = 0
        self.pad_errors = 0
        self.process_lock = threading.Lock()
        self.keys_down = set()

        self.armed = False
        self.running = True
        self.foreground = False
        self.frames = 0
        self.frame_index = 0
        self.records = 0
        self.pad_records = 0
        self.markers = 0
        self.last_fg_change = time.monotonic()
        self.last_fg_title = ""

        self.out_w = int(round(out_h * self.w / self.h / 2)) * 2
        self.out_h = out_h
        self.ff = None
        self.chain = "?"
        self.start_ffmpeg()

        self.meta = {
            "started": datetime.now(timezone.utc).isoformat(),
            "started_epoch_ns": self.t0_wall,
            "ended_epoch_ns": None,
            "fps": fps, "pad_hz": pad_hz, "engine": engine,
            "chain": self.chain, "fragmented": True,
            "timing": "frame-index via K_FRAME log, video is CFR",
            "width": self.w, "height": self.h,
            "capture": CAPTURE, "capture_region": self.region,
            "cap_width": self.cap_w, "cap_height": self.cap_h,
            "out_width": self.out_w, "out_height": self.out_h,
            "modality": "xinput + kbm",
            "match_id": None, "map": None, "mode": None, "result": None,
            "note": "raw XInput; no deadzone applied; trim on K_FG/K_STATE",
        }
        self.write_meta()

    def _chains(self):
        w, h = self.out_w, self.out_h
        frag = ["-movflags", "+frag_keyframe+empty_moov"]
        if self.engine == "ddagrab":
            scale = f"scale={w}:{h}:flags=fast_bilinear,format=yuv420p"
            base = ["ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", f"ddagrab=0:framerate={self.fps}"]
            prog = ["-progress", self.progress_path, "-y", self.mp4_path]
            yield ("ddagrab+x264",
                   base + ["-vf", f"hwdownload,format=bgra,{scale}",
                           "-c:v", "libx264", "-preset", "ultrafast",
                           "-crf", "20", "-threads", "0"] + frag + prog)
            return
        if (self.cap_w, self.cap_h) == (w, h):
            vf = ["-vf", "format=yuv420p"]
        else:
            vf = ["-vf", f"scale={w}:{h}:flags=fast_bilinear,format=yuv420p"]
        base = ["ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgra",
                "-s", f"{self.cap_w}x{self.cap_h}", "-r", str(self.fps), "-i", "-"]
        yield ("dxcam+x264",
               base + vf + ["-c:v", "libx264", "-preset", "ultrafast",
                            "-crf", "20", "-threads", "0"] + frag
               + ["-y", self.mp4_path])

    def start_ffmpeg(self):
        for name, args in self._chains():
            try:
                os.remove(self.mp4_path)
            except OSError:
                pass
            p = subprocess.Popen(args, stdin=subprocess.PIPE)
            time.sleep(1.5)
            if p.poll() is None:
                self.ff, self.chain = p, name
                print(f"[chain {name}]")
                return
        sys.exit("no working capture chain")

    def write_meta(self):
        json.dump(self.meta, open(self.meta_path, "w"), indent=2)

    def _rec(self, kind, a=0, b=0, c=0, d=0):
        t = time.perf_counter_ns() - self.t0
        with self.lock:
            self.f.write(REC.pack(t, kind, a, b, c, d))
            self.records += 1

    def _padrec(self, packet, buttons, lx, ly, rx, ry, lt, rt):
        t = time.perf_counter_ns() - self.t0
        with self.lock:
            self.pf.write(PAD.pack(t, K_PAD, packet, buttons, lx, ly, rx, ry, lt, rt))
            self.pad_records += 1

    def _frame(self, arr):
        if arr is None:
            return
        self._rec(K_FRAME, self.frame_index)
        try:
            self.ff.stdin.write(arr.tobytes())
            self.frames += 1
            self.frame_index += 1
        except (BrokenPipeError, ValueError):
            self.running = False

    def on_raw(self, lparam):
        try:
            self._on_raw(lparam)
        except Exception as e:
            self.raw_errors += 1
            if self.raw_errors <= 5:
                print(f"raw input error: {e!r}", file=sys.stderr)

    def _on_raw(self, lparam):
        size = wintypes.UINT()
        user32.GetRawInputData(lparam, RID_INPUT, None, ctypes.byref(size), HDR)
        if not size.value:
            return
        buf = ctypes.create_string_buffer(max(size.value, RAW_MAX))
        if user32.GetRawInputData(lparam, RID_INPUT, buf, ctypes.byref(size),
                                  HDR) == 0xFFFFFFFF:
            return

        hdr = RAWINPUTHEADER.from_buffer_copy(buf)
        if hdr.dwType == RIM_TYPEMOUSE and size.value >= HDR + ctypes.sizeof(RAWMOUSE):
            m = RAWMOUSE.from_buffer_copy(buf, HDR)
            if not self.armed:
                return
            self._rec(K_MOUSE, m.lLastX, m.lLastY, m.ulButtons & 0xFFFF, 0)
            if m.ulButtons & 0x0400 or m.ulButtons & 0x0800:
                self._rec(K_MOUSE, 0, 0, 0xFF00, (m.ulButtons >> 16) & 0xFFFF)

        elif hdr.dwType == RIM_TYPEKEYBOARD and size.value >= HDR + ctypes.sizeof(RAWKEYBOARD):
            k = RAWKEYBOARD.from_buffer_copy(buf, HDR)
            vk = k.VKey
            if k.Flags & RI_KEY_BREAK:
                self.keys_down.discard(vk)
            else:
                repeat = vk in self.keys_down
                self.keys_down.add(vk)
                if self.debug_keys:
                    print(f"[key 0x{vk:02x}{' repeat' if repeat else ''}]")
                if repeat:
                    return
                if vk in ARM_KEYS or vk in MARK_KEYS or vk in QUIT_KEYS:
                    self.hotkey(vk)
                    return
            if not self.armed:
                return
            self._rec(K_KEY, 0, 0, vk, k.Flags)

    def hotkey(self, vk):
        if vk in ARM_KEYS:
            was = self.armed
            self.armed = not self.armed
            self._rec(K_STATE, 1 if self.armed else 0)
            print(f"[{'ARMED' if self.armed else 'disarmed'}] via {ARM_KEYS[vk]}")
            if was and not self.armed:
                threading.Thread(target=self.process, daemon=True).start()
        elif vk in MARK_KEYS and self.armed:
            self.markers += 1
            self._rec(K_MARK, self.markers)
            print(f"[marker {self.markers}] via {MARK_KEYS[vk]}")
        elif vk in QUIT_KEYS:
            self.running = False

    def process(self):
        """Convert and sample what was just captured. Runs off the hot path."""
        with self.process_lock:
            if not self.frames:
                print("[pipeline] nothing captured, skipping")
                return
            try:
                with self.lock:
                    self.f.flush()
                    self.pf.flush()
            except ValueError:
                pass
            for script, args in (
                    ("convert.py", [self.bin_path]),
                    ("sampler.py", [self.dir, "--hz", "10", "--dataset", self.dataset])):
                print(f"[pipeline] {script}")
                r = subprocess.run([sys.executable, os.path.join(HERE, script), *args],
                                   capture_output=True, text=True)
                for line in (r.stdout + r.stderr).strip().splitlines()[:14]:
                    print(f"[pipeline] {line}")
                if r.returncode:
                    print(f"[pipeline] {script} failed with exit code {r.returncode}; "
                          "stopping this pass")
                    break

    def pad_loop(self):
        if self.xinput is None:
            print("no xinput dll found — controller logging disabled", file=sys.stderr)
            return
        interval = 1.0 / self.pad_hz
        nxt = time.perf_counter()
        while self.running:
            try:
                nxt = self._pad_tick(nxt, interval)
            except Exception as e:
                self.pad_errors += 1
                if self.pad_errors <= 5:
                    print(f"pad poll error: {e!r}", file=sys.stderr)
                time.sleep(0.05)

    def _pad_tick(self, nxt, interval):
        idx = self.pad_index
        if idx is None:
            for i in range(4):
                if self.xinput.XInputGetState(i, ctypes.byref(self.state)) == 0:
                    self.pad_index = idx = i
                    self._rec(K_PADSTATE, 1, i)
                    print(f"[pad {i} connected]")
                    break
            if idx is None:
                time.sleep(0.5)
                return time.perf_counter()

        if self.xinput.XInputGetState(idx, ctypes.byref(self.state)) == ERROR_DEVICE_NOT_CONNECTED:
            self._rec(K_PADSTATE, 0, idx)
            print("[pad disconnected]")
            self.pad_index = None
            return nxt

        if self.armed and self.foreground:
            g = self.state.Gamepad
            self._padrec(self.state.dwPacketNumber & 0xFFFF, g.wButtons,
                         g.sThumbLX, g.sThumbLY, g.sThumbRX, g.sThumbRY,
                         g.bLeftTrigger, g.bRightTrigger)

        nxt += interval
        sleep = nxt - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
        else:
            nxt = time.perf_counter()
        return nxt

    def progress_loop(self):
        while self.running:
            time.sleep(0.5)
            try:
                txt = open(self.progress_path).read()
            except OSError:
                continue
            hits = FRAME_RE.findall(txt)
            if hits:
                self.frames = int(hits[-1])

    def input_loop(self):
        hinst = kernel32.GetModuleHandleW(None)
        if not hinst:
            print("GetModuleHandleW failed", file=sys.stderr)
            self.running = False
            return
        wc = WNDCLASSW()
        wc.lpfnWndProc = self._proc
        wc.hInstance = hinst
        wc.lpszClassName = "HaloRecorder"
        if not user32.RegisterClassW(ctypes.byref(wc)):
            if ctypes.get_last_error() != ERROR_CLASS_ALREADY_EXISTS:
                print("RegisterClassW failed", file=sys.stderr)
            else:
                print("[class already registered, reusing]")
        hwnd = user32.CreateWindowExW(0, "HaloRecorder", "recorder", 0,
                                      0, 0, 0, 0, None, None, hinst, None)
        if not hwnd:
            print("CreateWindowExW failed", file=sys.stderr)
            self.running = False
            return
        devs = (RAWINPUTDEVICE * 2)(
            RAWINPUTDEVICE(1, 1, RIDEV_INPUTSINK, hwnd),
            RAWINPUTDEVICE(1, 6, RIDEV_INPUTSINK, hwnd))
        if not user32.RegisterRawInputDevices(devs, 2, ctypes.sizeof(RAWINPUTDEVICE)):
            print("RegisterRawInputDevices failed", file=sys.stderr)
            self.running = False
            return
        print("[raw input registered]")
        msg = wintypes.MSG()
        while self.running and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def _wndproc(self, hwnd, msg, wp, lp):
        if msg == WM_INPUT:
            self.on_raw(lp)
            return 0
        if msg == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(hwnd, msg, wp, lp)

    def _foreground_tick(self, now):
        title = foreground_title().lower()
        if title != self.last_fg_title:
            self.last_fg_title = title
            fg = HALO in title
            if fg != self.foreground:
                self.foreground = fg
                self.last_fg_change = now
                self._rec(K_FG, 1 if fg else 0)
        if (self.armed and not self.foreground
                and now - self.last_fg_change > AUTO_DISARM_S):
            self.armed = False
            self._rec(K_STATE, 0)
            print("[auto-disarmed: Halo not focused]")
            threading.Thread(target=self.process, daemon=True).start()

    def capture_loop(self):
        if self.engine == "ddagrab":
            while self.running:
                self._foreground_tick(time.monotonic())
                time.sleep(0.02)
            return

        cam = dxcam.create(output_idx=0, output_color="BGRA")
        cam.start(region=self.region, target_fps=self.fps, video_mode=True)
        interval = 1.0 / self.fps
        nxt = time.monotonic()
        try:
            while self.running:
                frame = cam.get_latest_frame()
                now = time.monotonic()
                self._foreground_tick(now)
                if self.armed and self.foreground:
                    self._frame(frame)
                nxt += interval
                sleep = nxt - time.monotonic()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    nxt = time.monotonic()
        finally:
            cam.stop()

    def heartbeat(self):
        last_frames, last_t = 0, time.monotonic()
        while self.running:
            time.sleep(10)
            now = time.monotonic()
            dt = now - last_t
            delta = self.frames - last_frames
            fps = delta / dt if dt else 0.0
            last_frames, last_t = self.frames, now
            mb = os.path.getsize(self.mp4_path) / 1e6 if os.path.exists(self.mp4_path) else 0
            pad = self.pad_index if self.pad_index is not None else "-"
            fg = "halo" if self.foreground else "off"
            print(f"{'ARM' if self.armed else '---'} pad={pad} fg={fg} fps={fps:.1f} "
                  f"frames={self.frames} padrecs={self.pad_records} "
                  f"markers={self.markers} {mb:.0f}MB")
            if self.armed and delta == 0:
                print("  ! armed but nothing arriving — is Halo focused "
                      "and on screen?")

    def close(self):
        self._rec(K_STATE, 0)
        self.f.close()
        self.pf.close()
        if self.engine == "ddagrab":
            try:
                self.ff.stdin.write(b"q")
                self.ff.stdin.flush()
            except Exception:
                pass
        else:
            try:
                self.ff.stdin.close()
            except Exception:
                pass
        try:
            self.ff.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.ff.kill()
        self.meta["ended_epoch_ns"] = time.time_ns()
        self.write_meta()
        print(f"\nwrote {self.dir}")
        self.process()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\halo_data")
    ap.add_argument("--fps", type=int, default=60, choices=[30, 60])
    ap.add_argument("--pad-hz", type=int, default=250)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--engine", choices=["dxcam", "ddagrab"], default="dxcam")
    ap.add_argument("--capture", choices=["full", "1080", "1440"], default="1080")
    ap.add_argument("--debug-keys", action="store_true")
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not on PATH")
    if a.engine == "ddagrab":
        sys.exit("ddagrab cannot currently log per-frame capture times; "
                 "use --engine dxcam so frames and controller samples stay aligned")

    global CAPTURE
    CAPTURE = a.capture

    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x80)
    r = Recorder(a.out, a.fps, a.pad_hz, a.height, a.engine, a.debug_keys)
    ctypes.windll.winmm.timeBeginPeriod(1)

    threading.Thread(target=r.input_loop, daemon=True).start()
    threading.Thread(target=r.pad_loop, daemon=True).start()
    threading.Thread(target=r.heartbeat, daemon=True).start()
    if a.engine == "ddagrab":
        threading.Thread(target=r.progress_loop, daemon=True).start()

    print(f"recording to {r.dir} @ {r.fps}fps capture {r.cap_w}x{r.cap_h} -> "
          f"{a.height}p, pad @ {r.pad_hz}Hz, engine={a.engine}")
    print("F8/vol+ arm   F7/vol- mark   F9/next quit")
    try:
        r.capture_loop()
    except KeyboardInterrupt:
        pass
    finally:
        r.running = False
        ctypes.windll.winmm.timeEndPeriod(1)
        r.close()


if __name__ == "__main__":
    main()