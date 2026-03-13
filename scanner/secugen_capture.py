"""
SecuGen Hamster Pro 20 — Fingerprint Capture Module
=====================================================
Provides a clean interface to capture fingerprint images from
the SecuGen Hamster Pro 20 (FDU05) USB scanner.

Tries `pysgfplib` first; falls back to ctypes DLL loading if
the pip package is unavailable.
"""

import os
import ctypes
import numpy as np
from PIL import Image


# -------------------------------------------------------------------
# SecuGen device constants (from sgfplib.h)
# -------------------------------------------------------------------
SG_DEV_FDU03  = 0x04          # Hamster Plus
SG_DEV_FDU04  = 0x05          # Hamster IV
SG_DEV_FDU05  = 0x06          # HU20 — Hamster Pro 20 ✅
SG_DEV_FDU06  = 0x07          # UPx
SG_DEV_FDU07  = 0x08          # U10
SG_DEV_FDU08  = 0x0A          # U20A
SG_DEV_FDU08A = 0x11          # U20-AP
SG_DEV_AUTO   = 0xFF          # Auto-detect device

# Default SDK install paths (Windows) + project-local path
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DLL_PATHS = [
    os.path.join(_SCRIPT_DIR, "sgfplib.dll"),                   # project-local (scanner/ folder)
    r"C:\Program Files\SecuGen\FDx SDK Pro for Windows\bin\sgfplib.dll",
    r"C:\Program Files (x86)\SecuGen\FDx SDK Pro for Windows\bin\sgfplib.dll",
    r"C:\Program Files\SecuGen\FDx SDK Pro for Windows\Bin\sgfplib.dll",
    r"C:\Program Files (x86)\SecuGen\FDx SDK Pro for Windows\Bin\sgfplib.dll",
]


class ScannerError(Exception):
    """Raised when the scanner is not available or capture fails."""
    pass


class SecuGenScanner:
    """
    High-level wrapper around the SecuGen Python SDK / DLL.

    Usage
    -----
    >>> scanner = SecuGenScanner()
    >>> scanner.initialize()
    >>> img = scanner.capture()          # returns PIL Image (grayscale)
    >>> img.save("fingerprint.png")
    >>> scanner.close()
    """

    def __init__(self, dll_path: str | None = None):
        self._lib = None              # pysgfplib or ctypes handle
        self._use_pysgfplib = False
        self._initialized = False
        self._device_open = False
        self._image_width = 0
        self._image_height = 0
        self._dll_path = dll_path

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def initialize(self):
        """Detect the SDK, open the device, and get image dimensions."""
        if self._initialized:
            return

        # --- Try pysgfplib first ---
        try:
            from pysgfplib import SGFPLib
            self._lib = SGFPLib()
            self._lib.Create()
            self._lib.Init(SG_DEV_FDU05)
            self._lib.OpenDevice(0)
            info = self._lib.GetDeviceInfo()
            self._image_width = info.ImageWidth
            self._image_height = info.ImageHeight
            self._use_pysgfplib = True
            self._initialized = True
            self._device_open = True
            return
        except (ImportError, Exception):
            pass   # fall through to DLL approach

        # --- Fallback: load sgfplib.dll via ctypes ---
        dll = self._find_dll()
        if dll is None:
            raise ScannerError(
                "SecuGen SDK not found.\n"
                "1) Install 'pysgfplib':  pip install pysgfplib\n"
                "2) Or install the SecuGen FDx SDK Pro for Windows from\n"
                "   https://secugen.com/downloads/  and re-run this script."
            )

        try:
            self._lib = ctypes.WinDLL(dll)
            # Create instance
            hdevice = ctypes.c_void_p()
            self._lib.SGFPM_Create(ctypes.byref(hdevice))
            self._handle = hdevice

            # Init device
            rc = self._lib.SGFPM_Init(hdevice, ctypes.c_int(SG_DEV_FDU05))
            if rc != 0:
                raise ScannerError(f"SGFPM_Init failed (code {rc}). Is the scanner plugged in?")

            # Open device
            rc = self._lib.SGFPM_OpenDevice(hdevice, ctypes.c_int(0))
            if rc != 0:
                raise ScannerError(f"SGFPM_OpenDevice failed (code {rc}). Check USB connection.")

            # Get image dimensions
            class SGDeviceInfoParam(ctypes.Structure):
                _fields_ = [
                    ("DeviceID",    ctypes.c_ulong),
                    ("DeviceSN",    ctypes.c_char * 16),
                    ("ComPort",     ctypes.c_ulong),
                    ("ComSpeed",    ctypes.c_ulong),
                    ("ImageWidth",  ctypes.c_ulong),
                    ("ImageHeight", ctypes.c_ulong),
                    ("Contrast",    ctypes.c_ulong),
                    ("Brightness",  ctypes.c_ulong),
                    ("Gain",        ctypes.c_ulong),
                    ("ImageDPI",    ctypes.c_ulong),
                    ("FWVersion",   ctypes.c_ulong),
                ]

            info = SGDeviceInfoParam()
            rc = self._lib.SGFPM_GetDeviceInfo(hdevice, ctypes.byref(info))
            if rc != 0:
                raise ScannerError(f"SGFPM_GetDeviceInfo failed (code {rc}).")

            self._image_width = info.ImageWidth
            self._image_height = info.ImageHeight
            self._use_pysgfplib = False
            self._initialized = True
            self._device_open = True

        except OSError as e:
            raise ScannerError(f"Failed to load SecuGen DLL: {e}")

    def capture(self) -> Image.Image:
        """
        Capture a single fingerprint image.

        Returns
        -------
        PIL.Image.Image  — grayscale fingerprint image
        """
        if not self._initialized:
            raise ScannerError("Scanner not initialized. Call initialize() first.")

        if self._use_pysgfplib:
            buf = self._lib.GetImage()
            arr = np.frombuffer(buf, dtype=np.uint8)
            arr = arr.reshape((self._image_height, self._image_width))
        else:
            buf_size = self._image_width * self._image_height
            buf = (ctypes.c_ubyte * buf_size)()
            rc = self._lib.SGFPM_GetImage(self._handle, buf)
            if rc != 0:
                raise ScannerError(
                    f"Capture failed (code {rc}). Ensure finger is placed on the sensor."
                )
            arr = np.ctypeslib.as_array(buf).reshape(
                (self._image_height, self._image_width)
            )

        return Image.fromarray(arr, mode="L")

    def capture_to_file(self, path: str) -> str:
        """Capture and save to disk. Returns the saved path."""
        img = self.capture()
        img.save(path)
        return path

    def close(self):
        """Release the device."""
        if not self._device_open:
            return
        try:
            if self._use_pysgfplib:
                self._lib.CloseDevice()
            else:
                self._lib.SGFPM_CloseDevice(self._handle)
        except Exception:
            pass
        self._device_open = False
        self._initialized = False

    @property
    def image_size(self) -> tuple[int, int]:
        """Return (width, height) of the capture sensor."""
        return (self._image_width, self._image_height)

    @property
    def is_ready(self) -> bool:
        return self._initialized and self._device_open

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _find_dll(self) -> str | None:
        """Locate sgfplib.dll on the system."""
        if self._dll_path and os.path.isfile(self._dll_path):
            return self._dll_path

        for p in _DEFAULT_DLL_PATHS:
            if os.path.isfile(p):
                return p

        # Check PATH / current dir
        for d in os.environ.get("PATH", "").split(os.pathsep):
            candidate = os.path.join(d, "sgfplib.dll")
            if os.path.isfile(candidate):
                return candidate

        return None

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()
