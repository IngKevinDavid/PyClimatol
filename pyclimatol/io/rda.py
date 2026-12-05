"""
pyclimatol/io/rda.py - Pure-Python/NumPy reader & writer for native R .rda (RDX3/RDX2) files.

Provides 100% bidirectional compatibility with R climatol 4.5-0 (.rda files saved by R's save()
and loaded by R's load(), dahstat(), dahgrid(), datrestore(), and QCthresholds()) with zero
external dependencies beyond stdlib (gzip/bz2/lzma/struct) and NumPy/Pandas.
"""

from __future__ import annotations

import bz2
import gzip
import io
import lzma
import os
import pickle
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# R SEXP type codes (Rinternals.h / serialize.c)
_SYMSXP = 1
_LISTSXP = 2
_CHARSXP = 9
_LGLSXP = 10
_INTSXP = 13
_REALSXP = 14
_STRSXP = 16
_VECSXP = 19
_ALTREP_SXP = 238
_BASEENV_SXP = 241
_EMPTYENV_SXP = 242
_MISSINGARG_SXP = 251
_GLOBALENV_SXP = 253
_NILVALUE_SXP = 254
_REFSXP = 255

# R special NA constants
_NA_INT32 = -2147483648
_NA_REAL_U64 = 0x7FF00000000007A2  # R's exact NA_real_ IEEE-754 payload (big-endian)
_R_VERSION_ENC = (4 << 16) | (5 << 8) | 0  # 4.5.0
_R_MIN_VERSION = (3 << 16) | (5 << 8) | 0  # 3.5.0 (RDX3 minimum)
_CHAR_UTF8_FLAG = 1 << 15  # CE_UTF8 level bit in CHARSXP flags (8 << 12)
_EPOCH_DATE = pd.Timestamp("1970-01-01")


def _decompress_bytes(raw: bytes) -> bytes:
    """Auto-detect compression (gzip, bzip2, xz, or uncompressed) of an .rda file."""
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw)
    if raw[:3] == b"BZh":
        return bz2.decompress(raw)
    if raw[:6] == b"\xfd7zXZ\x00":
        return lzma.decompress(raw)
    return raw


class _RDXReader:
    """Minimal, fast vectorized RDX2/RDX3 binary deserializer."""

    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0
        self.refs: List[Any] = []

    def _u32(self) -> int:
        v = struct.unpack_from(">I", self.buf, self.pos)[0]
        self.pos += 4
        return v

    def _i32(self) -> int:
        v = struct.unpack_from(">i", self.buf, self.pos)[0]
        self.pos += 4
        return v

    def _read_len(self) -> int:
        n = self._i32()
        if n == -1:
            hi, lo = struct.unpack_from(">II", self.buf, self.pos)
            self.pos += 8
            return (hi << 32) | lo
        return n

    def read_all(self) -> Dict[str, Any]:
        magic = self.buf[:5]
        if magic not in (b"RDX2\n", b"RDX3\n"):
            raise ValueError(f"Unsupported .rda header magic: {magic!r} (expected RDX2/RDX3 binary XDR)")
        self.pos = 5
        fmt = self.buf[self.pos:self.pos + 2]
        if fmt != b"X\n":
            raise ValueError(f"Unsupported R serialization format: {fmt!r} (expected XDR 'X\\n')")
        self.pos += 2
        ver, _rver, _rmin = struct.unpack_from(">III", self.buf, self.pos)
        self.pos += 12
        if ver >= 3:
            elen = self._i32()
            self.pos += elen

        root = self._read_item()
        return self._pairlist_to_dict(root, convert=True)

    def _read_item(self) -> Any:
        flags = self._u32()
        stype = flags & 0xFF
        has_attr = bool(flags & (1 << 9))
        has_tag = bool(flags & (1 << 10))

        if stype == _NILVALUE_SXP:
            return None
        if stype in (_EMPTYENV_SXP, _BASEENV_SXP, _GLOBALENV_SXP, _MISSINGARG_SXP):
            return None
        if stype == _REFSXP:
            idx = flags >> 8
            if idx == 0:
                idx = self._i32()
            return self.refs[idx - 1]
        if stype == _SYMSXP:
            name = self._read_item()
            sym = ("SYM", name)
            self.refs.append(sym)
            return sym
        if stype == _CHARSXP:
            n = self._i32()
            if n == -1:
                return None  # NA_STRING
            raw_s = self.buf[self.pos:self.pos + n]
            self.pos += n
            # Check Latin-1 bit (1 << 14 = 4 << 12) vs UTF-8
            enc = "latin1" if (flags & (1 << 14)) and not (flags & (1 << 15)) else "utf-8"
            return raw_s.decode(enc, errors="replace")
        if stype == _LISTSXP:
            attrs = self._read_item() if has_attr else None
            tag = self._read_item() if has_tag else None
            car = self._read_item()
            cdr = self._read_item()
            return ("PAIRLIST", tag, car, cdr, attrs)
        if stype == _LGLSXP:
            n = self._read_len()
            arr = np.frombuffer(self.buf, dtype=">i4", count=n, offset=self.pos).astype(np.int32, copy=True)
            self.pos += 4 * n
            attrs = self._read_item() if has_attr else None
            return ("LGL", arr, attrs)
        if stype == _INTSXP:
            n = self._read_len()
            arr = np.frombuffer(self.buf, dtype=">i4", count=n, offset=self.pos).astype(np.int32, copy=True)
            self.pos += 4 * n
            attrs = self._read_item() if has_attr else None
            return ("INT", arr, attrs)
        if stype == _REALSXP:
            n = self._read_len()
            arr = np.frombuffer(self.buf, dtype=">f8", count=n, offset=self.pos).astype(np.float64, copy=True)
            self.pos += 8 * n
            attrs = self._read_item() if has_attr else None
            return ("REAL", arr, attrs)
        if stype == _STRSXP:
            n = self._read_len()
            arr = [self._read_item() for _ in range(n)]
            attrs = self._read_item() if has_attr else None
            return ("STR", arr, attrs)
        if stype == _VECSXP:
            n = self._read_len()
            arr = [self._read_item() for _ in range(n)]
            attrs = self._read_item() if has_attr else None
            return ("VEC", arr, attrs)
        if stype == _ALTREP_SXP:
            info = self._read_item()
            state = self._read_item()
            attrs = self._read_item()
            return self._decode_altrep(info, state, attrs)
        raise NotImplementedError(f"Unsupported R SEXP type {stype} at byte offset {self.pos}")

    def _decode_altrep(self, info: Any, state: Any, attrs: Any) -> Any:
        # Handle R's compact_intseq (e.g. 1:n) and generic deferred wrapper
        if isinstance(info, tuple) and info[0] == "PAIRLIST":
            cls_sym = info[2]
            cls_name = cls_sym[1] if isinstance(cls_sym, tuple) and cls_sym[0] == "SYM" else ""
            if cls_name == "compact_intseq" and isinstance(state, tuple) and state[0] == "REAL":
                n_val = int(state[1][0])
                start = int(state[1][1])
                step = int(state[1][2])
                arr = np.arange(start, start + n_val * step, step, dtype=np.int32)
                return ("INT", arr, attrs)
            if cls_name == "compact_realseq" and isinstance(state, tuple) and state[0] == "REAL":
                n_val = int(state[1][0])
                start = float(state[1][1])
                step = float(state[1][2])
                arr = start + np.arange(n_val, dtype=np.float64) * step
                return ("REAL", arr, attrs)
        return state

    def _pairlist_to_dict(self, pl: Any, convert: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        cur = pl
        while cur is not None:
            _, tag, car, cdr, _ = cur
            key = tag[1] if isinstance(tag, tuple) and tag[0] == "SYM" else str(tag)
            out[key] = self._convert_obj(car) if convert else car
            cur = cdr
        return out

    def _convert_obj(self, obj: Any) -> Any:
        if obj is None:
            return None
        if not isinstance(obj, tuple):
            return obj

        tname = obj[0]
        if tname == "SYM":
            return obj[1]
        if tname == "PAIRLIST":
            return self._pairlist_to_dict(obj, convert=True)

        val = obj[1]
        raw_attrs = obj[2] if len(obj) > 2 else None
        attrs = self._pairlist_to_dict(raw_attrs, convert=True) if raw_attrs is not None else {}

        r_class = attrs.get("class")
        if isinstance(r_class, str):
            r_classes = [r_class]
        elif isinstance(r_class, list):
            r_classes = [str(c) for c in r_class]
        else:
            r_classes = []

        # R Date vector (days since 1970-01-01)
        if "Date" in r_classes and tname in ("REAL", "INT"):
            arr_f = val.astype(np.float64, copy=False)
            if tname == "INT":
                arr_f = np.where(val == _NA_INT32, np.nan, arr_f)
            return pd.DatetimeIndex(_EPOCH_DATE + pd.to_timedelta(arr_f, unit="D"))

        # R POSIXct vector (seconds since 1970-01-01 UTC)
        if "POSIXct" in r_classes and tname in ("REAL", "INT"):
            arr_f = val.astype(np.float64, copy=False)
            dt_idx = pd.to_datetime(arr_f, unit="s", utc=False)
            return pd.DatetimeIndex(dt_idx)

        # R data.frame -> pandas.DataFrame
        if "data.frame" in r_classes and tname == "VEC":
            col_names = attrs.get("names") or [f"V{i + 1}" for i in range(len(val))]
            if isinstance(col_names, str):
                col_names = [col_names]
            df_dict: Dict[str, Any] = {}
            for cname, col_raw in zip(col_names, val):
                cval = self._convert_obj(col_raw)
                if isinstance(cval, (int, float, str, bool)) or cval is None:
                    cval = [cval]
                df_dict[str(cname)] = cval
            df = pd.DataFrame(df_dict)
            if len(df) > 0:
                df.index = np.arange(1, len(df) + 1)
            return df

        # Generic list (VECSXP)
        if tname == "VEC":
            items = [self._convert_obj(it) for it in val]
            names = attrs.get("names")
            if names is not None:
                if isinstance(names, str):
                    names = [names]
                return {str(k): v for k, v in zip(names, items)}
            return items

        # Reshape arrays/matrices using R's column-major dim attribute
        dim = attrs.get("dim")
        if tname == "REAL":
            if dim is not None:
                shape = tuple(int(d) for d in np.atleast_1d(dim))
                return np.array(val.reshape(shape, order="F"), dtype=np.float64, order="F", copy=True)
            if val.size == 1:
                v0 = float(val[0])
                return np.nan if np.isnan(v0) else v0
            return val

        if tname == "INT":
            if dim is not None:
                shape = tuple(int(d) for d in np.atleast_1d(dim))
                return val.reshape(shape, order="F")
            if val.size == 1:
                v0 = int(val[0])
                return None if v0 == _NA_INT32 else v0
            return val

        if tname == "LGL":
            if val.size == 1:
                v0 = int(val[0])
                if v0 == _NA_INT32:
                    return None
                return bool(v0)
            return np.where(val == _NA_INT32, np.nan, val.astype(np.float64))

        if tname == "STR":
            if dim is not None:
                shape = tuple(int(d) for d in np.atleast_1d(dim))
                return np.array(val, dtype=object).reshape(shape, order="F")
            if len(val) == 1:
                return val[0]
            return val

        return val


class _RDXWriter:
    """Fast vectorized RDX3 binary XDR serializer compatible with R >= 3.5 (including R 4.6.1)."""

    def __init__(self, stream: io.BufferedIOBase) -> None:
        self.stream = stream
        self.sym_refs: Dict[str, int] = {}

    def _write_u32(self, v: int) -> None:
        self.stream.write(struct.pack(">I", v))

    def _write_i32(self, v: int) -> None:
        self.stream.write(struct.pack(">i", v))

    def _write_len(self, n: int) -> None:
        if n > 0x7FFFFFFF:
            self.stream.write(struct.pack(">iII", -1, n >> 32, n & 0xFFFFFFFF))
        else:
            self._write_i32(n)

    def _write_nil(self) -> None:
        self._write_u32(_NILVALUE_SXP)

    def _write_charsxp(self, s: Optional[str]) -> None:
        if s is None:
            self._write_u32(_CHARSXP)
            self._write_i32(-1)
            return
        b = s.encode("utf-8")
        # Mark ASCII or UTF-8 cleanly (R uses CE_UTF8 flag when non-ASCII, CE_NATIVE/ASCII otherwise)
        is_ascii = all(c < 128 for c in b)
        flags = _CHARSXP | ((1 << 18) if is_ascii else _CHAR_UTF8_FLAG)
        self._write_u32(flags)
        self._write_i32(len(b))
        self.stream.write(b)

    def _write_symbol(self, name: str) -> None:
        ref_idx = self.sym_refs.get(name)
        if ref_idx is not None:
            if ref_idx < (1 << 24):
                self._write_u32(_REFSXP | (ref_idx << 8))
            else:
                self._write_u32(_REFSXP)
                self._write_i32(ref_idx)
            return
        self._write_u32(_SYMSXP)
        self._write_charsxp(name)
        self.sym_refs[name] = len(self.sym_refs) + 1

    def _write_pairlist(self, pairs: List[Tuple[str, Any]]) -> None:
        for key, val in pairs:
            # LISTSXP with HAS_TAG (bit 10)
            self._write_u32(_LISTSXP | (1 << 10))
            self._write_symbol(key)
            self._write_obj(val)
        self._write_nil()

    def _write_real_array(self, arr: np.ndarray, attrs: Optional[List[Tuple[str, Any]]] = None, is_obj: bool = False) -> None:
        flat = np.asfortranarray(arr, dtype=np.float64).ravel(order="F")
        be = np.asarray(flat, dtype=">f8").copy()
        nan_mask = np.isnan(flat)
        if np.any(nan_mask):
            be_u64 = be.view(">u8")
            be_u64[nan_mask] = _NA_REAL_U64
        flags = _REALSXP | ((1 << 8) if is_obj else 0) | ((1 << 9) if attrs else 0)
        self._write_u32(flags)
        self._write_len(be.size)
        self.stream.write(be.tobytes())
        if attrs:
            self._write_pairlist(attrs)

    def _write_int_array(self, arr: np.ndarray, attrs: Optional[List[Tuple[str, Any]]] = None, is_obj: bool = False) -> None:
        flat = np.asfortranarray(arr, dtype=np.int32).ravel(order="F")
        be = np.asarray(flat, dtype=">i4")
        flags = _INTSXP | ((1 << 8) if is_obj else 0) | ((1 << 9) if attrs else 0)
        self._write_u32(flags)
        self._write_len(be.size)
        self.stream.write(be.tobytes())
        if attrs:
            self._write_pairlist(attrs)

    def _write_str_list(self, items: List[Optional[str]], attrs: Optional[List[Tuple[str, Any]]] = None) -> None:
        flags = _STRSXP | ((1 << 9) if attrs else 0)
        self._write_u32(flags)
        self._write_len(len(items))
        for it in items:
            self._write_charsxp(None if it is None else str(it))
        if attrs:
            self._write_pairlist(attrs)

    def _write_lgl_na(self) -> None:
        self._write_u32(_LGLSXP)
        self._write_len(1)
        self._write_i32(_NA_INT32)

    def _write_dataframe(self, df: pd.DataFrame) -> None:
        n_rows = len(df)
        cols = list(df.columns)
        # VECSXP with IS_OBJECT (bit 8) and HAS_ATTR (bit 9)
        self._write_u32(_VECSXP | (1 << 8) | (1 << 9))
        self._write_len(len(cols))
        for col in cols:
            ser = df[col]
            if pd.api.types.is_string_dtype(ser) or ser.dtype == object:
                items = [None if pd.isna(v) else str(v) for v in ser.tolist()]
                self._write_str_list(items)
            elif pd.api.types.is_bool_dtype(ser):
                arr = np.asarray(ser.to_numpy(dtype=np.int32), dtype=">i4")
                self._write_u32(_LGLSXP)
                self._write_len(arr.size)
                self.stream.write(arr.tobytes())
            else:
                self._write_real_array(ser.to_numpy(dtype=np.float64))

        attrs = [
            ("names", ("RAW_STR", [str(c) for c in cols])),
            ("class", ("RAW_STR", ["data.frame"])),
            ("row.names", ("RAW_INT", np.array([_NA_INT32, -n_rows], dtype=np.int32))),
        ]
        self._write_pairlist(attrs)

    def _write_datetime_index(self, dt_idx: pd.DatetimeIndex) -> None:
        # Use R Date if all times are midnight, else POSIXct
        is_midnight = bool(np.all((dt_idx.hour == 0) & (dt_idx.minute == 0) & (dt_idx.second == 0) & (dt_idx.nanosecond == 0)))
        if is_midnight:
            days = ((dt_idx.tz_localize(None) if dt_idx.tz is not None else dt_idx) - _EPOCH_DATE).days.to_numpy(dtype=np.float64)
            attrs = [("class", ("RAW_STR", ["Date"]))]
            self._write_real_array(days, attrs=attrs, is_obj=True)
        else:
            tz_name = str(dt_idx.tz) if dt_idx.tz is not None else "UTC"
            dt_utc = dt_idx.tz_convert("UTC").tz_localize(None) if dt_idx.tz is not None else dt_idx
            secs = ((dt_utc - _EPOCH_DATE) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)
            attrs = [
                ("class", ("RAW_STR", ["POSIXct", "POSIXt"])),
                ("tzone", ("RAW_STR", [tz_name])),
            ]
            self._write_real_array(secs, attrs=attrs, is_obj=True)

    def _write_obj(self, val: Any) -> None:
        if isinstance(val, tuple) and len(val) == 2:
            tag, payload = val
            if tag == "RAW_STR":
                self._write_str_list(payload)
                return
            if tag == "RAW_INT":
                self._write_int_array(payload)
                return
            if tag == "RAW_REAL":
                self._write_real_array(payload)
                return

        if val is None:
            self._write_lgl_na()
            return
        if isinstance(val, bool):
            self._write_u32(_LGLSXP)
            self._write_len(1)
            self._write_i32(1 if val else 0)
            return
        if isinstance(val, (int, np.integer)):
            self._write_int_array(np.array([int(val)], dtype=np.int32))
            return
        if isinstance(val, (float, np.floating)):
            self._write_real_array(np.array([float(val)], dtype=np.float64))
            return
        if isinstance(val, str):
            self._write_str_list([val])
            return
        if isinstance(val, pd.DataFrame):
            self._write_dataframe(val)
            return
        if isinstance(val, pd.DatetimeIndex):
            self._write_datetime_index(val)
            return
        if isinstance(val, np.ndarray):
            if np.issubdtype(val.dtype, np.datetime64):
                self._write_datetime_index(pd.DatetimeIndex(val))
                return
            attrs = None
            if val.ndim >= 2:
                attrs = [("dim", ("RAW_INT", np.array(val.shape, dtype=np.int32)))]
            if np.issubdtype(val.dtype, np.integer):
                self._write_int_array(val, attrs=attrs)
            elif np.issubdtype(val.dtype, np.floating):
                self._write_real_array(val, attrs=attrs)
            elif val.dtype == np.bool_:
                be = np.asfortranarray(val, dtype=np.int32).ravel(order="F").astype(">i4")
                flags = _LGLSXP | ((1 << 9) if attrs else 0)
                self._write_u32(flags)
                self._write_len(be.size)
                self.stream.write(be.tobytes())
                if attrs:
                    self._write_pairlist(attrs)
            else:
                flat_s = [None if pd.isna(v) else str(v) for v in np.asfortranarray(val).ravel(order="F").tolist()]
                self._write_str_list(flat_s, attrs=attrs)
            return
        if isinstance(val, (list, tuple)):
            if all(isinstance(it, str) or it is None for it in val):
                self._write_str_list(list(val))
            elif all(isinstance(it, (int, np.integer)) for it in val):
                self._write_int_array(np.array(val, dtype=np.int32))
            elif all(isinstance(it, (int, float, np.number)) for it in val):
                self._write_real_array(np.array(val, dtype=np.float64))
            else:
                self._write_u32(_VECSXP)
                self._write_len(len(val))
                for it in val:
                    self._write_obj(it)
            return
        if isinstance(val, dict):
            keys = [str(k) for k in val.keys()]
            self._write_u32(_VECSXP | (1 << 9))
            self._write_len(len(keys))
            for v in val.values():
                self._write_obj(v)
            self._write_pairlist([("names", ("RAW_STR", keys))])
            return

        raise TypeError(f"Unsupported type for R .rda serialization: {type(val).__name__}")

    def write_objects(self, objects: Dict[str, Any]) -> None:
        self.stream.write(b"RDX3\nX\n")
        self.stream.write(struct.pack(">III", 3, _R_VERSION_ENC, _R_MIN_VERSION))
        self._write_i32(5)
        self.stream.write(b"UTF-8")
        self._write_pairlist(list(objects.items()))


def save_rda(path: str, objects: Dict[str, Any], compress: bool = True, compresslevel: int = 6) -> None:
    """
    Save a dictionary of named objects into a native R .rda (RDX3) file.
    Compatible with R's `load(path)` and R climatol 4.5-0 functions.
    """
    tmp_path = f"{path}._tmp"
    try:
        if compress:
            with gzip.open(tmp_path, "wb", compresslevel=compresslevel) as fh:
                _RDXWriter(fh).write_objects(objects)
        else:
            with open(tmp_path, "wb") as fh:
                _RDXWriter(fh).write_objects(objects)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def load_rda(path: str) -> Dict[str, Any]:
    """
    Load a native R .rda (RDX2/RDX3, compressed or uncompressed) file into a Python dict.
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    dec = _decompress_bytes(raw)
    return _RDXReader(dec).read_all()


def save_homogen_rda(path: str, results: Dict[str, Any], compresslevel: int = 6) -> None:
    """
    Save homogenization outputs using the EXACT R climatol 4.5-0 .rda schema
    (clihomog.R lines 2678-2679):
        dat, dah, nd, ndec, uni, est.c, [corm, ct], nei, ne, nm, std, x, ini
    """
    est_c: pd.DataFrame = results["est_c"]
    r_objs: Dict[str, Any] = {
        "dat": np.asfortranarray(results["dat"], dtype=np.float64),
        "dah": np.asfortranarray(results["dah"], dtype=np.float64),
        "nd": float(results["nd"]),
        "ndec": float(results["ndec"]),
        "uni": results.get("uni"),
        "est.c": est_c,
    }
    if results.get("corm") is not None and results.get("ct") is not None:
        r_objs["corm"] = np.asfortranarray(results["corm"], dtype=np.float64)
        r_objs["ct"] = np.asarray(results["ct"], dtype=np.int32)
    r_objs["nei"] = int(results["nei"])
    r_objs["ne"] = float(results["ne"])
    r_objs["nm"] = float(results["nm"])
    r_objs["std"] = int(results["std"])
    x_val = results["x"]
    if isinstance(x_val, pd.DatetimeIndex):
        r_objs["x"] = x_val
    else:
        r_objs["x"] = np.asarray(x_val, dtype=np.float64)
    r_objs["ini"] = results.get("ini")
    save_rda(path, r_objs, compress=True, compresslevel=compresslevel)


def load_homogen_data(path_or_fbas: str) -> Tuple[Dict[str, Any], str]:
    """
    Load homogenization results from an .rda file (native R or pyclimatol) with automatic
    fallback to legacy .pkl files. Returns (normalized_dict, resolved_path).
    """
    if path_or_fbas.endswith(".rda") or path_or_fbas.endswith(".Rdat"):
        resolved = path_or_fbas
        if not os.path.exists(resolved):
            raise FileNotFoundError(f"Homogenization results file not found: {resolved}")
        raw = load_rda(resolved)
    elif path_or_fbas.endswith(".pkl"):
        resolved = path_or_fbas
        if not os.path.exists(resolved):
            raise FileNotFoundError(f"Homogenization results file not found: {resolved}")
        with open(resolved, "rb") as fh:
            raw = pickle.load(fh)
    else:
        rda_p = f"{path_or_fbas}.rda"
        pkl_p = f"{path_or_fbas}.pkl"
        if os.path.exists(rda_p):
            resolved = rda_p
            raw = load_rda(resolved)
        elif os.path.exists(pkl_p):
            resolved = pkl_p
            with open(resolved, "rb") as fh:
                raw = pickle.load(fh)
        else:
            raise FileNotFoundError(f"Homogenization results file not found: {rda_p}")

    # Normalize R key 'est.c' -> 'est_c' while keeping all standard fields intact
    out = dict(raw)
    if "est_c" not in out and "est.c" in out:
        out["est_c"] = out["est.c"]
    if "est_c" in out and isinstance(out["est_c"], pd.DataFrame):
        est_df = out["est_c"]
        if "pod" in est_df.columns and "pod" not in out:
            out["pod"] = est_df["pod"].to_numpy()
        if "rmse" in est_df.columns and "rmse" not in out:
            out["rmse"] = est_df["rmse"].to_numpy()
        for tcol in ("snht", "cuct", "SNHT", "CucT"):
            if tcol in est_df.columns and "inhx" not in out:
                out["inhx"] = est_df[tcol].to_numpy()
                break
    return out, resolved
