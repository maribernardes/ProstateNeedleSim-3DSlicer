"""Reader for Slicer segmentation files (.seg.nrrd), plain numpy (no Slicer needed)."""
import gzip, re, zlib
import numpy as np

_NRRD_TYPES = {"short": np.int16, "int16": np.int16, "signed short": np.int16,
               "unsigned short": np.uint16, "ushort": np.uint16, "uint16": np.uint16,
               "unsigned char": np.uint8, "uchar": np.uint8, "uint8": np.uint8,
               "signed char": np.int8, "int8": np.int8, "int": np.int32, "int32": np.int32,
               "unsigned int": np.uint32, "uint32": np.uint32}


def read_seg_nrrd(path):
    """Return (data[layers, I, J, K], ijk_to_lps 4x4, segments list of dicts)."""
    raw = open(path, "rb").read()
    hdr_end = raw.find(b"\n\n")
    header = raw[:hdr_end].decode("latin-1").splitlines()
    body = raw[hdr_end + 2:]
    fields, keys = {}, {}
    for line in header[1:]:
        if line.startswith("#") or not line.strip():
            continue
        if ":=" in line:
            k, v = line.split(":=", 1); keys[k.strip()] = v.strip()
        elif ":" in line:
            k, v = line.split(":", 1); fields[k.strip()] = v.strip()
    sizes = [int(s) for s in fields["sizes"].split()]
    dtype = np.dtype(_NRRD_TYPES[fields["type"]])
    if fields.get("endian", "little") == "big":
        dtype = dtype.newbyteorder(">")
    enc = fields.get("encoding", "raw")
    if enc in ("gzip", "gz"):
        body = gzip.decompress(body) if body[:2] == b"\x1f\x8b" else zlib.decompress(body)
    elif enc != "raw":
        raise ValueError(f"unsupported NRRD encoding {enc}")
    arr = np.frombuffer(body, dtype=dtype, count=int(np.prod(sizes)))
    arr = arr.reshape(sizes[::-1]).transpose(list(range(len(sizes)))[::-1])
    dirs = re.findall(r"\(([^)]*)\)", fields["space directions"])
    D = np.array([[float(c) for c in d.split(",")] for d in dirs])      # rows: axis vectors
    origin = np.array([float(c) for c in re.findall(r"\(([^)]*)\)", fields["space origin"])[0].split(",")])
    if arr.ndim == 3:
        arr = arr[None]
    space = fields.get("space", "left-posterior-superior")
    if space not in ("left-posterior-superior", "LPS"):
        raise ValueError(f"unsupported NRRD space {space}")
    M = np.eye(4); M[:3, :3] = D.T; M[:3, 3] = origin
    segs, i = [], 0
    while f"Segment{i}_Name" in keys:
        col = [float(c) for c in keys.get(f"Segment{i}_Color", "0.8 0.8 0.8").split()]
        segs.append(dict(name=keys[f"Segment{i}_Name"], id=keys.get(f"Segment{i}_ID", str(i)),
                         layer=int(keys.get(f"Segment{i}_Layer", 0)),
                         value=int(keys.get(f"Segment{i}_LabelValue", 1)), color=col))
        i += 1
    return np.ascontiguousarray(arr), M, segs
