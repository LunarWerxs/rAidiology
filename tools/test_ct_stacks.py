"""A CT series is read only as evenly spaced slices: the training copy's rule, which the MCP server uses too.

The series here are made up: regular, with 100 mm of slices missing, two passes under one series id, and a
tilted scanner. No model is run and nothing leaves a temporary folder.
"""
import json
import math
import os
import sys

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "mcp"), os.path.join(ROOT, "tools"), ROOT]

import server  # noqa: E402
import train_copy  # noqa: E402

STEP = 2.5
UID = "1.2.826.0.1.3680043.8.498.7777"


def write(folder, positions, tilt=0.0, tag="a", acquisition=1, first=1, spacing=1.0):
    """One small CT slice file for each (x, y, z) position."""
    os.makedirs(folder, exist_ok=True)
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    paths = []
    for k, pos in enumerate(positions):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = "%s.%d.%d" % (UID, ord(tag[0]), k + 1)
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.Modality, ds.SeriesInstanceUID, ds.StudyInstanceUID = "CT", UID, UID + ".1"
        ds.AcquisitionNumber, ds.InstanceNumber = acquisition, first + k
        ds.ImageOrientationPatient = [1, 0, 0, 0, round(c, 6), round(s, 6)]
        ds.ImagePositionPatient = [round(float(v), 4) for v in pos]
        ds.PixelSpacing, ds.SliceThickness = [spacing, spacing], STEP
        ds.Rows = ds.Columns = 16
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope = 0, 1
        ds.PixelData = np.full((16, 16), k % 100, dtype="<i2").tobytes()
        p = os.path.join(folder, "%s%03d.dcm" % (tag, k))
        ds.save_as(p, enforce_file_format=True)
        paths.append(p)
    return paths


def column(indices, step=STEP):
    return [(0.0, 0.0, i * step) for i in indices]


def regular(d):
    return write(d, column(range(40)))


def gap(d):          # 100 mm of slices missing: 25 slices, the hole, 40 slices
    return write(d, column(list(range(25)) + list(range(65, 105))))


def two_passes(d):   # the same positions scanned twice under one series and acquisition number
    return write(d, column(range(40)), tag="a") + write(d, column(range(30)), tag="b", first=101)


def tilted(d):       # 20 degree gantry: the table moves along z, the slices lean
    return write(d, column(range(40), STEP / math.cos(math.radians(20))), tilt=20)


def jittered(d):     # real scans round their positions: a few thousandths of a millimetre either way
    rng = np.random.default_rng(3)
    return write(d, [np.add(p, rng.uniform(-0.005, 0.005, 3)) for p in column(range(40))])


# ---- the training copy's rule, which must not change -----------------------------------------------------

def names(runs):
    return [[os.path.basename(p) for p in r] for r in runs]


def seq(tag, a, b):
    return ["%s%03d.dcm" % (tag, k) for k in range(a, b)]


@pytest.mark.parametrize("make, want", [
    (regular, [seq("a", 0, 40)]),
    (gap, [seq("a", 25, 65), seq("a", 0, 25)]),
    (two_passes, [seq("a", 0, 40), seq("b", 0, 30)]),
    (tilted, [seq("a", 0, 40)]),          # training keeps a tilted stack as before
    (jittered, [seq("a", 0, 40)]),
])
def test_training_rule_is_unchanged(tmp_path, make, want):
    assert names(train_copy.stacks(make(str(tmp_path)))) == want


def test_training_rule_drops_short_runs_and_splits_acquisitions(tmp_path):
    d = str(tmp_path)
    files = (write(d, column(range(19)), tag="a") + write(d, column(range(20)), tag="b", acquisition=2)
             + write(d, column([0]), tag="c", acquisition=3))
    assert names(train_copy.stacks(files)) == [seq("b", 0, 20)]
    assert train_copy.MIN_CT_SLICES == 20


# ---- the MCP server's read_ct ----------------------------------------------------------------------------

@pytest.fixture
def seen(monkeypatch):
    """read_ct with the model faked: keeps the volume it was given and labels its middle."""
    import nibabel as nib
    got = {}

    def fake(nifti, folder):
        img = nib.load(nifti)
        got["shape"], got["zooms"] = img.shape, [float(z) for z in img.header.get_zooms()]
        lab = np.zeros(img.shape, np.uint8)
        lab[4:12, 4:12, :] = 1
        nib.save(nib.Nifti1Image(lab, img.affine), os.path.join(folder, "labels.nii"))
        found = [{"structure": "liver", "millilitres": 1.0}]
        with open(os.path.join(folder, "labels.labels.json"), "w", encoding="utf-8") as f:
            json.dump({"labels": {"1": "liver"}, "found": found}, f)
        return {"device": "cpu", "seconds": 0.0, "measured_spacing": False}, found

    monkeypatch.setattr(server, "_run_ct", fake)
    return got


@pytest.mark.parametrize("make, read, total", [
    (regular, 40, 40), (gap, 40, 65), (two_passes, 40, 70), (jittered, 40, 40)])
def test_read_ct_reads_one_even_stack(tmp_path, seen, make, read, total):
    d = str(tmp_path / "scan")
    make(d)
    a = server.tool_read_ct({"path": d, "series_id": UID, "findings": True, "out": str(tmp_path / "out")})
    assert seen["shape"][2] == read and abs(seen["zooms"][2] - STEP) < 0.01, seen
    assert a["images_in_series"] == total and a["images_read"] == read
    if read < total:
        assert "%d of the %d images were not read" % (total - read, total) in a["left_out"]
    else:
        assert "left_out" not in a
    # the outlines come from the same slices the volume was built from
    from core import findings
    doc = findings.read(a["findings_file"]["wrote"])
    assert len(doc["outlines"]["slices"]) == read
    if read < total:
        assert "not read" in doc["summary"]


def test_read_ct_refuses_a_tilted_series(tmp_path, seen):
    tilted(str(tmp_path))
    with pytest.raises(ValueError, match="tilted"):
        server.tool_read_ct({"path": str(tmp_path), "series_id": UID})
    assert not seen


def test_read_ct_refuses_too_few_slices(tmp_path, seen):
    write(str(tmp_path), column(range(10)))
    with pytest.raises(ValueError, match="20 or more"):
        server.tool_read_ct({"path": str(tmp_path), "series_id": UID})
    assert not seen


# ---- the reader joins acquisitions that are one run of slices -------------------------------------------

def rotations(d, indices, tag="a", first_acquisition=1, first=1, per=5, **kw):
    """An axial scanner that gives every rotation its own acquisition number."""
    indices = list(indices)
    out = []
    for n, at in enumerate(range(0, len(indices), per)):
        out += write(d, column(indices[at:at + per]), tag="%s%02d_" % (tag, n), acquisition=first_acquisition + n,
                     first=first + at, **kw)
    return out


def test_rotations_with_their_own_numbers_are_joined(tmp_path, seen):
    files = rotations(str(tmp_path), range(40))
    assert train_copy.stacks(files) == []                 # the training copy's rule is as it was
    a = server.tool_read_ct({"path": str(tmp_path), "series_id": UID})
    assert seen["shape"][2] == 40 and a["images_read"] == 40 and "left_out" not in a, a


def test_two_overlapping_phases_are_split_and_the_rest_named(tmp_path, seen):
    d = str(tmp_path)
    rotations(d, range(40), tag="a")
    rotations(d, range(30), tag="b", first_acquisition=9, first=101)
    a = server.tool_read_ct({"path": d, "series_id": UID})
    assert seen["shape"][2] == 40 and abs(seen["zooms"][2] - STEP) < 0.01
    assert "30 of the 70 images were not read" in a["left_out"] and "101 to 130" in a["left_out"], a["left_out"]


def test_a_missing_rotation_splits_there(tmp_path, seen):
    rotations(str(tmp_path), list(range(25)) + list(range(30, 70)))
    a = server.tool_read_ct({"path": str(tmp_path), "series_id": UID})
    assert seen["shape"][2] == 40 and "1 to 25" in a["left_out"], a


def test_another_pixel_size_is_not_joined(tmp_path, seen):
    d = str(tmp_path)
    write(d, column(range(25)), tag="a", acquisition=1)
    write(d, column(range(25, 55)), tag="b", acquisition=2, first=26, spacing=0.5)
    a = server.tool_read_ct({"path": d, "series_id": UID})
    assert seen["shape"][2] == 30 and "1 to 25" in a["left_out"], a


# ---- H-32: outlines traced inside each structure's box ---------------------------------------------------

def fixed_labels():
    """Structures with holes, several pieces, and some touching each edge of the image."""
    lab = np.zeros((48, 40, 6), np.uint8)                 # columns, rows, slices
    lab[0:9, 0:7, :] = 1                                  # the top left corner
    lab[40:48, 33:40, 1:5] = 2                            # the bottom right corner
    lab[0:48, 18:21, 2] = 3                               # edge to edge
    yy, xx = np.mgrid[0:40, 0:48]
    disc = (xx - 24) ** 2 + (yy - 28) ** 2
    for k in range(6):
        lab[:, :, k].T[(disc <= (9 - k % 3) ** 2) & (disc >= 9)] = 4      # a ring
    rng = np.random.default_rng(7)
    for k in range(6):
        lab[:, :, k].T[(rng.random((40, 48)) < 0.08) & (lab[:, :, k].T == 0)] = 5      # ragged, many pieces
    return lab


def whole_image_outlines(labels, stacked):
    """The outlines as they were made before: every structure compared and traced over the whole image."""
    from skimage import measure
    from core import findings as ff
    rows = []
    for k in range(len(stacked)):
        image = labels[:, :, k].T
        paths = []
        for v in (int(v) for v in np.unique(image) if v):
            for c in measure.find_contours(np.pad(image == v, 1).astype(np.uint8), 0.5):
                c = measure.approximate_polygon(c, tolerance=0.6)
                paths.append([v - 1, ff.encode_path([(x - 0.5, y - 0.5) for y, x in c])])
        rows.append(paths)
    return rows


def test_outlines_are_the_same_and_traced_in_the_box(monkeypatch):
    from skimage import measure
    from scipy import ndimage
    labels = fixed_labels()
    stacked = [{"path": str(k), "sop": "1.2.%d" % k} for k in range(labels.shape[2])]
    want = whole_image_outlines(labels, stacked)
    limits = []
    for k in range(labels.shape[2]):
        for box in ndimage.find_objects(labels[:, :, k].T):
            if box:
                limits.append(tuple(s.stop - s.start + 2 for s in box))
    traced, real = [], measure.find_contours
    monkeypatch.setattr(measure, "find_contours", lambda a, *r: traced.append(a.shape) or real(a, *r))
    rows, biggest = server._ct_outlines(labels, stacked, stacked)
    assert [r["paths"] for r in rows] == want
    assert sorted(traced) == sorted(limits)
    assert sorted(biggest) == [1, 2, 3, 4, 5]


# ---- H-33: the viewer file does not read the scan again --------------------------------------------------

def test_the_findings_file_reuses_the_reading(tmp_path, seen, monkeypatch):
    d = str(tmp_path / "scan")
    files = regular(d)
    runs, fake = [], server._run_ct
    monkeypatch.setattr(server, "_run_ct", lambda *a: runs.append(1) or fake(*a))
    first = server.tool_read_ct({"path": d, "series_id": UID})
    again = server.tool_read_ct({"path": d, "series_id": UID, "findings": True, "out": str(tmp_path / "out")})
    assert len(runs) == 1 and again["structures"] == first["structures"]
    from core import findings
    doc = findings.read(again["findings_file"]["wrote"])
    assert len(doc["outlines"]["slices"]) == 40 and doc["findings"][0]["label"] == "liver"
    os.utime(files[3], (1, 1))                            # a changed file is read again
    server.tool_read_ct({"path": d, "series_id": UID})
    assert len(runs) == 2
    os.remove(files[39])
    assert server.tool_read_ct({"path": d, "series_id": UID})["images_in_series"] == 39 and len(runs) == 3
