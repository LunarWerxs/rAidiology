"""Write one held-out BUU-LSPINE side film as a DICOM plus a rAidiology reading file carrying the lumbar
measurements drawn on the corner reader's out-of-fold points (measure.drawing), for the open viewer.

The film is the held-out patient whose L1-S1 lordosis error is the MEDIAN of its fold, not a chosen one.
The fingerprints match site/js/open/findings.js (first 16 hex of SHA-256 of the UID).

Usage: python tools/spine_measure_reading.py OUTDIR [--version 1] [--fold 0]
"""
import argparse, hashlib, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "modalities", "spine_xray", "eval")
sys.path[:0] = [EVAL, os.path.dirname(EVAL)]
import buu, corners, measure  # noqa: E402


def fp(uid):
    return hashlib.sha256(uid.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    from PIL import Image
    r = corners.load_oof("LA", a.version, [a.fold])
    err = np.abs(measure.side(r["pred"])["lordosis"] - measure.side(r["truth"])["lordosis"])
    k = int(np.argsort(err)[len(err) // 2])
    pid = int(r["ids"][k])
    pts = r["pred"][k]            # corners.py already stores the film's own pixels
    paths = buu.files("LA", ext="jpg")
    img = np.asarray(Image.open(paths[pid]).convert("L"))
    sop, ser = generate_uid(), generate_uid()
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    meta.MediaStorageSOPInstanceUID = sop
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID, ds.SeriesInstanceUID = meta.MediaStorageSOPClassUID, sop, ser
    ds.StudyInstanceUID = generate_uid(); ds.Modality = "CR"; ds.PatientName = "Anonymous"
    ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows, ds.Columns = img.shape; ds.BitsAllocated = ds.BitsStored = 8; ds.HighBit = 7; ds.PixelRepresentation = 0
    ds.PixelData = img.tobytes()
    os.makedirs(a.out, exist_ok=True)
    ds.save_as(os.path.join(a.out, "film.dcm"), enforce_file_format=True)
    doc = {"raidiology_findings": 1, "scan": {"series_fingerprint": fp(ser)},
           "outlines": {"structures": [], "slices": []},
           "measures": [{"image_fingerprint": fp(sop), "measure": measure.drawing(pts)}],
           "source": "corners v%d out of fold %d, BUU-LSPINE patient %d (median lordosis error of the fold)" % (a.version, a.fold, pid)}
    json.dump(doc, open(os.path.join(a.out, "film.raidiology.json"), "w"))
    print("patient", pid, "lordosis error %.2f deg" % err[k], "size", img.shape)


if __name__ == "__main__":
    main()
