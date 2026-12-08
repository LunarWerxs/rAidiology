"""Fetch one public set straight into a folder, for a fleet box (no E:/F: drives, junctions or re-encoding).

    python tools/fetch_box.py cmmd <Datasets/public folder>      CMMD (CC BY 4.0): 1,775 series -> <folder>/cmmd/<patient>/<series>/*.dcm
                                                                 and <folder>/cmmd/files/CMMD_clinicaldata_revision.xlsx
    python tools/fetch_box.py splenoct-kauh <folder>             SplenoCT_KAUH (Zenodo 15824373, CC BY 4.0) -> <folder>/splenoct-kauh/SplenoCT-KAUH dataset/...
    python tools/fetch_box.py taix-ray <folder>                  TAIX-Ray (CC BY 4.0, Hugging Face) -> <folder>/taix-ray/data/*.parquet
    python tools/fetch_box.py tb-cxr-kiran <folder>              Kiran & Jabeen's three Mendeley sets (CC BY 4.0) -> <folder>/tb-cxr-kiran/<id>/...
    python tools/fetch_box.py bdcxr-3257 <folder>                BDCXR-3257 (figshare, CC BY 4.0) -> <folder>/bdcxr-3257/...
    python tools/fetch_box.py covid-19-ar <folder>               COVID-19-AR (TCIA, CC BY 4.0), the CR and DX series only
    python tools/fetch_box.py covid-19-ny-sbu <folder>           COVID-19-NY-SBU (TCIA, CC BY 4.0), the CR and DX series only, each kept as
                                                                 the pool's 288 px picture (.npy) and its DICOM deleted (216 GB)

Each set's licence is read live from its archive and must map to the id its LICENSING.md row allows (core.fetch
check_licence), else nothing is fetched. The TCIA downloads are core/fetch.py's `tcia_tree`; the licence rows are
tools/fetch_public.py's. A rerun resumes (files and series already here are skipped)."""
import concurrent.futures
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import fetch  # noqa: E402

SETS = {
    "cmmd": ("CMMD", ("cc-by-4.0",), [("https://www.cancerimagingarchive.net/wp-content/uploads/CMMD_clinicaldata_revision.xlsx",
                                        "CMMD_clinicaldata_revision.xlsx")]),
}
CHEST_TCIA = {"covid-19-ar": "COVID-19-AR", "covid-19-ny-sbu": "COVID-19-NY-SBU"}
MENDELEY_IDS = [("8j2g3csprk", 3), ("7kb49nhfbn", None), ("8cm4ffk7b4", None)]
BY4 = ("cc-by-4.0",)


def files_of(name, lst, dest, workers):
    """Download every file of a listing under dest (a file already complete is kept), unzipping the .zip ones in place."""
    ctx = fetch.SetContext(name)

    def one(e):
        dst = os.path.join(dest, *e.name.split("/"))
        done = dst + ".fetched"
        if not os.path.exists(done):
            fetch.download(e, dst, ctx, e.name)
            if dst.lower().endswith(".zip"):
                with zipfile.ZipFile(dst) as z:
                    z.extractall(os.path.splitext(dst)[0] if e.meta.get("whole_zip") else os.path.dirname(dst))
                os.remove(dst)
            open(done, "w").close()
        return e.size or 0

    got = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for n in pool.map(one, lst.files):
            got += n
    fetch.log("%s: %d files, %.2f GB" % (name, len(lst.files), got / 1e9))


def ny_pictures(series_dir):
    """COVID-19-NY-SBU's CR and DX series are 216 GB of DICOM, more than the drive holds: each series becomes the pool's
    288 px uint8 pictures (<SOP uid>.npy + .json with the patient) of its front chest images, and its DICOM is deleted."""
    import json
    import pydicom
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modalities", "chest_xray", "eval"))
    import numpy as np
    import simsiam
    for f in sorted(os.listdir(series_dir)):
        if not f.lower().endswith(".dcm"):
            continue
        p = os.path.join(series_dir, f)
        d = pydicom.dcmread(p, stop_before_pixels=True, force=True)
        if str(getattr(d, "Modality", "")) in ("CR", "DX") and simsiam._is_front(getattr(d, "ViewPosition", "")):
            sop = str(d.SOPInstanceUID)
            try:
                pic = simsiam._xray().read_any(p, simsiam.SIDE)[0]
            except Exception as e:  # noqa: BLE001  left out and listed, as the pool does
                pic = None
                open(os.path.join(series_dir, sop + ".bad"), "w").write("%s: %s" % (type(e).__name__, e))
            if pic is not None:
                np.save(os.path.join(series_dir, sop + ".npy"), np.asarray(pic, np.uint8))
                json.dump({"sop": sop, "pid": str(getattr(d, "PatientID", ""))}, open(os.path.join(series_dir, sop + ".json"), "w"))
        os.remove(p)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    name, root = sys.argv[1], sys.argv[2]
    dest = os.path.join(root, name)
    if name in SETS:
        project, allowed, files = SETS[name]
        fetch.tcia_tree(name, project, dest, allowed, files)
    elif name in CHEST_TCIA:
        fetch.tcia_tree(name, CHEST_TCIA[name], dest, BY4, modalities=("CR", "DX"),
                        after=ny_pictures if name == "covid-19-ny-sbu" else None)
    elif name == "splenoct-kauh":      # one 40 GB zip: unzipped in place, then removed (files_of)
        lst = fetch.zenodo(name, [15824373], fetch.SetContext(name))
        print("licence read:", repr(lst.licence), "->", fetch.check_licence(name, lst.licence, BY4))
        files_of(name, lst, dest, 1)
    elif name == "taix-ray":
        lst = fetch.huggingface(name, fetch.SetContext(name), "TLAIM/TAIX-Ray")
        print("licence read:", repr(lst.licence), "->", fetch.check_licence(name, lst.licence, BY4))
        files_of(name, lst, dest, 6)
    elif name == "bdcxr-3257":
        lst = fetch.figshare(name, fetch.SetContext(name), articles=[32086362])
        print("licence read:", repr(lst.licence), "->", fetch.check_licence(name, lst.licence, BY4))
        files_of(name, lst, dest, 4)
    elif name == "tb-cxr-kiran":
        for ds, ver in MENDELEY_IDS:
            lst = fetch.mendeley(name, fetch.SetContext(name), ds, ver)
            print(ds, "licence read:", repr(lst.licence), "->", fetch.check_licence(name, lst.licence, BY4))
            files_of(name, lst, os.path.join(dest, ds), 4)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
