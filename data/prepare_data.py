"""Acquire and verify the three original inputs used by the empirical figures."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.request import Request, urlopen
import zipfile

DATA = Path(__file__).resolve().parent
FKZ_URL = "https://zenodo.org/records/4115399/files/FKZ_replication_package.zip?download=1"
WEIGHTS_URL = "https://www.federalreserve.gov/econres/files/scf2013rw1s.zip"
FKZ_FILES = ("FKZdata.dta", "rscfp2013.dta")
WEIGHTS_FILE = "scf2013rw1s.zip"
SHA256 = {
    "FKZdata.dta": "d5dbfbed0e84af7ae351f1a0a6ed7cad3c919016a2123d19f5b18946fe82169d",
    "rscfp2013.dta": "952834f2890d0ab2e77c98a46fa5fc3f1dc833373296146e94a62de05435a68c",
    "scf2013rw1s.zip": "9037b8db2516a9d43a4e05ba89ebc8bbe00dc55b9160030f8d4fdb1e0b103db1",
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path} differs from the original input (SHA-256 {digest.hexdigest()}).")


def download(url, destination):
    print(f"Downloading {url}", flush=True)
    request = Request(url, headers={
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://www.federalreserve.gov/econres/scf_2013.htm"
        if url == WEIGHTS_URL else "https://zenodo.org/records/4115399",
    })
    with urlopen(request, timeout=120) as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target)


def extract_fkz(archive, filenames, staging, destination):
    with zipfile.ZipFile(archive) as source:
        for filename in filenames:
            matches = [
                member for member in source.infolist()
                if not member.is_dir() and PurePosixPath(member.filename).name == filename
                and not member.filename.startswith("__MACOSX/")
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {filename} in the FKZ archive, found {len(matches)}")
            temporary = staging / filename
            with source.open(matches[0]) as member, temporary.open("wb") as target:
                shutil.copyfileobj(member, target)
            verify(temporary, SHA256[filename])
            temporary.replace(destination / filename)


def prepare(destination, fkz_archive=None, weights_archive=None):
    destination.mkdir(parents=True, exist_ok=True)
    for filename, digest in SHA256.items():
        path = destination / filename
        if path.exists():
            verify(path, digest)

    missing_fkz = [name for name in FKZ_FILES if not (destination / name).exists()]
    with tempfile.TemporaryDirectory(dir=destination) as folder:
        staging = Path(folder)
        if missing_fkz:
            archive = fkz_archive
            if archive is None:
                archive = staging / "FKZ_replication_package.zip"
                download(FKZ_URL, archive)
            extract_fkz(archive, missing_fkz, staging, destination)

        if not (destination / WEIGHTS_FILE).exists():
            temporary = staging / WEIGHTS_FILE
            if weights_archive is None:
                download(WEIGHTS_URL, temporary)
            else:
                shutil.copyfile(weights_archive, temporary)
            verify(temporary, SHA256[WEIGHTS_FILE])
            temporary.replace(destination / WEIGHTS_FILE)

    print(f"Verified the three empirical inputs in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--fkz-archive", type=Path, help="Local copy of the complete Zenodo ZIP")
    parser.add_argument("--weights-archive", type=Path, help="Local copy of the SCF replicate-weights ZIP")
    args = parser.parse_args()
    prepare(args.data_dir.resolve(), args.fkz_archive, args.weights_archive)
