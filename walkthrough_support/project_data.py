"""Keep the shared microscope images in the project's Data folder."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import urlopen


DATA_DIR = Path(__file__).resolve().parents[1] / "Data"
# Google Drive folder IDs and the number of variants in each published dataset.
DATASETS = {
    "Captures": ("1nALNbhAVtlOqap-qTNNkZUP-lo6PxLwu", 20),
    "Simulation": ("1GG8QyyteekHWKgcOx367YmZK7rfzA5SL", 200),
}


class _FolderFiles(HTMLParser):
    """Read the named file links from Drive's public, embedded folder view."""

    def __init__(self):
        super().__init__()
        self.files = {}
        self.file_id = None
        self.label = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href") or ""
            match = re.match(r"https://drive\.google\.com/file/d/([\w-]+)/view\b", href)
            self.file_id = match.group(1) if match else None
            self.label = []

    def handle_data(self, data):
        if self.file_id:
            self.label.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.file_id:
            name = "".join(self.label).strip()
            if name in self.files and self.files[name] != self.file_id:
                raise ValueError(f"Multiple files named {name!r} in the Drive folder.")
            self.files[name] = self.file_id
            self.file_id = None


def _download_file(folder, files, name):
    query = urlencode({"id": files[name], "export": "download", "confirm": "t"})
    destination = folder / name
    temporary = None
    try:
        with urlopen(f"https://drive.usercontent.google.com/download?{query}", timeout=60) as response:
            if response.status != 200 or response.headers.get_content_type() == "text/html":
                raise OSError("Google Drive did not return the file.")
            length = response.headers.get("Content-Length")
            with NamedTemporaryFile(dir=folder, prefix=".download-", delete=False) as output:
                temporary = Path(output.name)
                header = response.read(4)
                if name.lower().endswith((".tif", ".tiff")) and header not in (
                    b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+",
                ):
                    raise OSError("Google Drive did not return a TIFF.")
                output.write(header)
                shutil.copyfileobj(response, output)
                if output.tell() == 0 or (length is not None and output.tell() != int(length)):
                    raise OSError("Incomplete download.")
        temporary.replace(destination)
    except OSError as error:
        raise OSError(f"Could not download {destination.name} from Google Drive: {error}") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def ensure_data(*paths, data_dir=DATA_DIR):
    """Fetch missing dataset inputs. Paths outside the shared datasets stay local."""
    root = Path(data_dir).resolve()
    selected = [Path(path).expanduser().resolve() for path in paths]
    shared_folders = {root / name for name in DATASETS}
    if selected and not any(path.parent in shared_folders for path in selected):
        return

    for name, (folder_id, variant_count) in DATASETS.items():
        folder = root / name
        expected = {"Ref1.tif", *(f"Variants{i}.tif" for i in range(1, variant_count + 1))}
        if name == "Simulation":
            expected.update({"FFOV_MERGE.tif", "ground_truth.csv"})
        expected.update(path.name for path in selected if path.parent == folder)
        missing = sorted(filename for filename in expected if not (folder / filename).is_file())
        if not missing:
            continue

        listing = _FolderFiles()
        with urlopen(f"https://drive.google.com/embeddedfolderview?id={folder_id}", timeout=60) as response:
            listing.feed(response.read().decode("utf-8"))
        listing.close()
        unavailable = sorted(set(missing) - listing.files.keys())
        if unavailable:
            raise FileNotFoundError(
                f"Missing from {name} on Google Drive: {', '.join(unavailable)}. "
                f"Check https://drive.google.com/drive/folders/{folder_id}"
            )
        # Include additional images or metadata published alongside the original dataset.
        for filename in listing.files.keys() - expected:
            entry = Path(filename)
            if entry.name == filename and entry.suffix.lower() in {".tif", ".tiff", ".csv"}:
                if not (folder / filename).is_file():
                    missing.append(filename)
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {len(missing)} missing files to {folder} ...", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(partial(_download_file, folder, listing.files), missing))
