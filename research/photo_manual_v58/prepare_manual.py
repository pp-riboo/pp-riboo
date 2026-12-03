"""Reserve one newly extracted author's camera photograph, paired with the actual build instructions."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from urllib.request import urlopen
import hashlib
import json

from PIL import Image

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "ExplorerKit-source.docx"
EXPECTED = "dc588cd99b6844519d5ed6cad1d4e2295dc189257fd6d1807259e4aec6225903"


def main():
    if SOURCE.exists():
        original = SOURCE.read_bytes()
    else:
        url = "https://raw.githubusercontent.com/tobetz/LegoMicroscope/0e6623f4b63189a9c3a7b7cf77c4ef41cf0bd191/Lego_Package/EN_Manual%20discovery%20kit.docx"
        with urlopen(url, timeout=40) as response:
            original = response.read()
    assert hashlib.sha256(original).hexdigest() == EXPECTED
    with ZipFile(BytesIO(original)) as z:
        camera = Image.open(BytesIO(z.read("word/media/image2.jpeg"))).convert("RGB")
    assert camera.size == (562, 713)
    photo = HERE / "high-power-camera.png"
    Image.frombytes("RGB", camera.size, camera.tobytes()).save(photo)
    # Only the exposed part of the vertical white brick is marked. Its lower half
    # is hidden by the bracket. Gray side walls belong to the curved housing.
    row = dict(path=photo.name, sha256=hashlib.sha256(photo.read_bytes()).hexdigest(),
               id="high-power-objective", group="microscope-author-kit",
               regions=[dict(design_id="3001", bbox_xyxy_norm=[.167,.170,.430,.445],
                             component="high-power objective", step=6, page=40)])
    record = dict(photos=[row], role="supplementary_external_only",
                  attribution="Bart E. Vos, Emil Betz Blesa and Timo Betz, LegoMicroscope, CC BY-SA 4.0",
                  source="https://github.com/tobetz/LegoMicroscope/tree/0e6623f4b63189a9c3a7b7cf77c4ef41cf0bd191",
                  member="Lego_Package/EN_Manual discovery kit.docx, word/media/image2.jpeg",
                  evidence="Authors' high-power objective assembly. LDraw and illustrated pages 39-40 show the vertical end brick 3001 introduced at step 6. Annotated visible bounds; underside partially occluded. No test predictions used.",
                  independence="Same author and optical assembly family previously assessed in v57, new extracted camera photograph. Distinct from the new-photographer test.",
                  license="https://creativecommons.org/licenses/by-sa/4.0/",
                  changes="Extracted photo without text, removed metadata, marked visible region.")
    (HERE / "manual-truth.json").write_text(json.dumps(record, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
