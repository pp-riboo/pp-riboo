"""Validate the local demo APK payload against the trained model and privacy checks."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def verify(apk,model_info):
    info=json.loads(model_info.read_text(encoding="utf8"))
    root=Path(__file__).resolve().parents[3]
    terms={"c:/users/",root.as_posix().lower().rstrip("/")+"/"}
    forms={variant.encode(codec) for t in terms for variant in (t,t.replace("/","\\"))
           for codec in ("utf8","utf-16-le")}
    with zipfile.ZipFile(apk) as z:
        names=set(z.namelist())
        assert {"assets/parts31146.onnx","assets/parts31146-notices.txt","lib/arm64-v8a/libriboo_parts.so",
                "lib/arm64-v8a/libonnxruntime.so"}<=names
        for name in names:
            if name.endswith("/"):continue
            filename=Path(name).name.lower()
            if filename in (".env","credentials") or filename.endswith((".pem",".key",".pfx",".log",".sqlite",".db",".pdb")):
                raise ValueError("Unexpected private file type in APK")
            raw=z.read(name)
            if name=="assets/parts31146.onnx" and hashlib.sha256(raw).hexdigest()!=info["sha256"]:
                raise ValueError("Model in APK differs from the verified checkpoint")
            lowered=raw.lower()
            if any(pattern in lowered for pattern in forms):
                raise ValueError("Local build path in APK member "+filename)
    print("Verified APK members:",len(names),"model:",info["model"],
          "APK SHA-256:",hashlib.sha256(apk.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk",type=Path)
    parser.add_argument("model_info",type=Path)
    args=parser.parse_args()
    verify(args.apk,args.model_info)
