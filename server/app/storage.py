from io import BytesIO
from pathlib import Path
import warnings
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import HTTPException


def normalize_image(raw: bytes, content_type: str, max_pixels: int):
    if content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(415, "Only image/jpeg and image/png are supported")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as img:
                if img.format not in {"JPEG", "PNG"}:
                    raise ValueError("Unsupported encoded image format")
                expected = "JPEG" if content_type == "image/jpeg" else "PNG"
                if img.format != expected:
                    raise ValueError("Content type does not match image bytes")
                if img.width * img.height > max_pixels or min(img.size) < 32:
                    raise ValueError("Image dimensions must be at least 32x32 and within pixel limit")
                img.verify()
            with Image.open(BytesIO(raw)) as img:
                normalized = ImageOps.exif_transpose(img).convert("RGB")
                output = BytesIO()
                normalized.save(output, format="JPEG", quality=92)
                return output.getvalue(), normalized.width, normalized.height
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise HTTPException(422, f"Invalid image: {exc}") from exc


class LocalStorage:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key):
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Storage key escapes data directory")
        return path

    def put(self, key: str, data: bytes):
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def delete(self, key: str):
        self._path(key).unlink(missing_ok=True)


class S3Storage:
    def __init__(self, bucket: str, region: str):
        import boto3
        self.bucket = bucket
        self.client = boto3.client("s3", region_name=region)

    def put(self, key: str, data: bytes):
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType="image/jpeg",
                               ServerSideEncryption="AES256")

    def delete(self, key: str):
        self.client.delete_object(Bucket=self.bucket, Key=key)
