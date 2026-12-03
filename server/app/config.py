from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    database_url: str
    data_dir: Path
    enable_fixtures: bool = False
    enable_research_models: bool = False
    enable_experimental_omr: bool = False
    enable_comet_ai: bool = False
    enable_car_ai: bool = False
    enable_photo_alignment: bool = False
    enable_guide_assist: bool = False
    car_ai_version: str = "v33"
    storage_backend: str = "local"
    s3_bucket: str = ""
    aws_region: str = "ap-northeast-2"
    environment: str = "development"
    api_key: str = ""
    max_upload_bytes: int = 8 * 1024 * 1024
    max_image_pixels: int = 20_000_000
    allow_capture_retention: bool = False

    @classmethod
    def from_env(cls):
        data_dir = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parents[1] / "var"))
        settings = cls(
            database_url=os.getenv("DATABASE_URL", f"sqlite:///{data_dir / 'development.sqlite3'}"),
            data_dir=data_dir,
            enable_fixtures=os.getenv("ENABLE_FIXTURES", "false").lower() == "true",
            enable_research_models=os.getenv("ENABLE_RESEARCH_MODELS", "false").lower() == "true",
            enable_experimental_omr=os.getenv("ENABLE_EXPERIMENTAL_OMR", "false").lower() == "true",
            enable_comet_ai=os.getenv("ENABLE_COMET_AI", "false").lower() == "true",
            enable_car_ai=os.getenv("ENABLE_CAR_AI", "false").lower() == "true",
            enable_photo_alignment=os.getenv("ENABLE_PHOTO_ALIGNMENT", "false").lower() == "true",
            enable_guide_assist=os.getenv("ENABLE_GUIDE_ASSIST", "false").lower() == "true",
            car_ai_version=os.getenv("CAR_AI_VERSION", "v33"),
            storage_backend=os.getenv("STORAGE_BACKEND", "local"),
            s3_bucket=os.getenv("S3_BUCKET", ""),
            aws_region=os.getenv("AWS_REGION", "ap-northeast-2"),
            environment=os.getenv("APP_ENV", "development"),
            api_key=os.getenv("API_KEY", ""),
            allow_capture_retention=os.getenv("ALLOW_CAPTURE_RETENTION", "false").lower() == "true",
        )
        settings.validate()
        return settings

    def validate(self):
        if self.car_ai_version not in {"v33", "v35"}:
            raise ValueError("Unknown car model version")
        if self.environment not in {"development", "test", "production"}:
            raise ValueError("APP_ENV must be development, test or production")
        if self.max_upload_bytes <= 0 or self.max_image_pixels <= 0:
            raise ValueError("Upload and image pixel limits must be positive")
        if self.storage_backend not in {"local", "s3"}:
            raise ValueError("STORAGE_BACKEND must be local or s3")
        if self.storage_backend == "s3" and not self.s3_bucket:
            raise ValueError("S3_BUCKET is required for S3 storage")
        if self.environment == "production":
            if self.enable_guide_assist:
                raise ValueError("Guide photo assistance is local development only")
            if self.enable_photo_alignment:
                raise ValueError("Experimental photo alignment is local development only")
            if self.enable_car_ai:
                raise ValueError("Experimental car model is not approved for production")
            if self.enable_comet_ai:
                raise ValueError("Experimental comet model is not approved for production")
            if self.enable_experimental_omr:
                raise ValueError("Experimental OMR models are prohibited in production")
            if len(self.api_key) < 32:
                raise ValueError("Production requires an API_KEY with at least 32 characters")
            if self.enable_fixtures:
                raise ValueError("Fixtures are prohibited in production")
            if self.enable_research_models:
                raise ValueError("Unvalidated research models are prohibited in production")
            if not self.database_url.startswith("mysql+pymysql://"):
                raise ValueError("Production requires a MariaDB mysql+pymysql URL")
            if self.storage_backend != "s3":
                raise ValueError("Production requires S3 storage")
