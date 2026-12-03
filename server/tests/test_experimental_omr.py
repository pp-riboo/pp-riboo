"""Deployment gates only; these tests do not measure model quality."""
import pytest
from app.config import Settings
from app.research_inference import ResearchRegistry
from app.research_schemas import ResearchPrediction


@pytest.mark.parametrize("key", ["lego-omr-v27-experimental", "lego-local-v28-experimental", "lego-multiview-v29-experimental"])
def test_experimental_model_does_not_leak_into_default_registry(key):
    assert key in ResearchRegistry(True, experimental_omr=True).adapters
    assert key not in ResearchRegistry(True).adapters
    assert key not in ResearchRegistry.adapters
    assert ResearchRegistry(False, experimental_omr=True).list_models() == []


def test_experimental_flag_prohibited_in_production(tmp_path):
    settings = Settings(database_url="sqlite://", data_dir=tmp_path,
                        environment="production", enable_experimental_omr=True)
    with pytest.raises(ValueError, match="Experimental OMR"):
        settings.validate()


def test_reference_preview_is_never_correction_approval():
    # Schema-level constraint: a predictor cannot upgrade this into correction-ready.
    assert ResearchPrediction.model_fields["correction_ready"].default is False
    from pydantic import TypeAdapter, ValidationError
    adapter = TypeAdapter(ResearchPrediction.model_fields["correction_ready"].annotation)
    with pytest.raises(ValidationError):
        adapter.validate_python(True)
