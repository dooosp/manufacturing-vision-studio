"""Trusted model constructors and exact evidence bindings, shared across the case lifecycle."""

from typing import Any

from .canonical import sha256_bytes
from .errors import UnsafeInputError
from .model import AlignedPhotometricAnomalyModel, DeterministicDifferenceModel

Model = DeterministicDifferenceModel | AlignedPhotometricAnomalyModel
_MODELS = (DeterministicDifferenceModel, AlignedPhotometricAnomalyModel)


def image_threshold(model: Model) -> float:
    if isinstance(model, AlignedPhotometricAnomalyModel):
        return model.config.image_threshold
    return 0.0025


def configuration(model: Model) -> dict[str, Any]:
    artifact = f"manufacturing-vision-studio:{model.model_name}:{model.model_version}"
    return {
        "pipeline": {"pipeline_id": model.pipeline_id, "pipeline_version": model.pipeline_version},
        "model": {
            "model_id": model.model_name,
            "model_version": model.model_version,
            "model_artifact_sha256": sha256_bytes(artifact.encode()),
        },
        "configuration_sha256": model.config.config_hash,
    }


def resolve(document: dict[str, Any]) -> Model:
    for cls in _MODELS:
        model = cls()
        trusted = configuration(model)
        if document.get("pipeline") != trusted["pipeline"]:
            continue
        if document.get("model") != trusted["model"]:
            raise UnsafeInputError("Model version is not allowed", code="UNKNOWN_MODEL_VERSION")
        if document.get("configuration_sha256") != trusted["configuration_sha256"]:
            raise UnsafeInputError("Configuration hash mismatch", code="HASH_MISMATCH")
        return model
    raise UnsafeInputError("Pipeline version is not allowed", code="UNKNOWN_PIPELINE_VERSION")


def select(model: Model | None = None, pipeline_id: str | None = None) -> Model:
    if model is None:
        for cls in _MODELS:
            if pipeline_id is None or pipeline_id == cls.pipeline_id:
                return cls()
        raise UnsafeInputError("Unknown pipeline", code="UNKNOWN_PIPELINE_VERSION")
    trusted = resolve(configuration(model))
    if model.interface_version != trusted.interface_version:
        raise UnsafeInputError("Invalid interface", code="UNKNOWN_PIPELINE_VERSION")
    if type(model) is not type(trusted) or pipeline_id not in (None, trusted.pipeline_id):
        raise UnsafeInputError("Invalid model binding", code="UNKNOWN_MODEL_VERSION")
    return trusted
