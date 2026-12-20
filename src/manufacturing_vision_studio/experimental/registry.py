"""Versioned experiments require a training pool. No case/evidence registration."""

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any

from ..canonical import canonical_json_hash
from ..errors import UnsafeInputError
from .geometry import Config


@dataclass(frozen=True)
class Candidate:
    pipeline_id: str
    version: str
    config: Config

    def describe(self) -> dict[str, Any]:
        settings = asdict(self.config)
        return {
            "pipeline_id": self.pipeline_id,
            "version": self.version,
            "config": settings,
            "config_sha256": canonical_json_hash(settings),
        }


V21 = Candidate("pose-patch-anomaly", "2.1.0", Config())
CATALOG = MappingProxyType({(V21.pipeline_id, V21.version): V21})


def resolve(candidate: dict[str, Any]) -> Candidate:
    """Accept only an exact, locally registered experimental binding."""
    identity = (candidate.get("pipeline_id"), candidate.get("version"))
    if not all(isinstance(value, str) for value in identity):
        raise UnsafeInputError("Invalid candidate ID", code="UNKNOWN_PIPELINE_VERSION")
    trusted = CATALOG.get((str(identity[0]), str(identity[1])))
    if trusted is None:
        raise UnsafeInputError("Unknown experiment", code="UNKNOWN_PIPELINE_VERSION")
    if candidate != trusted.describe() or canonical_json_hash(candidate) != canonical_json_hash(
        trusted.describe()
    ):
        raise UnsafeInputError("Candidate configuration mismatch", code="HASH_MISMATCH")
    return trusted
