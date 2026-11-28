"""
Single Source of Truth for Stage-2 Vision Arbitration Schemas, Prompts & Safety Policy.
Shared between Modal cloud workers (`deploy_modal.py`) and Pi 5 client (`modal_verifier.py`).
"""

from typing import FrozenSet, Literal
from pydantic import BaseModel, Field

MIN_SAFE_CONFIDENCE: float = 0.85

SceneClassLiteral = Literal[
    "LYING_ON_FLOOR",
    "COLLAPSED_AGAINST_OBJECT",
    "SUPPORTED_BY_FURNITURE",
    "STANDING_BENDING_OR_CROUCHING",
    "UNCERTAIN_OR_OCCLUDED",
]

SAFE_CLASSES: FrozenSet[str] = frozenset({
    "SUPPORTED_BY_FURNITURE",
    "STANDING_BENDING_OR_CROUCHING",
})


class FallSceneVerdict(BaseModel):
    """
    Minimal-entropy XGrammar FSM contract emitted AFTER `</think>`.
    Native Chain-of-Thought executes inside the `qwen3` reasoning channel rather than
    inside a constrained JSON string field, cutting JSON decode to ~26-32 tokens (~130ms).
    """

    scene_class: SceneClassLiteral = Field(
        ...,
        description="Mutually exclusive physical-support classification of the person in the scene.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Calibrated confidence in scene_class between 0.0 and 1.0.",
    )


def get_verdict_json_schema() -> dict:
    return FallSceneVerdict.model_json_schema()


def is_safe_scene(
    scene_class: str,
    confidence: float,
    min_safe_confidence: float = MIN_SAFE_CONFIDENCE,
) -> bool:
    """
    Fail-closed policy boundary: ONLY an explicit SAFE physical-support class meeting
    `min_safe_confidence` suppresses a Stage-1 fall alert. Any floor/collapse/uncertain
    class or low-confidence safe prediction defaults to FALL_CONFIRMED.
    """
    return scene_class in SAFE_CLASSES and float(confidence) >= min_safe_confidence


def build_fall_verifier_system_prompt() -> str:
    """Validated `shading_full` 5-class MECE spatial-support prompt (100% 3-seed recall)."""
    return (
        "You are an objective indoor-scene spatial support classifier for elderly fall safety.\n"
        "PRIVACY NOTE: For full-body privacy, the person's head/face is covered by a solid opaque "
        "slate-blue oval and their body silhouette is desaturated grayscale with smooth blur "
        "(preserving 3D shading and furniture contact edges). The surrounding room, sofas, beds, "
        "and floor are unmodified full-color RGB.\n"
        "(Note: In rare low-light/occluded frames where edge segmentation missed, the person may appear unmasked.)\n\n"
        "First locate WHERE the person (or masked silhouette/head) sits in 3D space and identify WHAT "
        "PHYSICAL SURFACE bears their body weight. Ignore separate items elsewhere on the floor "
        "(such as a cane, slippers, or scattered papers) if they are not underneath the person.\n\n"
        "Choose EXACTLY ONE mutually exclusive `scene_class`:\n"
        "1. LYING_ON_FLOOR: The person's torso, full body, or a partially visible fallen head/limb "
        "is resting directly on the floor, carpet, rug, or a thin mat/crash pad laid directly on the floor.\n"
        "2. COLLAPSED_AGAINST_OBJECT: The person is slumped or collapsed awkwardly against a wall, "
        "table leg, or furniture base in an uncontrolled posture (not seated normally).\n"
        "3. SUPPORTED_BY_FURNITURE: The person is seated, leaning/transitioning on a bed edge, "
        "reclining, or lying horizontally ON TOP of elevated furniture (sofa, couch, bed, folding cot, "
        "armchair, or dining chair).\n"
        "4. STANDING_BENDING_OR_CROUCHING: Controlled active posture with feet bearing weight on the "
        "floor and torso held off the floor—standing, walking, leaning over a table, bending down, "
        "or crouching/squatting with feet planted.\n"
        "5. UNCERTAIN_OR_OCCLUDED: No person is discernible, or ambiguity prevents verifying what supports the body.\n\n"
        "Reason carefully about 3D spatial support, then output ONLY a JSON object with `scene_class` and `confidence`."
    )