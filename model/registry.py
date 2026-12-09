#!/usr/bin/env python3
"""
Model Versioning and Metadata Registry for VJ Assist AI.

Provides versioned artifact tracking with safe activation, atomic updates,
and persistence. The existing Day 1-5 model is registered as the initial version.
"""

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple


# Registry file path
REGISTRY_DIR = Path(__file__).parent.parent / "metadata"
REGISTRY_FILE = REGISTRY_DIR / "registry.json"


def _ensure_registry_dir() -> None:
    """Ensure the metadata directory exists."""
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)


def _load_registry() -> Dict[str, Any]:
    """Load the registry from disk. Returns empty registry if not found."""
    if REGISTRY_FILE.exists():
        try:
            with open(REGISTRY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {"registry_version": "1.0", "active_version_id": None, "versions": {}}
    return {"registry_version": "1.0", "active_version_id": None, "versions": {}}


def _save_registry(registry: Dict[str, Any]) -> None:
    """Atomically save the registry to disk using write-temp-rename pattern."""
    _ensure_registry_dir()
    temp_file = REGISTRY_FILE.with_suffix('.json.tmp')
    try:
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(registry, f, indent=2)
        os.replace(temp_file, REGISTRY_FILE)
    except IOError:
        # Fallback: direct write if atomic write fails
        with open(REGISTRY_FILE, 'w', encoding='utf-8') as f:
            json.dump(registry, f, indent=2)


def _generate_version_id() -> str:
    """Generate a unique version ID."""
    timestamp = datetime.now(timezone.utc).isoformat()
    unique_part = str(uuid.uuid4())[:8]
    return f"v_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{unique_part}"


def get_active_version() -> Optional[Dict[str, Any]]:
    """Retrieve the currently active version from the registry.

    Returns:
        Dict with version info, or None if no active version set.
    """
    registry = _load_registry()
    active_id = registry.get("active_version_id")
    if active_id and active_id in registry.get("versions", {}):
        return registry["versions"][active_id]
    return None


def list_versions() -> List[Dict[str, Any]]:
    """List all registered model versions.

    Returns:
        List of version info dicts, most recently added first.
    """
    registry = _load_registry()
    versions = list(registry.get("versions", {}).values())
    # Sort by created_at descending (most recent first)
    versions.sort(key=lambda v: v.get("created_at", ""), reverse=True)
    return versions


def get_version(version_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a specific version by ID.

    Args:
        version_id: The version identifier (e.g., "v1_day3_ml_pipeline")

    Returns:
        Dict with version info, or None if not found.
    """
    registry = _load_registry()
    return registry.get("versions", {}).get(version_id)


def register_version(
    model_artifact_path: str,
    vectorizer_artifact_path: str,
    classes_path: str,
    dataset_version: str = "unknown",
    metrics_summary: Optional[Dict[str, Any]] = None,
    training_time: str = "unknown",
    source: str = "unknown",
    notes: Optional[str] = None
) -> Dict[str, Any]:
    """Register a new model version in the registry.

    Validates that artifact paths exist before registering.

    Args:
        model_artifact_path: Path to the trained model .pkl file
        vectorizer_artifact_path: Path to the vectorizer .pkl file
        classes_path: Path to the classes .json file
        dataset_version: Version string of the dataset used for training
        metrics_summary: Dict with metrics (macro_f1, accuracy, per_category, etc.)
        training_time: Human-readable training duration or "unknown"
        source: Identifier for where this version came from
        notes: Optional free-text notes

    Returns:
        The newly created version dict

    Raises:
        FileNotFoundError: If any required artifact path does not exist
    """
    # Validate artifact paths exist
    for path_label, path in [
        ("model_artifact_path", model_artifact_path),
        ("vectorizer_artifact_path", vectorizer_artifact_path),
        ("classes_path", classes_path)
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path_label} '{path}' does not exist. "
                "Cannot register version without valid artifact paths."
            )

    registry = _load_registry()

    # Generate new version ID
    version_id = _generate_version_id()

    # Ensure only one active version - if this is the first version or explicitly activating,
    # set as active; otherwise maintain existing active state
    currently_active = registry.get("active_version_id")

    new_version = {
        "version_id": version_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training_time": training_time,
        "dataset_version": dataset_version,
        "metrics_summary": metrics_summary if metrics_summary is not None else {"macro_f1": "unknown", "accuracy": "unknown", "per_category": {}},
        "model_artifact_path": model_artifact_path,
        "vectorizer_artifact_path": vectorizer_artifact_path,
        "classes_path": classes_path,
        "active": False,  # Will be set to true below if making active
        "source": source,
        "notes": notes
    }

    # If there's currently an active version and this isn't meant to replace it,
    # mark the new version as inactive and keep existing active
    if currently_active and currently_active in registry.get("versions", {}):
        # New version starts inactive; keep existing active
        new_version["active"] = False
    else:
        # No current active, or this is the initial registration - make it active
        new_version["active"] = True

    registry["versions"][version_id] = new_version

    # Set as active if no version was previously active
    if currently_active is None:
        registry["active_version_id"] = version_id
    elif currently_active not in registry.get("versions", {}):
        # Previous active version was lost/removed; make this one active
        registry["active_version_id"] = version_id

    _save_registry(registry)
    return new_version


def activate_version(version_id: str) -> Tuple[bool, str]:
    """Activate a specific model version.

    Only one version can be active at a time. Validates that artifact paths
    exist before activation.

    Args:
        version_id: The version identifier to activate

    Returns:
        Tuple of (success: bool, message: str)
        - success=True: Version activated successfully
        - success=False: Failed to activate (version not found, paths invalid)
    """
    # First, check if version exists
    version = get_version(version_id)
    if version is None:
        return False, f"Version '{version_id}' not found in registry."

    # Validate artifact paths exist
    model_path = version.get("model_artifact_path", "")
    vectorizer_path = version.get("vectorizer_artifact_path", "")
    classes_path = version.get("classes_path", "")

    for path, label in [(model_path, "model"), (vectorizer_path, "vectorizer"), (classes_path, "classes")]:
        if path and not os.path.exists(path):
            return False, f"{label} artifact path '{path}' does not exist. Cannot activate version with missing artifacts."

    registry = _load_registry()

    # Deactivate all current versions
    for vid, v in registry.get("versions", {}).items():
        v["active"] = False

    # Activate the selected version
    registry["active_version_id"] = version_id
    version["active"] = True

    # Update the version in registry
    registry["versions"][version_id] = version

    _save_registry(registry)

    return True, f"Version '{version_id}' activated successfully."


def revert_to_active() -> Tuple[bool, str]:
    """Revert prediction layer to the currently active version.

    Used after a failed activation or when needing to return to the
    previously active model.

    Returns:
        Tuple of (success: bool, message: str)
    """
    active = get_active_version()
    if active is None:
        return False, "No active version found in registry."

    # Verify artifact paths still exist
    model_path = active.get("model_artifact_path", "")
    vectorizer_path = active.get("vectorizer_artifact_path", "")
    classes_path = active.get("classes_path", "")

    for path in [model_path, vectorizer_path, classes_path]:
        if path and not os.path.exists(path):
            return False, f"Artifact path '{path}' for active version does not exist."

    return True, f"Currently active version '{active['version_id']}' is verified and ready."


def delete_version(version_id: str) -> Tuple[bool, str]:
    """Delete a version from the registry.

    Cannot delete the currently active version. Cannot delete the last version
    if it would leave no versions in the registry.

    Args:
        version_id: The version identifier to delete

    Returns:
        Tuple of (success: bool, message: str)
    """
    registry = _load_registry()

    # Cannot delete the active version
    active_id = registry.get("active_version_id")
    if version_id == active_id:
        return False, f"Cannot delete active version '{version_id}'. Deactivate it first."

    # Cannot delete if it would leave no versions
    if len(registry.get("versions", {})) <= 1:
        return False, f"Cannot delete version '{version_id}': would leave no versions in registry."

    if version_id not in registry.get("versions", {}):
        return False, f"Version '{version_id}' not found in registry."

    del registry["versions"][version_id]

    # If the deleted version was the active one, clear active_version_id
    if active_id == version_id:
        registry["active_version_id"] = None

    _save_registry(registry)
    return True, f"Version '{version_id}' deleted successfully."


def validate_artifact_paths(version_id: str) -> Tuple[bool, List[str]]:
    """Validate that all artifact paths for a version exist.

    Args:
        version_id: The version identifier to validate

    Returns:
        Tuple of (all_valid: bool, missing_paths: list)
    """
    version = get_version(version_id)
    if version is None:
        return False, [f"Version '{version_id}' not found in registry."]

    missing = []
    for path_key, path in [
        ("model_artifact_path", version.get("model_artifact_path", "")),
        ("vectorizer_artifact_path", version.get("vectorizer_artifact_path", "")),
        ("classes_path", version.get("classes_path", ""))
    ]:
        if path and not os.path.exists(path):
            missing.append(f"{path_key}: '{path}'")

    all_valid = len(missing) == 0
    return all_valid, missing


# Convenience function for the prediction layer
def get_model_artifact_path() -> str:
    """Get the model artifact path for the currently active version.

    Returns:
        Path string for the active version's model artifact.
    """
    active = get_active_version()
    if active:
        return active.get("model_artifact_path", "artifacts/trained_model.pkl")
    # Fallback to default
    return "artifacts/trained_model.pkl"


def get_vectorizer_artifact_path() -> str:
    """Get the vectorizer artifact path for the currently active version.

    Returns:
        Path string for the active version's vectorizer artifact.
    """
    active = get_active_version()
    if active:
        return active.get("vectorizer_artifact_path", "artifacts/vectorizer.pkl")
    # Fallback to default
    return "artifacts/vectorizer.pkl"


def get_classes_path() -> str:
    """Get the classes path for the currently active version.

    Returns:
        Path string for the active version's classes file.
    """
    active = get_active_version()
    if active:
        return active.get("classes_path", "artifacts/classes.json")
    # Fallback to default
    return "artifacts/classes.json"


def reset_to_defaults() -> Dict[str, Any]:
    """Reset the registry to only the default Day 1-5 model version.

    This preserves the current artifacts in artifacts/ and registers them
    as the initial version, clearing any other versions.

    Returns:
        The reset registry state.
    """
    registry = {
        "registry_version": "1.0",
        "active_version_id": "v1_day3_ml_pipeline",
        "versions": {
            "v1_day3_ml_pipeline": {
                "version_id": "v1_day3_ml_pipeline",
                "created_at": "2026-12-09T00:00:00Z",
                "training_time": "unknown",
                "dataset_version": "unknown",
                "metrics_summary": {
                    "macro_f1": "unknown",
                    "accuracy": "unknown",
                    "per_category": {}
                },
                "model_artifact_path": "artifacts/trained_model.pkl",
                "vectorizer_artifact_path": "artifacts/vectorizer.pkl",
                "classes_path": "artifacts/classes.json",
                "active": True,
                "source": "day3_ml_pipeline_day6_phase3",
                "notes": "Initial registration - Day 3 ML Pipeline model from VJ Assist AI project, preserved from Phase 3"
            }
        },
        "total_versions": 1
    }
    _save_registry(registry)
    return registry


# Backward compatibility: allow importing individual functions
__all__ = [
    "get_active_version",
    "list_versions",
    "get_version",
    "register_version",
    "activate_version",
    "revert_to_active",
    "delete_version",
    "validate_artifact_paths",
    "get_model_artifact_path",
    "get_vectorizer_artifact_path",
    "get_classes_path",
    "reset_to_defaults"
]