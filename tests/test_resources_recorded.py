"""Config model IDs and pinned revisions must be documented in RESOURCES.md."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _models(node):
    """Yield model IDs with their sibling revision from nested YAML values."""
    if isinstance(node, dict):
        if "model_id" in node:
            yield node["model_id"], node.get("revision")
        for value in node.values():
            yield from _models(value)
    elif isinstance(node, list):
        for value in node:
            yield from _models(value)


def test_config_models_are_recorded():
    rows = [
        line
        for line in (ROOT / "docs/RESOURCES.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("|")
    ]
    errors = []
    model_count = 0
    configs = sorted(
        path
        for path in (ROOT / "configs").rglob("*")
        if path.suffix in {".yaml", ".yml"} and path.is_file()
    )
    assert configs, "No YAML configs found"
    for path in configs:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for model_id, revision in _models(data):
            model_count += 1
            # Match a complete ID and its revision in the same resource table row.
            matching = [row for row in rows if f"`{model_id}`" in row]
            location = path.relative_to(ROOT)
            if not matching:
                errors.append(f"{location}: {model_id} is missing from RESOURCES.md")
            elif revision is not None and not any(f"`{revision[:12]}`" in row for row in matching):
                errors.append(
                    f"{location}: {model_id} revision {revision[:12]} is missing from RESOURCES.md"
                )
    assert model_count, "No model_id entries found in configs"
    assert not errors, "\n".join(errors)
