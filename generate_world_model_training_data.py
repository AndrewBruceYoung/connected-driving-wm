"""Compatibility entry point for the unified v2 collector.

Prefer ``uv run python -m scripts.collect_data``. This older command is retained
so existing notes using ``python generate_world_model_training_data.py`` still
work with the new multi-driver, multimodal, decomposed-reward dataset.
"""

from scripts.collect_data import main


if __name__ == "__main__":
    main()
