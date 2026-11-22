"""Stub: transformers' SmolVLM processor imports num2words for video prompts only.
SmolVLA never uses that path, so we avoid installing a package into the robot's venv."""


def num2words(n, **kwargs):
    return str(n)
