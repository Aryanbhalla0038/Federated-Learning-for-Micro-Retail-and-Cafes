# Publishing Guide

## 1) Publish Repository

1. Create a new GitHub repository.
2. Push this project root to the repository.
3. Create a GitHub Release (for example, v0.1.0).

## 2) Publish Python Package to PyPI

This project includes [publish workflow](../.github/workflows/publish.yml) that publishes on GitHub Release events using PyPI Trusted Publishing.

### One-time setup

1. Create a project on PyPI with the package name `chat2stock`.
2. In PyPI project settings, configure Trusted Publisher for this GitHub repository and the workflow file `.github/workflows/publish.yml`.
3. Ensure your package metadata in `pyproject.toml` is updated (author, version, description).

### Release flow

1. Update version in `pyproject.toml`.
2. Commit and push.
3. Create a GitHub Release tag.
4. GitHub Actions builds and publishes automatically.

## 3) Suggested Open-Science Extras

1. Add anonymized benchmark dataset under `data/benchmark/`.
2. Add experiment scripts for extraction and forecast metrics.
3. Add a model card or data card in `docs/`.
