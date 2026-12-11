# Releasing

Versions follow [Semantic Versioning](https://semver.org/). A newly supported model is a minor release (1.1.0), a fix
that leaves the maps unchanged is a patch release (1.0.1).

## Adding a model

1. Add the checkpoint to `SUPPORTED_MODELS` in `wish/models.py`, with `since` set to the upcoming version. A model of a
   new architecture family also needs an `_Architecture` subclass and an entry in `_family` and `_ARCHITECTURES`.
2. Run `wish-demo --model <checkpoint>` on a GPU and check the maps.
3. Add the model to the table in `README.md` and to `CHANGELOG.md`.

## Publishing

1. Set `__version__` in `wish/__init__.py` and date the entry in `CHANGELOG.md`.
2. Run `pytest` and commit.
3. Tag the commit as `v<version>`, push the tag and publish a GitHub release from it. The `publish` workflow builds the
   package and uploads it to PyPI. It fails if the tag does not match `__version__`.

One-time setup: on PyPI, add a trusted publisher for the project `wish-vlm` with owner `Karim-Wahba`, repository
`WISH`, workflow `publish.yml` and environment `pypi`, and create the `pypi` environment in the GitHub repository
settings.
