# Deployment

MVP is a Python package + CLI. “Deployment” means packaging and release discipline.

## Build/Release Shape

- Build artifacts: wheel + sdist
- Versioning: SemVer
- Release: Git tags + GitHub Releases (or PyPI once stable)

## Environments

- Local dev (CPU JAX)
- Optional GPU builds depending on user environment (documented, not shipped as binaries)

