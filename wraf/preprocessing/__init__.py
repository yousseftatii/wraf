"""WRAF-side dataset preprocessing adapters.

Kept separate from the target repo's own ``preprocessing/`` scripts: WRAF never
edits the target repo, but some raw datasets are laid out differently from what
the vendored scripts assume. These adapters produce the *same* h5 format the
target repo's dataset loaders expect, so training and the standalone
experiments consume them unchanged.
"""
