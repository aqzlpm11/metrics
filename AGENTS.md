# Agent guide

- Install with `python -m pip install -e .`. Run `python -m unittest discover -s tests -v` before committing.
- For same-text speech, run `python -m speech_metrics prosody ref.wav candidate.wav`. Parse stdout as JSON. Prefer f0_centered_rmse for pitch shape and amplitude independent of register. Lower is better.
- Use `python -m speech_metrics list` for direction and unit metadata. For batch jobs, pass a JSONL manifest to the batch subcommand, check its exit status and handle error rows. Paths are relative to the manifest.
- For new metric families, keep the public API and CLI keys stable. Add tests using synthetic fixtures. Describe units, direction, alignment and failure modes in README.md. Keep unrelated dependencies optional.
- Do not commit recordings, private paths, credentials, personal ratings, model weights or build output. For future learned metrics, document licensing and supply an explicit download script with a pinned source and checksum. Keep downloads out of import and scoring paths.
