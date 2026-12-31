# Configuration identities

`experiment.toml` is the original **historical Spider proposal**. Its access
status and proposed hyperparameters describe that earlier planning state.
It is preserved unchanged and is not consumed as an MLX-LM configuration.

The realized MASSIVE experiments are recorded separately:

- M12: `docs/m12-nlu.md` and `runs/massive-nlu-pilot-20261111/`.
- M13: `docs/m13-nlu.md`, `evidence/m13-nlu-results-20261119.md` and
  `runs/massive-nlu-m13-20261117/`. The selected adapter configuration is
  `training/checkpoints/step-01440/adapter_config.json` inside that run.
- M14: `runs/massive-nlu-final-20261119/manifest.json` freezes the selected
  model, adapter, prompt, generation and scoring identities. The final result
  is documented in `evidence/m14-final-results-20261120.md`.

Run directories and trained assets are supplied separately from Git, except
for six explicitly tracked historical recovery/launch scripts. No historical
configuration grants permission to start another experiment.
