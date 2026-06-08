# Limitations Draft

The theory audits a fixed candidate generator, representation, predictor, and scorer. It does not show that any JEPA objective learns a good representation by default.

The experiments are CPU toy systems designed to isolate representation-space rank distortion. They are not real-robot evidence, broad robot generalization evidence, or a universal training recipe.

The strongest learned failures use shortcut or decoy target embeddings. That makes the mechanism clean, but it also means the current learned evidence is constructed. The visual experiment uses flattened toy images rather than a nonlinear vision encoder. A stronger future version should add nonlinear learned representations, richer observations, pilot-label sensitivity, and guarded external benchmarks.

Calibration uses pilot real-utility labels. It can repair selected-tail ranking in the toy, but it is not guaranteed to solve latent planning generally.
