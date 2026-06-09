# Limitations Draft

The theory audits a fixed candidate generator, representation, predictor, and scorer. It does not show that any JEPA objective learns a good representation by default.

Most experiments are CPU toy systems designed to isolate representation-space rank distortion. The guarded external benchmark is limited to Gymnasium classic control. These artifacts are not real-robot evidence, Fetch/Meta-World evidence, broad robot generalization evidence, or a universal training recipe.

The strongest learned failures use shortcut or decoy target embeddings. That makes the mechanism clean, but it also means the current learned evidence is constructed. The nonlinear visual experiment and pilot-budget scorecard strengthen the artifact set, but richer observations, less constructed targets, and harder external benchmarks remain future work.

Calibration uses pilot real-utility labels. The no-value safe scorer removes the value-shaped feature channel but still depends on pilot labels. The full safe scorer also uses bootstrap uncertainty, a pilot false-positive penalty, and, in controlled settings, a value-shaped feature channel. These repairs are not guaranteed to solve latent planning generally.

Value-shaped scoring should be read as a best-case representation baseline. When a safe scorer nearly closes the oracle gap because it can use that feature channel, the supported claim is about controlled mechanism repair, not about a universally deployable latent planner.
