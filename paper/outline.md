# Paper Outline

## Title

When More Latent Imagination Hurts: Best-of-N Inference Laws for JEPA-Style World-Model Planning

## Subtitle

Selection Pressure, Rank Distortion, and Tail Calibration in Latent Space

## Central Claim

Best-of-N latent planning can amplify representation-space rank errors: as `N` grows, the best-looking JEPA latent future can become worse or no better in real utility, while risk-sensitive selected-tail calibration and value-shaped scoring can repair the selected tail in the controlled toy settings audited here.

## Structure

1. Introduction: latent world models make planning cheap, but planning is a ranking problem.
2. Theory: exact finite Best-of-N law for a fixed latent encoder/predictor/scorer/generator stack.
3. Diagnostics: latent-real rank alignment, tail rank correlation, tail uplift, high-N regret, and deployment gates.
4. Experiments: controlled bottleneck, learned/visual/nonlinear JEPA-style shortcuts, multimodal futures, guarded Gymnasium classic control, repair/deployment.
5. Limitations: CPU toy and classic-control evidence, constructed failures, no real robot, no universal training recipe.
