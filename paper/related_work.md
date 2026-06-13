# Related Work Draft

## JEPA And Latent World Models

JEPA-style methods learn predictive representations without requiring pixel reconstruction as the central objective. This project asks how such representations behave when used for planning and selection.

## Energy And Compatibility Scoring

Latent planners often score candidate futures by energy, embedding distance, compatibility, or latent value. We treat all of these as scalar scores by using `S=-E` for energies.

## Model-Based Planning And Trajectory Selection

Sampling candidate action sequences and selecting the best one is common in model-based control. Our contribution is to audit selection in latent representation space rather than explicit state rollout mismatch.

## Inference-Time Candidate Selection

Inference-time candidate selection can improve outcomes when the score ranks real utility correctly. It can also amplify scorer errors in the upper tail.

## Calibration And Rank Preservation

Calibration helps latent planning only when it repairs selected-tail ranking. This differs from average calibration objectives that may not protect the high-score tail.

## Robot World Models And WAMs

Earlier selection-law work studies explicit imagined rollouts and imagined-vs-real dynamics mismatch. This project uses the same finite-pool support machinery but studies latent encoders, latent predictors, latent compatibility, and representation-space rank distortion.
