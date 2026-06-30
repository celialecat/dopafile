# dopafile -- Research Roadmap

## Phase 1: Foundation (current)

- [x] Tribe V2 integration for brain-response prediction
- [x] ROI-weighted engagement scoring with calibration
- [x] Modality-specific encoders (SigLIP, ModernBERT, CLAP)
- [x] Heuristic optimisation per modality
- [x] ROI-based explainability
- [x] Web API and UI
- [x] Unit test suite

## Phase 2: Advanced Optimisation

- [ ] **Bayesian optimisation** for continuous image parameters
      (brightness, contrast, saturation, crop position).  Use
      Gaussian Process surrogate with Expected Improvement
      acquisition.
- [ ] **Gradient-based latent optimisation** with perceptual
      regularisation (LPIPS loss) to prevent adversarial artefacts.
- [ ] **Diffusion-based image editing** via InstructPix2Pix or
      SDXL-Inpainting, conditioned on textual descriptions derived
      from the explainability module.
- [ ] **RL-based video editing** -- train a PPO agent whose reward
      is the engagement delta, with actions = {cut, insert B-roll,
      add text overlay, re-order scenes}.

## Phase 3: Full Attribution

- [ ] **Grad-CAM** over the Tribe V2 Transformer encoder to
      localise spatial and temporal contributions.
- [ ] **Integrated Gradients** from a zero-baseline to the input
      embedding, satisfying completeness.
- [ ] **KernelSHAP** for segment-level (sentence, image patch,
      audio window) attribution.
- [ ] **Attention rollout** -- aggregate multi-head self-attention
      maps from the Tribe V2 Transformer across layers.

## Phase 4: Training and Calibration

- [ ] **Preference calibration dataset** -- collect human A/B
      preference judgements on diverse content and calibrate the
      engagement score against them.
- [ ] **Fine-tuning Tribe V2** on engagement-labelled data (click-
      through rates, watch time, like ratios) to create a
      specialised engagement head.
- [ ] **Uncertainty quantification** -- train a deep ensemble or
      MC-Dropout variant of Tribe V2 to produce calibrated
      uncertainty intervals.

## Phase 5: Multimodal Fusion

- [ ] **Cross-modal fusion** -- design a fusion Transformer that
      combines the dopafile encoder embeddings (SigLIP, ModernBERT,
      CLAP) into a single multimodal token before projection into
      Tribe V2's input space.  This enables analysing combined
      content (e.g. an Instagram post = image + caption + audio).
- [ ] **New modalities** -- 3D objects, VR scenes, haptic signals.

## Phase 6: Evaluation at Scale

- [ ] **Correlation with human ratings** -- A/B tests on social
      media content with real engagement metrics.
- [ ] **Ranking accuracy** -- Kendall's tau between predicted
      ranking and true engagement ranking.
- [ ] **Calibration curves** -- reliability diagrams showing
      predicted vs. observed engagement.
- [ ] **Robustness** -- test across demographics, cultures, and
      content genres.
- [ ] **User study** -- qualitative evaluation of optimisation
      proposals by content creators and marketers.

---

## Scientific Discussion

### Limitations

1. **Model proxy, not direct measurement.**  Tribe V2 predicts fMRI
   BOLD responses, which are a hemodynamic proxy for neural activity
   with ~5 s temporal lag and ~2 mm spatial resolution.  The engagement
   score is therefore a model's prediction of a proxy, not a direct
   measure of subjective experience.

2. **Population average.**  Tribe V2's "average subject" model does
   not capture individual differences in preference, attention, or
   reward sensitivity.  The score may not generalise to specific
   individuals or demographics.

3. **Content bias.**  The model was trained on naturalistic stimuli
   (movies, podcasts, audiobooks).  Performance on highly stylised or
   domain-specific content (medical imaging, abstract art, code) is
   untested and likely degraded.

4. **Optimisation validity.**  The predicted engagement delta of
   each proposal is a heuristic estimate, not a validated prediction.
   It should be interpreted as directional guidance, not a guarantee.

5. **Temporal resolution.**  fMRI has poor temporal resolution (~1 s
   per TR).  Sub-second engagement dynamics (e.g. the exact cut point
   in a video) cannot be resolved.

### Ethical Considerations

1. **Not a dopamine meter.**  The score does not measure dopamine,
   pleasure, or addiction potential.  It is a model-derived metric
   correlated with neural responses in regions associated with
   engagement and reward processing.  Marketing this as a "dopamine
   score" would be scientifically misleading.

2. **Manipulation risk.**  Any tool that optimises for engagement
   risks being used to create manipulative or addictive content.
   Users should be reminded that ethical content creation balances
   engagement with authenticity, truthfulness, and user wellbeing.

3. **Bias amplification.**  If the training data reflects cultural
   biases (e.g. Western-centric visual preferences), the model may
   unfairly rank content from underrepresented cultures as less
   engaging.

4. **Consent and privacy.**  The underlying fMRI data used to train
   Tribe V2 was collected from consenting participants in research
   settings.  dopafile does not collect or process user brain data.

5. **Dual use.**  The system is intended as a research platform.
   Deploying it for high-stakes decisions (hiring, credit scoring,
   political messaging) is explicitly discouraged.
