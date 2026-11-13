# AudioTruth - Model Evaluation & Calibration

This document outlines the evaluation framework, metrics, and calibration procedures for AudioTruth models.

---

## 1. Why Standard Accuracy is Insufficient

Accuracy alone is a dangerous metric in synthetic speech detection because:
1. **Class Imbalance**: Real-world evaluation sets often have unequal distributions of bona fide vs. spoof audio.
2. **Asymmetric Error Costs**: False alarms (classifying genuine human speech as a deepfake) can harm reputation and speech freedom, while missed detections (classifying deepfakes as genuine) can cause fraud.
3. **Overconfidence**: Neural networks often output high confidence probabilities ($p > 0.99$) even on out-of-distribution audio.

---

## 2. Evaluation Metrics

### 2.1 Equal Error Rate (EER)
EER is the standard benchmark metric in speech biometrics and anti-spoofing (ASVspoof).
- **False Acceptance Rate (FAR)**: Proportion of spoofed audio incorrectly classified as human.
- **False Rejection Rate (FRR)**: Proportion of genuine human audio incorrectly classified as spoof.
- **EER Point**: The threshold $\tau$ at which:
$$\text{FAR}(\tau) = \text{FRR}(\tau)$$

Lower EER indicates better separation between human and synthetic distributions.

### 2.2 Area Under the ROC Curve (ROC-AUC)
Evaluates classifier discriminative ability across all possible operating thresholds, independent of class priors. Target: $> 0.95$ on speaker-disjoint test sets.

### 2.3 Brier Score (Calibration Metric)
Measures the mean squared difference between predicted probabilities and actual binary outcomes:
$$\text{BS} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2$$
A lower Brier score confirms that a reported probability of $0.80$ corresponds to an empirical accuracy of approximately $80\%$.

---

## 3. Probability Calibration

Raw model logits are calibrated using **Platt Scaling** (Logistic regression on validation logits) or **Isotonic Regression**:
$$\hat{p} = \sigma(a \cdot z + b)$$
Where $z$ is the raw model logit and $a, b$ are learned on an independent validation set (never on the training or test set).

---

## 4. Inconclusive Decision Logic

AudioTruth maps calibrated probabilities $\hat{p} = P(\text{AI\_GENERATED} \mid x)$ to final verdicts using an explicit uncertainty margin:

- If Signal Quality Assessment (SQA) flags fail $\rightarrow$ **`INCONCLUSIVE`**
- If $\hat{p} \ge \tau_{\text{high}}$ (e.g. $0.80$) $\rightarrow$ **`AI_GENERATED`**
- If $\hat{p} \le \tau_{\text{low}}$ (e.g. $0.20$) $\rightarrow$ **`HUMAN_RECORDED`**
- If $\tau_{\text{low}} < \hat{p} < \tau_{\text{high}}$ (e.g. between $0.20$ and $0.80$) $\rightarrow$ **`INCONCLUSIVE`**

This ensures that borderline or uncertain audio is never falsely declared genuine or synthetic.
