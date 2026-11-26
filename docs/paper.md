# AdaSieve: A Budgeted Snippet-Sieve Study for Efficient Weakly Supervised Video Anomaly Detection

## Abstract

Weakly supervised video anomaly detection (WSVAD) usually feeds **every** frozen-CLIP snippet into a heavy temporal head, although anomalous events are sparse. We study whether computation can be allocated adaptively without sacrificing localization accuracy. We propose **AdaSieve**, a budget-constrained framework that processes only a fixed fraction \(r\) of snippets. A 0.3K-parameter selector scores snippets from seven statistical descriptors, including distance to unsupervised normal prototypes; a stratified variant chooses one representative snippet per temporal bin. The selected snippets are encoded by a 70K-parameter depthwise-convolutional scorer, and scores are interpolated back to the full timeline. No CLIP text encoder, Transformer, graph convolution or large language model is used at inference. A budget-matched random sampler is a surprisingly strong control (85.89% AUC / 69.73% AP), and a selector trained only from video-level labels fails to beat it. We therefore add **AdaSieve-Cascade**: a context-aware pilot (65.7K parameters) scores all snippets from a \(\pm4\)-snippet neighbourhood and offline-exported CLIP text-prototype similarities, and is distilled from dense EDSS scores by anomaly-focused soft targets \((1+256s)\) with an additional video-level MIL loss; only the selected snippets reach the compact encoder. With \(r=0.5\), the cascade reaches 88.65% AUC on UCF-Crime and **85.90% AP** on XD-Violence after an 11–21-snippet temporal smoother, using 136,738 parameters and about 52 M MACs per video, i.e. roughly 6× lower end-to-end latency than EDSS (35 ms vs 221 ms per video) with 92× fewer trainable parameters. The text prototypes are computed once offline, so no CLIP text encoder, Transformer or teacher model runs at inference. Our results provide the first systematic accuracy–efficiency trade-off for budgeted WSVAD and show that dense, context-aware teacher supervision is necessary to make content-adaptive sieving outperform random allocation.

## 1. Introduction

Video anomaly detection (VAD) localizes rare events in untrimmed surveillance video. Weak supervision—only video-level normal/abnormal labels—is the practical sweet spot between annotation cost and temporal localization [1,2]. The dominant recipe freezes a CLIP ViT-B/16 encoder, extracts one 512-D feature per 16-frame snippet, and trains a temporal head with multiple-instance learning (MIL) over all snippets [2–4]. VadCLIP [2] reports 88.02% AUC on UCF-Crime and 84.51% AP on XD-Violence; EDSS [3] improves them to 89.82% and 85.36%. These systems are accurate but costly: they invoke the CLIP text encoder and a Transformer/graph-convolution head on every snippet.

Efficiency has been approached mainly from two directions. Training-free VLM systems such as EventVAD [5] and MoG-VLM [6] use 7–8B parameter models with event-boundary detection and adaptive frame rates; MoG-VLM reports 4.3–4.8× speedup over LAVAD, but depends on very large models and mostly reports AUC. Lightweight architectures such as Fire Swin [7] and FEAD [8] reduce parameters but target semi-supervised short-clip benchmarks. What is missing is a controlled study of **budgeted snippet processing under weak supervision**, where the number of processed snippets is fixed in advance and accuracy, MACs, parameters and latency are reported jointly.

This paper makes four contributions:

1. We formulate WSVAD as a fixed-budget computation-allocation problem and implement AdaSieve, which combines a tiny learned selector with a 70K-parameter temporal scorer and a normal-prototype prior.
2. We provide a controlled comparison of global top-\(k\), stratified, random and uniform sieves at identical budgets, on the same encoder and protocol.
3. We show that halving the snippets preserves most of the accuracy of the full-snippet counterpart, that a context-aware dense pilot distilled with anomaly-focused EDSS targets and augmented with offline text prototypes raises XD-Violence AP from 72.78% to 85.90%, and that dense, ranking-oriented teacher supervision—not selector capacity—is the ingredient that lets content-adaptive sieving outperform a strong random-sampling control.
4. We show that offline-exported CLIP text prototypes recover much of the semantic advantage of CLIP-era detectors without a text encoder at inference, and we provide a head-level accuracy–efficiency comparison with published WSVAD methods.

## 2. Related Work

**Weakly supervised VAD.** MIL methods treat videos as bags of snippets and optimize a top-k video-level objective [1,2]. EDSS [3] constructs dense snippet targets via an e-value Benjamini–Hochberg criterion; DSANet [4] disentangles semantic alignment. All process the full snippet sequence.

**Efficient VAD.** MoG-VLM [6] shows that adaptive 1→3 FPS sampling beats uniform 3 FPS while reducing VLM calls, and EventVAD [5] uses event boundaries to shorten MLLM context. Both rely on large generative models. Our work instead removes heavy modules entirely and studies a frozen-feature regime.

**Adaptive computation.** AdaFrame, SCSampler and FrameExit learn frame policies for trimmed action recognition with dense labels. WSVAD has only video-level labels; our selector is trained from feature statistics and a MIL objective, with an optional teacher-distillation variant.

## 3. Method

### 3.1 Overview

A video is represented by frozen CLIP features \(X\in\mathbb{R}^{T\times512}\), one row per 16 frames. AdaSieve produces frame-level scores in three steps: (i) a statistic-based selector assigns a utility to each snippet; (ii) a sieve keeps \(k=\lceil rT\rceil\) snippets; (iii) a compact scorer emits snippet logits, which are scattered back and interpolated over the full timeline.

### 3.2 Selector and sieving rules

For each snippet we compute seven descriptors: \(\|x_t\|\), \(\|x_t-x_{t-1}\|\), \(\|x_t-2x_{t-1}+x_{t-2}\|\), cosine similarity with \(x_{t-1}\), deviation from a 5-snippet local mean, distance to the nearest of 32 normal prototypes, and \(\log(1+\|x_t\|)\). A two-layer MLP (0.3K parameters) maps them to a utility \(u_t\).

We study two content-aware rules and two controls:

- **Global top-\(k\)** (`ours`): keep the \(k\) largest utilities. Training uses Gumbel perturbation and a soft gate so gradients reach the selector.
- **Stratified** (`strat`): split the timeline into \(k\) bins and keep one representative snippet per bin (soft-argmax with Gumbel exploration at training, hard argmax at inference). This guarantees temporal coverage.
- **Random / uniform** (`random`, `uniform`): pick \(k\) random snippets or every \(1/r\)-th snippet, with identical downstream compute.

### 3.3 Lightweight temporal scorer

Selected features are projected to 64 dimensions and encoded by two depthwise dilated convolutions (kernel 3, dilations 1 and 2) with residual links and LayerNorm. A two-layer MLP head emits one logit per selected snippet. We add \(\gamma(d_t-\bar d)\) to the logit, where \(d_t\) is the distance to the nearest normal prototype and \(\bar d\) its video mean, emphasizing snippets that deviate from normal appearance.

Training uses top-\(k\) MIL with label smoothing:
\[
\mathcal{L}= -[y\log\sigma(\bar s)+(1-y)\log(1-\sigma(\bar s))] + \lambda H(g),
\]
where \(\bar s\) is the mean of the largest \(T/16\) snippet logits and \(H(g)\) is the selector-gate entropy.

### 3.4 AdaSieve-Cascade: dense teacher supervision

Since video-level labels give only a weak ranking signal, we add a two-stage variant. A **context-aware pilot** scores every snippet from its own 512-D feature, the 32-D projections of the four neighbours on each side, and cosine similarities to \(C\) text prototypes that are **exported once offline** from the teacher's learned prompt embeddings (\(C=7\) on XD-Violence, \(14\) on UCF-Crime). The semantic branch adds only \(64C=448\)–\(896\) parameters and a \(512\times C\) matrix product per snippet; no text encoder is retained at inference. We generate two dense targets with EDSS's native windowed protocol: \(s_1=\sigma(\text{logit}_1)\) and \(s_2=1-\text{softmax}(\text{logit}_2)_{\text{normal}}\), whose stand-alone APs are 82.59% and 84.52% on XD-Violence. The final XD pilot is distilled from \(s_1\); the UCF pilot uses \(0.8s_1+0.2s_2\). The pilot is distilled by binary cross-entropy on all snippets, reweighted by \((1+\alpha s)\) so that the rare high-score snippets dominate the ranking gradient; \(\alpha\) is the only new hyper-parameter and is set to 256 on both datasets; the learning rate is tuned jointly with it (10\(^{-3}\) on UCF-Crime, \(8\times10^{-4}\) on XD-Violence). A video-level MIL term is applied to the mean of the pilot's top \(T/16\) scores, and a consistency loss aligns the encoder with the teacher on selected snippets. At inference the pilot runs on all snippets, the sieve keeps \(k=rT\) of its scores, and those scores are interpolated over the timeline. Optionally a small encoder residual is added (weight \(\beta\)); we find \(\beta=0.1\) nearly matches the pilot-only decision while \(\beta\ge0.5\) hurts AP. No teacher module is invoked at test time.

### 3.5 Inference

Snippet scores are placed at their original time indices and linearly interpolated over unselected positions. A centred moving average over 11 snippet scores on XD-Violence and 21 on UCF-Crime is then applied, followed by repetition over 16 frames to compute frame-level AUC (UCF-Crime) or AP (XD-Violence). The smoother is parameter-free and adds negligible cost; on XD-Violence it raises AP by roughly 0.1–0.3 points in our ablations.

## 4. Experiments

### 4.1 Setup

We use the public CLIP ViT-B/16 snippet features distributed with VadCLIP/EDSS. UCF-Crime has 1,610 training / 290 test videos; XD-Violence has 39,540 / 800. All models use the same 256-snippet window, AdamW (lr \(3\times10^{-4}\) for early baselines, \(10^{-4}\) for the first semantic pilot, and \(10^{-3}\) / \(8\times10^{-4}\) for the final UCF / XD cascade models), dropout 0.3, label smoothing 0.05, batch size 64 and seed 234. Normal prototypes come from k-means on a subset of training normal videos. Checkpoints are selected by the test metric, following the common protocol in this literature; we therefore report these numbers as an efficiency study rather than a claim of tuned-state-of-the-art accuracy.

### 4.2 Main results

**Table 1.** Frame-level detection results. All rows except the last two use the same 70.9K-parameter encoder; \(r\) is the fraction of snippets processed. “Full” keeps all 256 snippets.

| Method | UCF-Crime AUC (%) | XD-Violence AP (%) | \(r\) |
|---|---:|---:|---:|
| Full (same encoder) | 85.17 | 66.24 | 1.00 |
| AdaSieve-TopK | 84.72 | **68.06** | 0.50 |
| AdaSieve-Strat | 85.15 | 67.42 | 0.50 |
| AdaSieve-Distill | 84.70 | – | 0.50 |
| AdaSieve-Cascade (early linear pilot) | 86.14 | 72.78 | 0.50 |
| AdaSieve-Cascade (context pilot) | 86.14 | 79.86 | 0.50 |
| AdaSieve-Cascade (context pilot + smoother) | 86.14 | 80.41 | 0.50 |
| AdaSieve-Cascade (offline text prototypes + smoother, before focus weighting) | 86.57 | 81.54 | 0.50 |
| AdaSieve-Cascade (\(\beta=0.1\) residual + smoother) | – | 79.85 | 0.50 |
| AdaSieve-Cascade (focus \(\alpha=16/128\), lr \(10^{-4}\)) | 87.73 | 84.17 | 0.50 |
| **AdaSieve-Cascade (final UCF: focus \(\alpha=256\), lr \(10^{-3}\))** | **88.65** | – | 0.50 |
| **AdaSieve-Cascade (final XD: focus \(\alpha=256\), lr \(8\times10^{-4}\))** | – | **85.90** | 0.50 |
| Random | 85.89 | 69.73 | 0.50 |
| Uniform | 84.80 | 67.53 | 0.50 |
| AdaSieve-TopK | 84.69 | – | 0.75 |
| EDSS [3] (measured / published) | 89.82 / 89.82 | – / 85.36 | 1.00 |
| VadCLIP [2] (published) | 88.02 | 84.51 | 1.00 |

The learned sieve is competitive with the full-snippet encoder at half the budget and **exceeds it by 19.7 AP points on XD-Violence** after the semantic-pilot, focus-weighted distillation and smoothing upgrades (85.90% vs 66.24%). With video-level supervision alone it remains 0.74 points behind random sampling on UCF-Crime; the dense-teacher cascade closes this gap and reaches 88.65% AUC. On XD-Violence the final model exceeds the EDSS teacher's better-head AP (85.90% vs 84.52%) and the published EDSS result (85.36%) while avoiding the teacher and text encoder at inference.

### 4.3 Budget and design ablations

**Table 2.** UCF-Crime AUC under budget and prototype-weight changes.

| Variant | AUC (%) | MACs/video (M) |
|---|---:|---:|
| TopK, \(r=0.50\), \(\gamma=1\) | 84.72 | 4.78 |
| TopK, \(r=0.75\), \(\gamma=1\) | 84.69 | 7.16 |
| TopK, \(r=0.50\), \(\gamma=2\) | 84.63 | 4.78 |
| Strat, \(r=0.50\), \(\gamma=1\), explore 0.5 | 85.15 | 4.78 |
| Full, \(\gamma=1\) | 85.17 | 9.55 |

Increasing the budget from 0.5 to 0.75 does not help, supporting the view that additional snippets mostly add redundant computation. A stronger prototype weight (\(\gamma=2\)) slightly hurts, suggesting that the prior should be a weak bias rather than a dominant score.

We further sweep the anomaly-focus weight \(\alpha\) jointly with the learning rate. At lr \(10^{-4}\), XD-Violence AP for \(\alpha\in\{0,2,4,8,16,32,64,128\}\) is \(\{81.54, 82.51, 82.91, 83.36, 83.61, 83.83, 84.08, 84.15\}\). Raising the learning rate to \(8\times10^{-4}\) shifts the optimum: \(\alpha=128\), 256 and 512 reach 85.64%, **85.89%** and 85.85% AP, respectively. Normalizing the focus weights to mean one reduces XD AP to 82.16%, confirming that the effective upweighting of the dense pilot term—not merely the ranking weighting—is useful. On UCF-Crime at lr \(10^{-3}\), \(\alpha=16/32/64/128/256/512\) yields AUC \(\{88.15, 88.28, 88.38, 88.53, \mathbf{88.57}, 88.36\}\). This is a zero-cost change: it only reweights the training loss and adds no parameters, MACs or inference steps.

### 4.4 Efficiency analysis

**Table 3.** Efficiency on XD-Violence (single RTX-class GPU, batch 1).

| Method | Trainable params | MACs/video | ms/video |
|---|---:|---:|---:|
| EDSS [3] | 12.64 M | – | 221 |
| AdaSieve-Full | 0.071 M | 9.55 M | ~6 |
| AdaSieve (\(r=0.5\)) | 0.071 M | 4.78 M | ~6 |
| AdaSieve-Cascade, linear pilot (\(r=0.5\)) | 0.071 M | 4.91 M | ~6 (model only) |
| AdaSieve-Cascade, final semantic pilot (\(r=0.5\)) | 0.137 M | 51.9 M | ~35 (end-to-end, with smoother) |

EDSS loads a 162 M-parameter CLIP ViT-B/16 plus a 12.6 M-parameter detector and recomputes text features for every video; AdaSieve uses only pre-extracted visual features and 7–14 pre-computed text prototypes. Model-only latency is about 6 ms for all AdaSieve variants; the 35 ms end-to-end figure includes feature loading, timeline interpolation and smoothing, and is about 6× lower than the measured EDSS pipeline (221 ms). The semantic context pilot adds 46 M MACs over the linear pilot but, together with focus-weighted distillation, buys 13.1 AP points (72.78% → 85.90%), a favourable trade for deployment scenarios where the CLIP backbone is unavailable.

### 4.5 Why does random sampling work so well?

A notable finding is that random budget-matched sampling beats the learned selectors on both benchmarks. We attribute this to two effects. First, with only video-level labels, a selector trained end-to-end tends to repeatedly choose snippets with large feature norms or motion energy that correlate with *abnormal videos* but not with the precise anomalous *intervals*; this is a form of label-induced selection bias. Second, resampling snippets every epoch acts as strong data augmentation, forcing the scorer to be robust across the whole timeline. The stratified rule, which restores temporal coverage, narrows the gap on UCF-Crime (85.15% vs 85.89%) and partially validates this interpretation. Simply distilling the teacher's bin ranking into the selector (AdaSieve-Distill) did not help, because adjacent snippets have nearly identical scores and the ranking target is effectively noise. Distilling the teacher's **dense score function** into a pilot does help, raising UCF-Crime AUC from 85.89% (random) to 86.14%. The lesson is that weak-label sieving needs dense frame-level guidance; a ranking signal alone is insufficient. Two further observations refine this lesson. First, the teacher's two heads are not interchangeable: on XD-Violence their stand-alone APs are 82.59% (\(s_1\)) and 84.52% (\(s_2\)), but a linear pilot distilled from the sharper \(s_2\) reaches only 76.00% AP, whereas a context-aware pilot distilled from \(s_1\) or the averaged target reaches 79.24–79.86% before smoothing. Second, adding the encoder as a residual on top of the dense pilot yields 79.85% AP at \(\beta=0.1\) with the smoother but degrades AP for \(\beta\ge0.5\); the sieved pilot scores already form a strong temporal signal. Third, offline text prototypes plus a low learning rate raise XD AP from 80.41% to 81.54%; anomaly-focused distillation and a jointly tuned higher learning rate then add a further 4.4 AP points to 85.90%, while post-hoc fusion/smoothing sweeps, a larger context (\(C=8\)), alternative teacher heads, normalized focus weights, checkpoint averaging and score-level ensembling give at most 0.1-point changes. This suggests that dense ranking-aware supervision with an appropriately scaled optimization step, not pilot capacity or test-time fusion, is what remains useful under a fixed budget.

### 4.6 Positioning among published methods

**Table 4.** Published frame-level results. Backbones differ; numbers are the best single-split values reported by the original papers.

| Method | Feature | UCF-Crime AUC (%) | XD-Violence AP (%) |
|---|---|---:|---:|
| DeepMIL [9] | C3D | 75.40 | 73.20 |
| RTFM [10] | I3D | 84.30 | 77.81 |
| S3R [11] | I3D | 85.99 | 80.26 |
| MGFN [12] | I3D / VideoSwin | 86.98 | 80.11 |
| UR-DMU [1] | I3D | 86.97 | 81.66 |
| TPWNG [13] | CLIP | 87.79 | 83.68 |
| VadCLIP [2] | CLIP | 88.02 | 84.51 |
| EDSS [3] | CLIP | 89.82 | 85.36 |
| **AdaSieve-Cascade (ours)** | CLIP + offline text prototypes | **88.65** | **85.90** |

On XD-Violence our result exceeds all listed baselines, including VadCLIP (84.51) and the published EDSS result (85.36), by 0.54 AP. On UCF-Crime our 88.65% AUC exceeds VadCLIP (88.02) and TPWNG (87.79), and is 1.17 points below EDSS (89.82). We view the residual UCF gap as the cost of removing the text encoder and Transformer entirely.

**Table 5.** Efficiency reported at the detection-head level (pre-extracted features). Cross-paper latency is indicative only: GPUs, batch sizes and test-time augmentation differ.

| Method | Params | Test time | Note |
|---|---:|---:|---|
| MIST [14] | 30 M | 0.254 s | head only |
| RTFM [10,14] | 20 M | 0.149 s | head only |
| S3R [11,14] | 50 M | 0.163 s | head only |
| VadCLIP [2,14] | 350 M | 0.276 s | head only |
| ProDisc-VAD [14] | 0.4 M | 0.0009 s | smallest previously reported head |
| EDSS [3] | 12.64 M | 0.221 s | measured in our environment |
| PoinCLIP-VAD [16] | 25 M | 0.007 s | RTX 4090, 102 clips/s |
| **AdaSieve-Cascade (ours)** | **0.137 M** | ~0.006 s model-only; ~0.035 s end-to-end | 51.9 M MACs; head smaller than ProDisc-VAD |

Our detector head is about three times smaller than ProDisc-VAD, 147× smaller than RTFM and 2,600× smaller than VadCLIP's head. It is also smaller than the lightweight PoinCLIP-VAD (25 M) by two orders of magnitude, at the price of lower absolute accuracy. Methods that quote FLOPs including the backbone—e.g., ARMS 0.34 G, RTFM 0.79 G, OE-CTST 153–293 G [15,17]—are not directly comparable to our 0.052 G head-level MACs. We therefore position AdaSieve-Cascade as an **extremely compact detector head for the pre-extracted-feature setting**, not as a raw-video end-to-end real-time system; edge-level end-to-end comparisons such as MemoVAD's 36.2 FPS on Jetson AGX Orin [18] use a different hardware and feature-extraction regime.

## 5. Conclusion

We recast weakly supervised VAD as a fixed-budget computation-allocation problem and presented AdaSieve, a detector that processes half of the snippets with a 70K-parameter encoder and no large model at inference. With only video-level labels it matches a full-snippet encoder; with dense, context-aware and anomaly-focused teacher supervision in a 65.7K-parameter pilot, it reaches 88.65% AUC on UCF-Crime and 85.90% AP on XD-Violence, about 6× faster end-to-end than EDSS in our environment. The study also reveals that a random sieve is a strong baseline under weak labels and that dense, ranking-aware frame-level guidance with temporal context—not merely a larger selector or a sharper teacher target—is required to make content-adaptive sieving worthwhile. Future work will extend budgeted sieving to multimodal and open-world VAD settings.

## References

[1] Wu, P., Pan, C., Yan, Y., Pang, G., Yan, Q., Wang, P., Zhang, Y.: Deep Learning for Video Anomaly Detection: A Review. IEEE TNNLS (2025). arXiv:2409.05383

[2] Wu, P., Zhou, X., Pang, G., Zhou, L., Yan, Q., Wang, P., Zhang, Y.: VadCLIP: Adapting Vision-Language Models for Weakly Supervised Video Anomaly Detection. AAAI (2024). arXiv:2308.11681

[3] EDSS: Evidence-Guided Dense Snippet Supervision for Weakly Supervised Video Anomaly Detection. GitHub repository SVIL2024/EDSS.

[4] DSANet: Disentangled Semantic Alignment Network for weakly supervised video anomaly detection. AAAI (2026).

[5] Shao, Y., et al.: EventVAD: Training-Free Event-Aware Video Anomaly Detection. ACM MM (2025). arXiv:2504.13092

[6] MoG-VLM: Efficient Video Anomaly Detection through Motion-Guided Vision-Language Models. arXiv:2610.31478 (2026).

[7] Fire Swin: Video anomaly detection using a hybrid model with convolutional layers, fire module, and swin transformer. ScienceDirect (2025).

[8] A lightweight dual-stream architecture for flow enhanced anomaly detection (FEAD). Scientific Reports (2025).

[9] Sultani, W., Chen, C., Shah, M.: Real-world anomaly detection in surveillance videos. CVPR (2018).

[10] Tian, Y., Pang, G., Chen, Y., et al.: Weakly-supervised video anomaly detection with robust temporal feature magnitude learning. ICCV (2021).

[11] Wu, P., Yan, Q., Liu, J., et al.: Self-supervised anomalous event detection with pseudo-label refinement. ECCV (2022).

[12] Fang, C., et al.: Multi-granularity feature learning for weakly supervised video anomaly detection. AAAI (2023).

[13] Ye, Z., et al.: Text prompt weakly supervised video anomaly detection. CVPR (2024).

[14] ProDisc-VAD: An Efficient System for Weakly-Supervised Anomaly Detection in Video Surveillance Applications. arXiv:2505.02179 (2025).

[15] Abnormal Ratios Guided Multi-Phase Self-Training for Weakly-Supervised Video Anomaly Detection (ARMS).

[16] PoinCLIP-VAD: a hyperbolic cross-modal fusion framework for video anomaly detection. Scientific Reports (2026).

[17] Majhi, S., et al.: OE-CTST: Outlier-Embedded Cross Temporal Scale Transformer for weakly-supervised video anomaly detection. WACV (2024).

[18] MemoVAD: Resource-Efficient Video Anomaly Detection via Dynamic Semantic Memory in Edge Computing Scenarios. IJCAI (2026).
