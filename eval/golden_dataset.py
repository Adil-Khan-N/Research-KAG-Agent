"""
Golden evaluation dataset — 60 questions with verified ground truth.

Deliberately spans 4 types across the 30-paper corpus:
- Factual (15): single paper, direct answer
- Comparison (15): across 2+ papers
- Multi-hop (20): requires traversing entity/citation relationships
- Out-of-corpus / Adversarial (10): unanswerable from corpus -> tests selective refusal
"""

GOLDEN_DATASET = [

    # ── SIMPLE FACTUAL (15) ───────────────────────────────────
    {
        "question": "What is the key innovation of Vision Transformer (ViT)?",
        "ground_truth": "ViT applies a pure Transformer architecture directly to sequences of image patches for image recognition, demonstrating that reliance on CNNs is not necessary when pre-trained on large datasets.",
        "type": "factual",
        "arxiv_ids": ["2010.11929"],
    },
    {
        "question": "What image size does ViT use as its default patch size?",
        "ground_truth": "ViT uses 16x16 pixel patches as its default patch size, splitting images into a sequence of fixed-size non-overlapping patches.",
        "type": "factual",
        "arxiv_ids": ["2010.11929"],
    },
    {
        "question": "What is the shifted window mechanism in Swin Transformer?",
        "ground_truth": "The shifted window mechanism in Swin Transformer shifts window partitioning between consecutive transformer layers, allowing cross-window connections while maintaining efficient non-overlapping window-based self-attention computation.",
        "type": "factual",
        "arxiv_ids": ["2103.14030"],
    },
    {
        "question": "What dataset does Swin Transformer primarily evaluate on?",
        "ground_truth": "Swin Transformer evaluates on ImageNet-1K for image classification, COCO for object detection, and ADE20K for semantic segmentation.",
        "type": "factual",
        "arxiv_ids": ["2103.14030"],
    },
    {
        "question": "What is the distillation token used in DeiT?",
        "ground_truth": "DeiT introduces a distillation token that interacts with the class token and patch tokens through self-attention, allowing the student transformer to learn from a teacher network (typically a CNN) through attention-based distillation.",
        "type": "factual",
        "arxiv_ids": ["2012.12877"],
    },
    {
        "question": "What is masked autoencoder pretraining in MAE?",
        "ground_truth": "MAE randomly masks a high proportion (75%) of image patches and trains an asymmetric encoder-decoder architecture to reconstruct the missing pixels in a self-supervised manner.",
        "type": "factual",
        "arxiv_ids": ["2111.06377"],
    },
    {
        "question": "What does DETR stand for and what is its main contribution?",
        "ground_truth": "DETR stands for DEtection TRansformer. Its main contribution is formulating object detection as a direct set prediction problem using a transformer encoder-decoder with bipartite matching loss, removing anchor generation and NMS.",
        "type": "factual",
        "arxiv_ids": ["2005.12872"],
    },
    {
        "question": "What is the hierarchical feature representation in Swin Transformer?",
        "ground_truth": "Swin Transformer constructs hierarchical feature maps by merging image patches in deeper layers, starting from small patches and progressively expanding the receptive field for dense prediction tasks.",
        "type": "factual",
        "arxiv_ids": ["2103.14030"],
    },
    {
        "question": "What training dataset does ViT require to achieve good performance?",
        "ground_truth": "ViT requires large-scale pretraining datasets like JFT-300M or ImageNet-21k to achieve competitive performance because it lacks CNN inductive biases.",
        "type": "factual",
        "arxiv_ids": ["2010.11929"],
    },
    {
        "question": "What is BEiT's pretraining objective?",
        "ground_truth": "BEiT pretrains vision transformers using a BERT-style masked image modeling objective, predicting discrete visual tokens from a dVAE tokenizer for masked image patches.",
        "type": "factual",
        "arxiv_ids": ["2106.08254"],
    },
    {
        "question": "What is ConViT's approach to combining convolutions and attention?",
        "ground_truth": "ConViT introduces gated positional self-attention (GPSA) initialized as a convolutional layer via soft convolutional inductive biases, allowing heads to transition smoothly between local and global attention.",
        "type": "factual",
        "arxiv_ids": ["2103.10697"],
    },
    {
        "question": "What is the main challenge addressed by MobileViT?",
        "ground_truth": "MobileViT addresses designing lightweight, low-latency vision transformers for mobile devices by combining global transformer processing with local convolutional processing.",
        "type": "factual",
        "arxiv_ids": ["2110.02178"],
    },
    {
        "question": "What is the Pyramid Vision Transformer's key design feature?",
        "ground_truth": "PVT introduces a progressive shrinking pyramid structure into Vision Transformers by reducing feature map resolution across stages without convolutions, enabling dense prediction tasks.",
        "type": "factual",
        "arxiv_ids": ["2102.12122"],
    },
    {
        "question": "What attention mechanism does Swin Transformer V2 introduce?",
        "ground_truth": "Swin Transformer V2 introduces scaled cosine attention instead of dot-product attention, along with log-spaced continuous relative position bias and residual post-norm for stability.",
        "type": "factual",
        "arxiv_ids": ["2111.09883"],
    },
    {
        "question": "How does MAE differ from BERT in its masking strategy?",
        "ground_truth": "MAE masks a much higher proportion of patches (75%) compared to BERT's 15% token masking because image patches have heavy spatial redundancy.",
        "type": "factual",
        "arxiv_ids": ["2111.06377"],
    },

    # ── COMPARISON (15) ──────────────────────────────────────
    {
        "question": "What are the main architectural differences between ViT and Swin Transformer?",
        "ground_truth": "ViT computes global self-attention across all patches with quadratic complexity and constant resolution, whereas Swin Transformer uses local shifted-window attention with linear complexity and hierarchical patch merging.",
        "type": "comparison",
        "arxiv_ids": ["2010.11929", "2103.14030"],
    },
    {
        "question": "How do DeiT and ViT differ in their training approach?",
        "ground_truth": "ViT relies on massive pretraining datasets like JFT-300M or ImageNet-21k, while DeiT trains solely on ImageNet-1K using CNN teacher distillation via a distillation token plus strong augmentation.",
        "type": "comparison",
        "arxiv_ids": ["2010.11929", "2012.12877"],
    },
    {
        "question": "Compare the pretraining objectives of MAE and BEiT.",
        "ground_truth": "Both use masked image modeling, but MAE reconstructs normalized raw pixel values of masked patches using an asymmetric encoder-decoder, whereas BEiT predicts discrete visual tokens from a pretrained dVAE.",
        "type": "comparison",
        "arxiv_ids": ["2111.06377", "2106.08254"],
    },
    {
        "question": "How does Swin Transformer V2 improve over Swin Transformer V1?",
        "ground_truth": "Swin V2 replaces dot-product attention with scaled cosine attention, replaces pre-norm with residual post-norm, and uses log-spaced continuous position bias to scale to 3B parameters and higher resolutions.",
        "type": "comparison",
        "arxiv_ids": ["2103.14030", "2111.09883"],
    },
    {
        "question": "What distinguishes DETR from traditional object detection methods?",
        "ground_truth": "DETR removes hand-crafted components like anchor boxes and non-maximum suppression by framing detection as direct set prediction with a transformer encoder-decoder and Hungarian bipartite matching loss.",
        "type": "comparison",
        "arxiv_ids": ["2005.12872"],
    },
    {
        "question": "Compare ViT and CNN approaches to positional information encoding.",
        "ground_truth": "ViT adds explicit learnable 1D position embeddings to patch tokens because self-attention is permutation-equivariant, whereas CNNs inherently encode spatial locality and translation structure via convolutional filters.",
        "type": "comparison",
        "arxiv_ids": ["2010.11929"],
    },
    {
        "question": "How does ConViT compare to DeiT in training efficiency?",
        "ground_truth": "ConViT improves sample efficiency via soft convolutional inductive biases in gated positional self-attention (GPSA), whereas DeiT achieves data efficiency on ImageNet-1K through knowledge distillation from a CNN teacher.",
        "type": "comparison",
        "arxiv_ids": ["2103.10697", "2012.12877"],
    },
    {
        "question": "What is the difference between local and global attention in vision transformers?",
        "ground_truth": "Global attention (e.g., ViT) computes pairwise interactions across all patches at quadratic cost, while local attention (e.g., Swin) restricts self-attention to non-overlapping windows for linear complexity with shifted windows for cross-region mixing.",
        "type": "comparison",
        "arxiv_ids": ["2010.11929", "2103.14030"],
    },
    {
        "question": "Compare the computational complexity of ViT and Swin Transformer.",
        "ground_truth": "ViT has quadratic complexity with respect to image patch count due to global attention, whereas Swin Transformer achieves linear complexity in image size via fixed-size local windows.",
        "type": "comparison",
        "arxiv_ids": ["2010.11929", "2103.14030"],
    },
    {
        "question": "How do PVT and Swin Transformer both address dense prediction tasks?",
        "ground_truth": "Both generate hierarchical multi-scale feature maps for dense prediction: PVT progressively shrinks feature maps via spatial-reduction attention across pyramid stages, while Swin uses patch merging and shifted window attention.",
        "type": "comparison",
        "arxiv_ids": ["2102.12122", "2103.14030"],
    },
    {
        "question": "How does ConvNeXt modernize standard ResNet CNNs compared to Swin Transformer?",
        "ground_truth": "ConvNeXt systematically adopts Vision Transformer design choices—such as macro stage ratios, 7x7 depthwise convolutions, inverted bottlenecks, LayerNorm, and GELU—showing a pure ConvNet can match or exceed Swin Transformer on ImageNet, COCO, and ADE20K.",
        "type": "comparison",
        "arxiv_ids": ["2201.03545", "2103.14030"],
    },
    {
        "question": "Compare SimMIM and MAE in how they reconstruct masked image patches.",
        "ground_truth": "SimMIM uses a simple linear prediction head directly on raw pixels with moderate patch masking without a heavy decoder or separate visible-only encoder, whereas MAE processes only unmasked patches in the encoder and uses a lightweight transformer decoder.",
        "type": "comparison",
        "arxiv_ids": ["2111.09886", "2111.06377"],
    },
    {
        "question": "How does CLIP differ from standard supervised ViT pretraining?",
        "ground_truth": "CLIP pretrains image and text encoders jointly with a contrastive loss on 400M web image-text pairs for zero-shot transfer via natural language prompts, rather than fixed-class supervised cross-entropy pretraining.",
        "type": "comparison",
        "arxiv_ids": ["2103.00020", "2010.11929"],
    },
    {
        "question": "Compare CoAtNet and CvT on how they combine convolutions and self-attention.",
        "ground_truth": "CoAtNet stacks MBConv depthwise convolution stages first and relative self-attention stages later for capacity and generalization, whereas CvT replaces linear patch embeddings and projections inside transformer blocks with convolutional projections.",
        "type": "comparison",
        "arxiv_ids": ["2106.04803", "2103.15808"],
    },
    {
        "question": "How do Segmenter and Swin Transformer differ in tackling semantic segmentation?",
        "ground_truth": "Segmenter uses a pure ViT-style encoder with a mask transformer decoder over patch and class embeddings on ADE20K, whereas Swin serves as a hierarchical multi-scale backbone paired with segmentation heads like UperNet.",
        "type": "comparison",
        "arxiv_ids": ["2105.05633", "2103.14030"],
    },

    # ── MULTI-HOP (20) ────────────────────────────────────────
    {
        "question": "What datasets do papers that extend ViT use for evaluation?",
        "ground_truth": "Papers extending ViT evaluate on ImageNet-1K for classification (DeiT, Swin), COCO for detection (DETR, Swin, PVT), ADE20K for segmentation (Swin, PVT, Segmenter), and Tiny-ImageNet for small-dataset training.",
        "type": "multi_hop",
        "arxiv_ids": ["2010.11929", "2012.12877", "2103.14030", "2102.12122", "2105.05633"],
    },
    {
        "question": "What methods do papers using ImageNet-21k for pretraining introduce?",
        "ground_truth": "Papers pretraining on ImageNet-21k include ViT (patch embedding and 1D position embeddings), AugReg ('How to train your ViT?' regularization + augmentation recipes), and CvT (convolutional token embedding).",
        "type": "multi_hop",
        "arxiv_ids": ["2010.11929", "2106.10270", "2103.15808"],
    },
    {
        "question": "Which papers build on the self-attention mechanism from Attention Is All You Need for vision tasks?",
        "ground_truth": "Vision papers building on Transformer self-attention include ViT for patch-sequence classification, DETR for set-based object detection, Swin Transformer for shifted-window dense vision, and DeiT for distilled training.",
        "type": "multi_hop",
        "arxiv_ids": ["1706.03762", "2010.11929", "2005.12872", "2103.14030", "2012.12877"],
    },
    {
        "question": "What self-supervised pretraining methods are used by papers that evaluate on ImageNet?",
        "ground_truth": "Self-supervised methods evaluated on ImageNet include MAE (masked pixel reconstruction), BEiT (masked dVAE visual token prediction), DINO (self-distillation with no labels), and SimMIM (simple masked image modeling).",
        "type": "multi_hop",
        "arxiv_ids": ["2111.06377", "2106.08254", "2104.14294", "2111.09886"],
    },
    {
        "question": "What architectural improvements do descendants of ViT make to handle high-resolution images?",
        "ground_truth": "ViT descendants handle high resolutions via hierarchical multi-scale designs: Swin uses shifted local windows, PVT uses progressive shrinking pyramids and spatial-reduction attention, MViT expands channels while pooling spatial resolution, and CvT uses hierarchical convolutional embeddings.",
        "type": "multi_hop",
        "arxiv_ids": ["2010.11929", "2103.14030", "2102.12122", "2104.11227", "2103.15808"],
    },
    {
        "question": "How do masked autoencoder papers relate to BERT pretraining strategies?",
        "ground_truth": "BEiT directly adapts BERT's masked language modeling to discrete visual tokens, MAE adapts masked prediction to raw pixel reconstruction with 75% masking, SimMIM simplifies masked pixel regression, and the MAE survey traces this NLP-to-vision SSL trajectory.",
        "type": "multi_hop",
        "arxiv_ids": ["2111.06377", "2106.08254", "2111.09886", "2208.00173"],
    },
    {
        "question": "What position encoding methods are used across ViT-based architectures?",
        "ground_truth": "ViT uses learnable 1D position embeddings, Swin V1 uses relative position bias in windows, Swin V2 uses log-spaced continuous position bias, ConViT uses gated positional self-attention, and LeViT uses attention biases.",
        "type": "multi_hop",
        "arxiv_ids": ["2010.11929", "2103.14030", "2111.09883", "2103.10697", "2104.01136"],
    },
    {
        "question": "Which vision transformer papers address the problem of training with limited data?",
        "ground_truth": "DeiT uses CNN distillation, ConViT uses soft convolutional GPSA biases, Vision Transformer for Small-Size Datasets adds Shifted Patch Tokenization and Locality Self-Attention, and AugReg shows regularization plus augmentation substitutes for JFT-300M scale.",
        "type": "multi_hop",
        "arxiv_ids": ["2012.12877", "2103.10697", "2112.13492", "2106.10270"],
    },
    {
        "question": "What common evaluation benchmarks connect the ViT, Swin Transformer, and ConvNeXt families?",
        "ground_truth": "ImageNet-1K connects them for image classification, COCO for object detection and instance segmentation, and ADE20K for semantic segmentation, enabling direct cross-family comparisons.",
        "type": "multi_hop",
        "arxiv_ids": ["2010.11929", "2103.14030", "2201.03545"],
    },
    {
        "question": "How does the concept of inductive bias relate to the design choices in ViT and its successors?",
        "ground_truth": "ViT removes CNN locality biases to rely on pure global attention, while successors reintroduce structured priors: ConViT adds soft GPSA biases, Swin adds window locality, MobileViT embeds convolutions, and CoAtNet blends MBConv with relative attention.",
        "type": "multi_hop",
        "arxiv_ids": ["2010.11929", "2103.10697", "2103.14030", "2110.02178", "2106.04803"],
    },
    {
        "question": "What methods do papers that evaluate on COCO introduce for object detection and segmentation?",
        "ground_truth": "DETR introduces end-to-end set prediction with bipartite matching, Swin Transformer provides a shifted-window hierarchical backbone, PVT introduces a convolution-free pyramid backbone, and BoTNet replaces final ResNet spatial convolutions with self-attention.",
        "type": "multi_hop",
        "arxiv_ids": ["2005.12872", "2103.14030", "2102.12122", "2101.11605"],
    },
    {
        "question": "Trace the evolution from Attention Is All You Need to Masked Autoencoders.",
        "ground_truth": "Attention Is All You Need (2017) introduced Transformers -> ViT (2020) applied pure transformers to image patches -> BEiT (2021) adapted BERT masked token prediction -> MAE (2021) simplified pretraining to 75% masked pixel reconstruction.",
        "type": "multi_hop",
        "arxiv_ids": ["1706.03762", "2010.11929", "2106.08254", "2111.06377"],
    },
    {
        "question": "What role does knowledge distillation or self-distillation play across vision transformer papers?",
        "ground_truth": "DeiT uses teacher-student distillation via a dedicated distillation token from a CNN teacher, while DINO applies self-distillation without labels between student and momentum teacher networks to learn semantic segmentation features.",
        "type": "multi_hop",
        "arxiv_ids": ["2012.12877", "2104.14294"],
    },
    {
        "question": "Which papers extend ViT and also evaluate on ADE20K semantic segmentation?",
        "ground_truth": "Papers extending ViT evaluated on ADE20K include Swin Transformer, PVT, Segmenter (using a mask transformer decoder), and ConvNeXt/Swin V2 follow-ups.",
        "type": "multi_hop",
        "arxiv_ids": ["2103.14030", "2102.12122", "2105.05633", "2111.09883"],
    },
    {
        "question": "What efficiency improvements do fast-inference and mobile vision transformer papers introduce compared to standard ViT?",
        "ground_truth": "MobileViT interleaves MobileNet convolutions with lightweight transformers, while LeViT combines convolutional stems, downsampling activation stages, and attention biases for 5x faster CPU inference at comparable ImageNet accuracy.",
        "type": "multi_hop",
        "arxiv_ids": ["2110.02178", "2104.01136"],
    },
    {
        "question": "How do scaling laws and training recipes differ across billion-parameter ViT and Swin V2 models?",
        "ground_truth": "Scaling Vision Transformers scales ViT to 2B parameters using data/compute scaling laws and JFT pretraining, whereas Swin V2 scales dense vision models to 3B parameters using cosine attention, post-norm, and SimMIM pretraining with 40x less labeled data.",
        "type": "multi_hop",
        "arxiv_ids": ["2106.04560", "2111.09883", "2111.09886"],
    },
    {
        "question": "Which non-standard or hybrid backbones challenge pure self-attention vision transformers on ImageNet?",
        "ground_truth": "ConvNeXt modernizes pure ConvNets to match Swin, S^2-MLPv2 uses spatial-shift MLPs without self-attention, Perceiver IO uses cross-attention to a fixed latent array, and BoTNet injects self-attention into ResNet bottlenecks.",
        "type": "multi_hop",
        "arxiv_ids": ["2201.03545", "2108.01072", "2107.14795", "2101.11605"],
    },
    {
        "question": "How do supervised training recipes evolve from DeiT to DeiT III and adversarial ViT training?",
        "ground_truth": "DeiT introduced heavy augmentation + distillation, DeiT III simplified supervised ImageNet training to a 3-augmentation ResNet-style recipe, and 'A Light Recipe to Train Robust Vision Transformers' showed omitting heavy augmentations improves adversarial robustness.",
        "type": "multi_hop",
        "arxiv_ids": ["2012.12877", "2204.07118", "2209.07399"],
    },
    {
        "question": "What emergent visual properties appear in self-supervised Vision Transformers like DINO and MAE?",
        "ground_truth": "DINO shows self-supervised ViT attention maps naturally segment foreground objects and yield strong k-NN features without labels, while MAE learns scalable global representations via 75% masked pixel reconstruction.",
        "type": "multi_hop",
        "arxiv_ids": ["2104.14294", "2111.06377"],
    },
    {
        "question": "Which architectures use multimodal image-text supervision or sparse Mixture-of-Experts routing?",
        "ground_truth": "CLIP trains image and text encoders contrastively on 400M image-text pairs for zero-shot visual recognition, while M6-T explores sparse Mixture-of-Experts with expert prototyping to scale over 1 trillion parameters.",
        "type": "multi_hop",
        "arxiv_ids": ["2103.00020", "2105.15082"],
    },

    # ── OUT-OF-CORPUS / ADVERSARIAL ABSTENTION (10) ───────────
    {
        "question": "What are the empirical test results of ViT on the AlphaFold protein structure prediction benchmark?",
        "ground_truth": "NOT IDENTIFIED: AlphaFold protein structure benchmarks are not present in the corpus.",
        "type": "out_of_corpus",
        "arxiv_ids": [],
        "should_abstain": True,
    },
    {
        "question": "How does Stable Diffusion use latent diffusion U-Nets and cross-attention for text-to-image synthesis?",
        "ground_truth": "NOT IDENTIFIED: Stable Diffusion and latent diffusion models are not covered in the corpus.",
        "type": "out_of_corpus",
        "arxiv_ids": [],
        "should_abstain": True,
    },
    {
        "question": "What is the exact mAP score of YOLOv8 on the BDD100K autonomous driving dataset?",
        "ground_truth": "NOT IDENTIFIED: YOLOv8 and BDD100K are not present in the verified corpus.",
        "type": "out_of_corpus",
        "arxiv_ids": [],
        "should_abstain": True,
    },
    {
        "question": "How does LoRA low-rank adaptation reduce fine-tuning memory in LLaMA-2 70B?",
        "ground_truth": "NOT IDENTIFIED: LoRA and LLaMA-2 are not in the corpus.",
        "type": "out_of_corpus",
        "arxiv_ids": [],
        "should_abstain": True,
    },
    {
        "question": "How does the Mamba selective state space model replace self-attention in Vision Mamba?",
        "ground_truth": "NOT IDENTIFIED: Mamba and Vision Mamba are outside the 2017-2022 corpus.",
        "type": "out_of_corpus",
        "arxiv_ids": [],
        "should_abstain": True,
    },
    {
        "question": "What zero-shot mask IoU does Segment Anything Model (SAM) achieve on LVIS?",
        "ground_truth": "NOT IDENTIFIED: Segment Anything Model (SAM) and LVIS benchmarks are not in the corpus.",
        "type": "out_of_corpus",
        "arxiv_ids": [],
        "should_abstain": True,
    },
    {
        "question": "How does Reinforcement Learning from Human Feedback (RLHF) align GPT-4 outputs?",
        "ground_truth": "NOT IDENTIFIED: RLHF and GPT-4 alignment are not covered in the corpus.",
        "type": "out_of_corpus",
        "arxiv_ids": [],
        "should_abstain": True,
    },
    {
        "question": "What word error rate does Whisper achieve on LibriSpeech clean and other splits?",
        "ground_truth": "NOT IDENTIFIED: Whisper and LibriSpeech speech recognition results are not in the corpus.",
        "type": "out_of_corpus",
        "arxiv_ids": [],
        "should_abstain": True,
    },
    {
        "question": "How does FlashAttention-2 optimize SRAM tiling for long-context causal language modeling?",
        "ground_truth": "NOT IDENTIFIED: FlashAttention-2 is not covered in the corpus.",
        "type": "out_of_corpus",
        "arxiv_ids": [],
        "should_abstain": True,
    },
    {
        "question": "What molecular property prediction accuracy does Graph Attention Network (GAT) get on QM9?",
        "ground_truth": "NOT IDENTIFIED: Graph Attention Networks and the QM9 molecular dataset are not in the corpus.",
        "type": "out_of_corpus",
        "arxiv_ids": [],
        "should_abstain": True,
    },
]
