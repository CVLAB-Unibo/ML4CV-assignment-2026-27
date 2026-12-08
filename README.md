# Machine Learning for Computer Vision Assignment
University of Bologna, A.Y. 2026–2027.  
`edoardo.merli2@unibo.it`

🚨 *You can submit this assignment until February 28th 2028. After this date, you must complete the 2027–2028 A.Y. assignment instead.* 🚨

---

## Introduction

Modern object detectors and vision-language models excel at answering *"what is in the image and where is it?"*, yet real-world visual understanding often requires reasoning about **how entities interact**. Detecting a person and a bicycle in the same frame is not enough to tell whether the person is *riding* the bicycle, *carrying* it, or simply *walking* past it.

This problem is known in the literature as **Human-Object Interaction (HOI) Detection**. Given an unconstrained scene image, an HOI detector must simultaneously localize all humans, localize the objects they interact with, and classify the semantic interaction (verb) connecting each `(human, object)` pair.

## Goal

Your goal is to implement a model that tackles **HOI Detection** on the **V-COCO** benchmark: given an input image, predict a set of `(human_bbox, object_bbox, action_role, confidence)` detections.

<p id="vcoco" align="center">
  <img src="vcoco.png" />
</p>

Note that V-COCO includes both **transitive interactions** (e.g., *hold*, *ride*, *eat_obj*, *cut_instr*) and **intransitive actions** without a target object (*walk*, *smile*, *stand*, *run*).

## Dataset

You will work with **V-COCO (Verbs in COCO)** [1], a subset of MS-COCO 2014 annotated with human–object interactions. The dataset contains **10,346 images** and **16,199 annotated human instances** spanning **80 COCO object categories** and **26 action verbs** (29 semantic roles when distinguishing object vs. instrument roles, such as `cut_obj` and `cut_instr`).

| Split | # Images | Usage |
| :--- | :---: | :--- |
| **Train** | 2,533 | Model training |
| **Val** | 2,867 | Validation & ablation studies *(may be merged into `trainval` for final training only after selecting your final design)* |
| **Test** | 4,946 | Final evaluation only (never use for training or model selection) |
| **Total** | **10,346** | |

The pre-packaged dataset (containing only the 10,346 required MS-COCO images and the V-COCO annotation files) is available at **[this link]**. [TODO kaggle]

## Rules

You are allowed to use any approach of your choice, either existing, re-adapted or even invented by you. From an implementation standpoint, you can:

* Use off-the-shelf pre-implemented PyTorch models.
* Use pre-trained weights.
* Use **portions** of existing code found in public repositories. If so, cite the source you took the code from.
* Use existing libraries for computing metrics, visualizations or other utilities.

**Important constraints:**
* **Teams are not allowed:** the assignment must be done individually.
* **No end-to-end pretrained HOI checkpoints:** You may use pretrained *object detectors* (trained on COCO detection) and *vision-language encoders* (e.g., CLIP), but you **must not** load weights already trained on HOI datasets (V-COCO or HICO-DET). The interaction-reasoning component must be trained by you.
* **AI Policy (A.Y. 2026–2027):** Limited, non-substantial use of AI tools is allowed for support (e.g., debugging, documentation). Generating the full assignment or substantial portions of the codebase with AI is not permitted. Any use of AI tools must be **explicitly disclosed** in your notebook. You are fully responsible for your submitted code; significant discrepancies between disclosed AI usage and the submission may result in a supplementary oral examination when sitting for the theoretical exam.

---

## Submission

### What to submit

You must submit the following files:

1. A notebook called **`main.ipynb`**. You can either put all code inside the notebook or organize it into Python scripts imported by the notebook, using the notebook for execution, visualizations and discussion.
   * The notebook must be runnable: disable training (if training code is kept in the notebook) and load saved weights to run inference and evaluation.
   * The **first cell** must contain your **student ID, full name, institutional email, and AI usage disclosure**.
2. The saved weights of your model(s) (`.pt` / `.pth`).
3. A **`README.md`** describing your project structure and exact instructions to reproduce inference (specify whether to run locally, on Colab or on Kaggle).
4. If running locally, a **`requirements.txt`** listing all required packages.
5. Any additional helper scripts needed to run `main.ipynb`.

If you use Kaggle, you may upload your weights as a public Kaggle Dataset and attach it to your notebook, as shown in the hands-on sessions.

### How to submit

Submit your files through the dedicated assignment submission form on **Virtuale** [TODO]. Virtuale enforces a maximum of **20 files** and **20 MB per file**. If any file (such as model weights) exceeds 20 MB, upload it to your institutional **OneDrive** and include a public download link in your `README.md`.

### When to submit

Submit the assignment **before** emailing Prof. Salti to schedule your oral exam, and **put me in CC** so I can ensure your assignment is graded in time. The assignment can only be submitted once per academic year.

---

## Evaluation [TODO]

Your work will be evaluated along four equally important axes:

1. **Qualitative results:** Visual examples on the V-COCO **test set** showing detected `(human, object, verb)` triplets with confidence scores, including both **success cases** and **failure cases** (e.g., crowded scenes, missed pairings, verb confusion) with brief commentary.
2. **Quantitative results (metrics):** Official V-COCO **Role Average Precision** under both standard scenarios:
   * **AP (Scenario 1):** Stricter protocol—when an action has a missing/occluded target object, the model must explicitly predict an empty object box.
   * **AP (Scenario 2):** Relaxed protocol—missing/occluded target objects are ignored during matching.
   * *Note:* A predicted `(human, object, verb)` triplet is a true positive if **both** the human box and object box have $\text{IoU} \ge 0.5$ with ground truth and the verb role matches.
   * Consult the reference papers below (e.g., Table 4 of [5] or Table 1 of [6]) for realistic performance ranges across two-stage, one-stage, and CLIP-based models (typically ~45%–55% AP (scenario 1) for solid two-stage baselines, up to ~60%–67% for modern Transformer/CLIP architectures).
   * **Important:** To guarantee uniform evaluation across all submissions, you **must** evaluate your predictions using the provided **`eval_vcoco.py`** wrapper (built on the official `VCOCOeval` script [1] [TODO]).
3. **Experimental procedure:** Do not present only a single final model. Conduct **1–2 meaningful ablation studies** that empirically verify your design choices.
   * *Valid variations:* architecture modification, change of pretrained model backbone, change of loss function, comparing a two-stage pipeline against a one-stage model.
   * *Not valid as a standalone variation:* simple hyperparameter tuning (learning rate, batch size, number of epochs).
   * Every reported table or plot must be critically interpreted and guide your subsequent choices.
4. **Clarity of exposition and code readability:** `main.ipynb` must intertwine clear markdown explanations with well-structured code. Do not reference hidden code without explaining it, and do not leave unexplained non-trivial code blocks. Clean tables, per-verb AP breakdowns and diagnostic plots are always welcomed.

Keep in mind that this is **not a leaderboard challenge**: points 3 and 4 carry as much weight as points 1 and 2. The assignment is graded out of **10 points**, summed with the oral exam (**22 points**) for a maximum of 32 (30 cum laude).

> **Warning:** Points 1 and 2 are graded exclusively on the outputs displayed inside your submitted `main.ipynb`. No additional code will be written during grading to extract metrics or plot predictions, so make sure that all quantitative tables and qualitative visualizations are clearly rendered in the notebook.

---

## References [TODO]

A non-exhaustive list of foundational and recent papers on V-COCO to guide your design and benchmark expectations:

1. **Gupta & Malik**, *"Visual Semantic Role Labeling"*, arXiv:1505.04474, 2015. *(V-COCO dataset & official evaluation)*
2. **Gao et al.**, *"iCAN: Instance-Centric Attention Network for Human-Object Interaction Detection"*, BMVC 2018. *(Classic two-stage baseline with spatial maps)*
3. **Tamura et al.**, *"QPIC: Query-Based Pairwise Human-Object Interaction Detection with Image-Wide Contextual Information"*, CVPR 2021. *(One-stage DETR baseline)*
4. **Zhang et al.**, *"Efficient Two-Stage Detection of Human-Object Interactions with a Novel Unary-Pairwise Transformer" (UPT)*, CVPR 2022. *(Strong T4-friendly two-stage Transformer)*
5. **Ning et al.**, *"HOICLIP: Efficient Knowledge Transfer for HOI Detection with Vision-Language Models"*, CVPR 2023. *(See Table 4 for a comprehensive V-COCO SOTA comparison)*
6. **Zhang et al.**, *"Exploring Structure-Aware Transformer Over Interaction Proposals for Human-Object Interaction Detection" (PViC)*, ICCV 2023.

---

## FAQ

**Q: Can I clone a GitHub repository and submit that code?**  
A: Your pipeline should be built and understood by you. You may integrate specific architectural modules from public repositories (with clear citation), but cloning an entire HOI repository will heavily penalize your grade.

**Q: Can I use a COCO-pretrained detector whose training set overlaps with V-COCO?**  [TODO]
A: V-COCO's `train`, `val`, and `test` splits are drawn from MS-COCO `train2014` and `val2014`. Specifically, V-COCO `test` comes from MS-COCO `val2014`. To avoid data leakage into the test set, **do not** use detector weights trained on MS-COCO `val2014` (standard `torchvision` / COCO 2017 `train2017` models are trained on 118k images that include most of `val2014`, so if you use them, explicitly note this in your report—or even better, use a detector trained strictly on `train2014` or report your detector's box AP separately).
