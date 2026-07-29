# SPV: Enhancing the Robustness of Search-Augmented Reasoning through Adversarial Self-Play

![SPV Overview](./figure/framework.jpg)

## Abstract

Deep-search agents have emerged as a powerful paradigm for complex information-seeking tasks by interleaving reasoning with external retrieval. However, a key limitation is that retrieved evidence is often incorporated without sufficient verification. Although training with perturbed evidence can improve robustness, manually designed static perturbations cannot adapt their difficulty to the agent's evolving capabilities, limiting further improvement. We introduce Self-Play with Perturbation and Verification (SPV), a reinforcement learning framework for robust search-augmented reasoning under imperfect information. SPV comprises two co-evolving roles: a Perturbator that injects plausible and query-relevant misleading information into retrieved observations, and a Solver that conducts multi-round search, verifies and filters the resulting evidence, and produces the final answer. To prevent degenerate corruption, the Perturbator is restricted to additive perturbations that preserve answer-supporting evidence. The Solver is optimized with a composite reward for answer correctness and evidence verification, while the Perturbator is rewarded for generating valid yet challenging perturbations. The adversarial interaction between the two roles creates an adaptive curriculum whose difficulty evolves with the Solver's capabilities. Extensive experiments across diverse single-hop and multi-hop QA benchmarks show that SPV consistently achieves the best average performance across different model backbones. Cross-play and ablation studies further demonstrate the importance of role co-evolution and query-relevant perturbation over generic noise injection and single-role optimization.

## 🛠️Environment Setup

**1. Main Environment**

```bash
conda create -n spv python=3.10
conda activate spv

# build verl
git clone --branch v0.4.0 --depth 1 https://github.com/verl-project/verl.git
cd verl
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh

# transformers
pip install setuptools==70.3.0
pip install transformers==4.51.3
```

**2. Retrieval Environment**

```bash
conda create -n retrieval_env python=3.10
conda activate retrieval_env

conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install transformers datasets pyserini

conda install -c pytorch -c nvidia faiss-gpu=1.8.0

pip install uvicorn fastapi
```

## 📂Data Preparation

**1. Retrieval Corpus**

Download the Wikipedia corpus and the E5 FAISS index. All commands below should be run from the project root.

```bash
WIKI_DIR=/path/to/wiki

mkdir -p "$WIKI_DIR"
python preprocess/download.py --save_path "$WIKI_DIR"
cat "$WIKI_DIR"/part_* > "$WIKI_DIR"/e5_Flat.index
gzip -d "$WIKI_DIR"/wiki-18.jsonl.gz
```

Set `file_path` in `retrieval_launch.sh` to the same absolute directory:

```bash
file_path=/path/to/wiki
```

The resulting directory should contain:

```text
/path/to/wiki/
├── e5_Flat.index
└── wiki-18.jsonl
```

**2. Start the Retriever for Preprocessing**

The self-play dataset construction retrieves one initial document (`doc0`) for every question. Therefore, the retrieval server must be running before building the dataset.

```bash
conda activate retrieval_env
bash retrieval_launch.sh
```

The default endpoint is `http://127.0.0.1:8000/retrieve`. In another terminal, check that the service is available:

```bash
curl -X POST "http://127.0.0.1:8000/retrieve" \
    -H "Content-Type: application/json" \
    -d '{
          "queries": ["Who wrote The Old Man and the Sea?"],
          "topk": 1,
          "return_scores": true
        }'
```

**3. Training Dataset**

Use the self-play preprocessing script:

```bash
conda activate spv
bash preprocess/scripts/data_process_selfplay.sh
```

The script creates:

```text
data/spv/
├── train.parquet
├── valid_100.parquet
├── test.parquet
└── datasource.txt
```

- `train.parquet` contains up to 5,000 examples from each training dataset and is used for self-play RL training.
- `valid_100.parquet` contains 100 examples from each evaluation dataset and is used for periodic validation.
- `test.parquet` contains 500 examples from each evaluation dataset and is used for final evaluation.

The training and evaluation parquet files must contain at least `prompt`, `reward_model`, `raw_question`, and `doc0`. Verify the generated training file before launching a long run:

```bash
python - <<'PY'
import pyarrow.parquet as pq

path = "data/spv/train.parquet"
table = pq.read_table(path, columns=["raw_question", "doc0"])
required = {"raw_question", "doc0"}
assert required.issubset(table.column_names)

doc0 = table.column("doc0").to_pylist()
nonempty = sum(bool(str(item).strip()) for item in doc0)
print(f"rows: {table.num_rows}")
print(f"non-empty doc0: {nonempty}/{table.num_rows}")
assert nonempty == table.num_rows, "Some doc0 values are empty; check the retriever logs."
PY
```

# 🎯Get Started

**1. Retriever Server**

Keep the retrieval server running throughout both preprocessing and training:

```bash
conda activate retrieval_env
bash retrieval_launch.sh
```

**2. Training Configuration**

Before training, update the machine-specific settings in `train_selfplay.sh`:

- `CUDA_VISIBLE_DEVICES`, `num_gpus`, and `train_bsz`;
- `BASE_MODEL`, e.g. `/Model/Qwen3-4B`;
- `retriever.url`, which must point to the running retrieval service;

The default self-play configuration uses one shared actor for the Perturbator and Solver, with `solver_n=2`, `retriever.topk=3`, and `max_turns=4`.

**3. Self-Play Training**

Run the following command to start self-play training for the Perturbator and Solver:

```bash
conda activate spv
bash train_selfplay.sh
```

**4. Inference**

After training, run the evaluation script to test the trained model on the target dataset:

```bash
conda activate spv
bash eval_selfplay.sh
```