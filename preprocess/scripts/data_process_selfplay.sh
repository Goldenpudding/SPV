export HF_ENDPOINT="https://hf-mirror.com"

WORK_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$WORK_DIR:$PYTHONPATH"
LOCAL_DIR=$WORK_DIR/data/spv
template_type="poison"


RETRIEVAL_URL="http://127.0.0.1:8000/retrieve"
FETCH_WORKERS=16
N_SUBSET=5000

mkdir -p $LOCAL_DIR
echo "Data Format: $template_type (selfplay)" >> $LOCAL_DIR/datasource.txt
echo "Retrieval URL: $RETRIEVAL_URL" >> $LOCAL_DIR/datasource.txt

## build train set with pre-retrieved doc0 (used by Poisoner as its input doc)
DATA=nq,triviaqa,popqa,hotpotqa,2wikimultihopqa,musique
python $WORK_DIR/preprocess/data_process/qa_search_train_merge.py \
    --local_dir $LOCAL_DIR \
    --data_sources $DATA \
    --template_type "$template_type" \
    --n_subset $N_SUBSET \
    --fetch_doc0 \
    --retrieval_url "$RETRIEVAL_URL" \
    --fetch_doc0_workers $FETCH_WORKERS
echo "Train Data: $DATA" >> $LOCAL_DIR/datasource.txt


## process multiple dataset search format validation / test files
## Validation / test sets use the Solver template and are consumed by the
## search-based evaluation path, which does not run a Poisoner rollout.
eval_template_type="selfplay_solver"

python preprocess/data_process/qa_search_test_merge.py \
    --local_dir $LOCAL_DIR \
    --data_sources nq,triviaqa,popqa,hotpotqa,2wikimultihopqa,musique,bamboogle \
    --template_type selfplay_solver \
    --filename valid_100 \
    --n_subset 100 \
    --fetch_doc0 \
    --retrieval_url "$RETRIEVAL_URL" \
    --fetch_doc0_workers $FETCH_WORKERS

python preprocess/data_process/qa_search_test_merge.py \
    --local_dir $LOCAL_DIR \
    --data_sources nq,triviaqa,popqa,hotpotqa,2wikimultihopqa,musique,bamboogle \
    --template_type selfplay_solver \
    --filename test \
    --n_subset 500 \
    --fetch_doc0 \
    --retrieval_url "$RETRIEVAL_URL" \
    --fetch_doc0_workers $FETCH_WORKERS
