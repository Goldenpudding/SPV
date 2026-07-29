export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
num_gpus=8
train_bsz=256


data_name="spv"
export DATA_DIR="data/${data_name}"
export VLLM_ATTENTION_BACKEND=XFORMERS


export BASE_MODEL='/Model/Qwen3-4B'
export EXPERIMENT_NAME="$data_name-train-qwen3-4b"

mkdir -p log/
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    do_selfplay=true \
    do_search=true \
    max_turns=4 \
    retriever.url="http://127.0.0.1:8000/retrieve" \
    retriever.topk=3 \
    selfplay.solver_n=2 \
    selfplay.poison_max_response_length=1024 \
    selfplay.online_poison_during_search=true \
    selfplay.validity_penalty=0.1 \
    selfplay.poisoner_adv_estimator=reinforce_plus_plus \
    selfplay.solver_adv_estimator=grpo \
    reward_model.reward_style="F1" \
    data.train_files=$DATA_DIR/train.parquet \
    data.val_files=$DATA_DIR/valid_100.parquet \
    data.train_batch_size=$train_bsz \
    data.val_batch_size=256 \
    data.max_prompt_length=6656 \
    data.max_response_length=512 \
    data.max_start_length=2048 \
    data.max_obs_length=512 \
    data.shuffle=true \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.model.path=$BASE_MODEL \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.actor.refine_lambda=-1 \
    actor_rollout_ref.actor.refine_score=0.1 \
    actor_rollout_ref.actor.format_score=0.0 \
    actor_rollout_ref.actor.poisoner_format_score=0.1 \
    actor_rollout_ref.actor.state_masking=true \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.ppo_mini_batch_size=$train_bsz \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.n_agent=1 \
    actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    trainer.logger=['console'] \
    trainer.val_before_train=true \
    trainer.default_hdfs_dir=null \
    trainer.n_gpus_per_node=$num_gpus \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=25 \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.total_epochs=10 \
    trainer.total_training_steps=150 \
    trainer.default_local_dir=/verl_checkpoints/$EXPERIMENT_NAME \
    2>&1 | tee log/$EXPERIMENT_NAME.log
