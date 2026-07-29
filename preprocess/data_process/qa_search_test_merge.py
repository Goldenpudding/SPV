# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the QA dataset to parquet format
"""

import os
import datasets

from verl.utils.hdfs_io import copy, makedirs
import argparse
from utils import make_prefix
from qa_search_train_merge import fetch_doc0
from concurrent.futures import ThreadPoolExecutor


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data/nq_search')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--template_type', type=str, default='selfplay_solver')
    parser.add_argument('--data_sources', default='nq')
    parser.add_argument('--filename', default='test')
    parser.add_argument('--n_subset', type=int, default=0, help='number of samples to subset')
    parser.add_argument('--fetch_doc0', action='store_true',
                        help='Pre-retrieve top-1 document for each question and store in doc0 (for self-play eval).')
    parser.add_argument('--retrieval_url', type=str, default='http://127.0.0.1:8000/retrieve',
                        help='Retrieval server URL used when --fetch_doc0 is set.')
    parser.add_argument('--fetch_doc0_workers', type=int, default=16,
                        help='Parallel workers for doc0 retrieval.')

    args = parser.parse_args()

    data_sources = args.data_sources.split(',')
    all_dataset = []

    for data_source in data_sources:

        if data_source != 'strategyqa':
            dataset = datasets.load_dataset('RUC-NLPIR/FlashRAG_datasets', data_source)

        if 'test' in dataset:
            print(f'Using the {data_source} test dataset...')
            test_dataset = dataset['test']
        elif 'dev' in dataset:
            print(f'Using the {data_source} dev dataset...')
            test_dataset = dataset['dev']
        else:
            print(f'Using the {data_source} train dataset...')
            test_dataset = dataset['train']
        
        if args.n_subset > 0 and len(test_dataset) > args.n_subset:
            print(f'Randomly sampling {args.n_subset} samples from {data_source} test dataset...')
            test_dataset = test_dataset.shuffle(seed=2026).select(range(args.n_subset))

        # add a row to each data item that represents a unique id
        def make_map_fn(split):

            def process_fn(example, idx):
                example['question'] = example['question'].strip()
                if example['question'][-1] != '?':
                    example['question'] += '?'
                question = make_prefix(example, template_type=args.template_type)
                solution = {
                    "target": example['golden_answers'],
                }

                data = {
                    "data_source": data_source,
                    "prompt": [{
                        "role": "user",
                        "content": question,
                    }],
                    "ability": "fact-reasoning",
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": solution
                    },
                    "extra_info": {
                        'split': split,
                        'index': idx,
                    },
                    "raw_question": example['question'],
                    "doc0": example.get('doc0', ''),
                }
                return data

            return process_fn

        if args.fetch_doc0:
            print(f"[fetch_doc0] retrieving top-1 docs from {args.retrieval_url} "
                  f"({len(test_dataset)} questions, {args.fetch_doc0_workers} workers)")
            questions = [q.strip() for q in test_dataset['question']]
            questions = [q + '?' if q and q[-1] != '?' else q for q in questions]
            with ThreadPoolExecutor(max_workers=args.fetch_doc0_workers) as pool:
                doc0_list = list(pool.map(
                    lambda q: fetch_doc0(q, args.retrieval_url, topk=1),
                    questions,
                ))
            test_dataset = test_dataset.add_column('doc0', doc0_list)

        test_dataset = test_dataset.map(function=make_map_fn('test'), with_indices=True, load_from_cache_file=False)
        all_dataset.append(test_dataset)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    all_test_dataset = datasets.concatenate_datasets(all_dataset)
    print(all_test_dataset[0])
    all_test_dataset.to_parquet(os.path.join(local_dir, f'{args.filename}.parquet'))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_dir, dst=hdfs_dir)
