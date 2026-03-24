import os
import json
import torch
from tqdm import tqdm
from multiprocessing import Pool
from pathlib import Path
from argparse import ArgumentParser

from recformer import RecformerModel, RecformerForSeqRec, RecformerTokenizer, RecformerConfig
from utils import read_json, AverageMeterSet, Ranker
from collator import EvalDataCollatorWithPadding
from dataloader import RecformerEvalDataset
from torch.utils.data import DataLoader


def load_data(args):
    train = read_json(os.path.join(args.data_path, 'train.json'), True)
    val = read_json(os.path.join(args.data_path, 'val.json'), True)
    test = read_json(os.path.join(args.data_path, 'test.json'), True)
    item_meta_dict = json.load(open(os.path.join(args.data_path, 'meta_data.json')))
    item2id = read_json(os.path.join(args.data_path, 'smap.json'))
    id2item = {v: k for k, v in item2id.items()}

    item_meta_dict_filted = {k: v for k, v in item_meta_dict.items() if k in item2id}
    return train, val, test, item_meta_dict_filted, item2id, id2item


tokenizer_glb: RecformerTokenizer = None

def _init_tokenizer(tokenizer):
    global tokenizer_glb
    tokenizer_glb = tokenizer

def _par_tokenize_doc(doc):
    item_id, item_attr = doc
    input_ids, token_type_ids = tokenizer_glb.encode_item(item_attr)
    return item_id, input_ids, token_type_ids


def encode_all_items(model, tokenizer, tokenized_items, args):
    model.eval()
    items = sorted(list(tokenized_items.items()), key=lambda x: x[0])
    items = [ele[1] for ele in items]

    item_embeddings = []
    with torch.no_grad():
        for i in tqdm(range(0, len(items), args.batch_size), ncols=100, desc='Encode all items'):
            item_batch = [[item] for item in items[i:i + args.batch_size]]
            inputs = tokenizer.batch_encode(item_batch, encode_item=False)
            for k, v in inputs.items():
                inputs[k] = torch.LongTensor(v).to(args.device)
            outputs = model(**inputs)
            item_embeddings.append(outputs.pooler_output.detach())

    return torch.cat(item_embeddings, dim=0)


def evaluate(model, dataloader, args):
    model.eval()
    ranker = Ranker(args.metric_ks)
    average_meter_set = AverageMeterSet()

    for batch, labels in tqdm(dataloader, ncols=100, desc='Evaluate'):
        for k, v in batch.items():
            batch[k] = v.to(args.device)
        labels = labels.to(args.device)

        with torch.no_grad():
            scores = model(**batch)

        res = ranker(scores, labels)
        metrics = {}
        for i, k in enumerate(args.metric_ks):
            metrics["NDCG@%d" % k] = res[2 * i]
            metrics["Recall@%d" % k] = res[2 * i + 1]
        metrics["MRR"] = res[-3]
        metrics["AUC"] = res[-2]

        for k, v in metrics.items():
            average_meter_set.update(k, v)

    return average_meter_set.averages()


def predict_next_item(model, tokenizer, tokenized_items, item_sequence, id2item, item_meta_dict, args, top_k=10):
    """Predict the next item for a given user item sequence.

    Args:
        model: RecformerForSeqRec model
        tokenizer: RecformerTokenizer
        tokenized_items: dict of tokenized items
        item_sequence: list of item ids (internal integer ids)
        id2item: mapping from internal id to original item id (asin)
        item_meta_dict: item metadata dict
        args: arguments
        top_k: number of top items to return

    Returns:
        list of (item_id, score, item_meta) tuples
    """
    model.eval()

    feature_seq = []
    for item_id in item_sequence:
        input_ids, token_type_ids = tokenized_items[item_id]
        feature_seq.append([input_ids, token_type_ids])

    encoded = tokenizer.encode(feature_seq, encode_item=False)
    batch = tokenizer.padding([encoded], pad_to_max=False)

    for k, v in batch.items():
        batch[k] = torch.LongTensor(v).to(args.device)

    with torch.no_grad():
        scores = model(**batch)  # (1, num_items)

    scores = scores.squeeze(0)
    top_scores, top_indices = torch.topk(scores, top_k)

    results = []
    for score, idx in zip(top_scores.tolist(), top_indices.tolist()):
        original_id = id2item.get(idx, f"item_{idx}")
        meta = item_meta_dict.get(original_id, {})
        results.append({
            'item_id': original_id,
            'internal_id': idx,
            'score': score,
            'metadata': meta
        })

    return results


def main():
    parser = ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True, help='Path to finetuned model checkpoint')
    parser.add_argument('--data_path', type=str, required=True, help='Path to finetuned dataset folder')
    parser.add_argument('--model_name_or_path', type=str, default='allenai/longformer-base-4096')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--metric_ks', nargs='+', type=int, default=[10, 50])
    parser.add_argument('--preprocessing_num_workers', type=int, default=8)
    parser.add_argument('--mode', type=str, default='eval', choices=['eval', 'predict'],
                        help='eval: evaluate on test set; predict: predict next item for a user')
    parser.add_argument('--user_id', type=int, default=None, help='User id for prediction mode')
    parser.add_argument('--top_k', type=int, default=10, help='Number of top items to return in predict mode')

    args = parser.parse_args()
    if args.device >= 0 and torch.cuda.is_available():
        args.device = torch.device('cuda:{}'.format(args.device))
    elif torch.backends.mps.is_available():
        args.device = torch.device('mps')
    else:
        args.device = torch.device('cpu')
    print(f'Using device: {args.device}')

    train, val, test, item_meta_dict, item2id, id2item = load_data(args)

    config = RecformerConfig.from_pretrained(args.model_name_or_path)
    config.max_attr_num = 3
    config.max_attr_length = 32
    config.max_item_embeddings = 51
    config.attention_window = [64] * 12
    config.max_token_num = 1024
    config.item_num = len(item2id)
    config.finetune_negative_sample_size = -1

    tokenizer = RecformerTokenizer.from_pretrained(args.model_name_or_path, config)

    global tokenizer_glb
    tokenizer_glb = tokenizer

    path_corpus = Path(args.data_path)
    dir_preprocess = path_corpus / 'preprocess'
    dir_preprocess.mkdir(exist_ok=True)

    path_tokenized_items = dir_preprocess / f'tokenized_items_{path_corpus.name}'

    if path_tokenized_items.exists():
        print(f'[Preprocessor] Use cache: {path_tokenized_items}')
    else:
        print(f'Tokenizing items from {path_corpus}')
        pool = Pool(processes=args.preprocessing_num_workers, initializer=_init_tokenizer, initargs=(tokenizer,))
        pool_func = pool.imap(func=_par_tokenize_doc, iterable=item_meta_dict.items())
        doc_tuples = list(tqdm(pool_func, total=len(item_meta_dict), ncols=100, desc=f'[Tokenize] {path_corpus}'))
        tokenized_items = {item2id[item_id]: [input_ids, token_type_ids] for item_id, input_ids, token_type_ids in doc_tuples}
        pool.close()
        pool.join()
        torch.save(tokenized_items, path_tokenized_items)

    tokenized_items = torch.load(path_tokenized_items)
    print(f'Loaded {len(tokenized_items)} tokenized items.')

    # Load model
    model = RecformerForSeqRec(config)
    state_dict = torch.load(args.ckpt, map_location='cpu')
    model.load_state_dict(state_dict, strict=False)
    model.to(args.device)

    # Encode items and init item embeddings
    item_embeddings = encode_all_items(model.longformer, tokenizer, tokenized_items, args)
    model.init_item_embedding(item_embeddings)
    model.to(args.device)

    if args.mode == 'eval':
        eval_data_collator = EvalDataCollatorWithPadding(tokenizer, tokenized_items)
        test_data = RecformerEvalDataset(train, val, test, mode='test', collator=eval_data_collator)
        test_loader = DataLoader(test_data, batch_size=args.batch_size, collate_fn=test_data.collate_fn)

        test_metrics = evaluate(model, test_loader, args)
        print(f'\nTest Results:')
        for k, v in test_metrics.items():
            print(f'  {k}: {v:.4f}')

    elif args.mode == 'predict':
        if args.user_id is None:
            # Pick a random user from the test set
            sample_user = list(test.keys())[0]
            print(f'No user_id specified, using user {sample_user}')
            args.user_id = sample_user

        user_id = args.user_id
        if user_id not in train:
            print(f'User {user_id} not found in training data.')
            return

        item_seq = train[user_id]
        if user_id in val:
            item_seq = item_seq + val[user_id]

        print(f'\nUser {user_id} interaction history ({len(item_seq)} items):')
        for idx, item_id in enumerate(item_seq):
            original_id = id2item.get(item_id, f"item_{item_id}")
            meta = item_meta_dict.get(original_id, {})
            title = meta.get('title', 'N/A')
            print(f'  [{idx + 1}] {original_id}: {title}')

        if user_id in test:
            ground_truth_id = test[user_id][0] if isinstance(test[user_id], list) else test[user_id]
            gt_original = id2item.get(ground_truth_id, f"item_{ground_truth_id}")
            gt_meta = item_meta_dict.get(gt_original, {})
            print(f'\nGround truth next item: {gt_original} - {gt_meta.get("title", "N/A")}')

        results = predict_next_item(model, tokenizer, tokenized_items, item_seq, id2item, item_meta_dict, args, top_k=args.top_k)

        print(f'\nTop-{args.top_k} predicted next items:')
        for rank, r in enumerate(results):
            title = r['metadata'].get('title', 'N/A')
            print(f'  [{rank + 1}] {r["item_id"]} (score: {r["score"]:.4f}) - {title}')


if __name__ == "__main__":
    main()
