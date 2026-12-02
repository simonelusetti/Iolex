"""Dataset builders, tokenization cache, and batch loaders for the 7 paper corpora."""
from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict, Sequence, Value, concatenate_datasets, load_dataset, load_from_disk
from huggingface_hub import hf_hub_download
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

from .encoders import canonical_family, resolve_tokenizer

PAD_TAG = "-100"
BEIR_SETS = ("scifact", "nfcorpus", "fiqa")

PILE_REPO = "EleutherAI/pile_val_test"
PILE_CONTEXT_TOKENS = 128
PILE_TRAIN_WINDOWS = 6_000
PILE_EVAL_WINDOWS = 1_000
PILE_SHUFFLE_BUFFER = 10_000
PILE_WINDOW_SEED = 1729

TAG_ORDER = {
    "conll2003": ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"],
    "wikiann": ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"],
    "movie_rationales": ["not rationale", "rationale"],
}

ENTITY_TAGS_CONLL2003 = [t for t in TAG_ORDER["conll2003"] if t != "O"]


def _holdout(rows: list[dict], frac: float = 0.1, seed: int = 0) -> DatasetDict:
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    k = max(1, int(len(rows) * frac))
    return DatasetDict({"train": Dataset.from_list(rows[k:]), "test": Dataset.from_list(rows[:k])})


def _find_sublist(haystack: list[str], needle: list[str]) -> tuple[int | None, int | None]:
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i : i + len(needle)] == needle:
            return i, i + len(needle)
    return None, None


# ---------------------------------------------------------------------------
# Dataset builders (Table 1)
# ---------------------------------------------------------------------------

def build_conll2003() -> DatasetDict:
    files = {
        s: hf_hub_download("eriktks/conll2003", f"conll2003/{s}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
        for s in ("train", "validation", "test")
    }
    ds = load_dataset("parquet", data_files=files).rename_column("ner_tags", "labels")
    ds = ds.remove_columns(["id", "pos_tags", "chunk_tags"])
    names = TAG_ORDER["conll2003"]
    ds = ds.map(lambda ex: {"labels": [names[int(i)] for i in ex["labels"]]}, desc="Naming CoNLL-2003 tags")
    return DatasetDict({"train": ds["train"], "test": concatenate_datasets([ds["validation"], ds["test"]])})


def build_wikiann() -> DatasetDict:
    ds = load_dataset("wikiann", "en").rename_column("ner_tags", "labels").remove_columns(["spans", "langs"])
    names = TAG_ORDER["wikiann"]
    ds = ds.map(lambda ex: {"labels": [names[int(i)] for i in ex["labels"]]}, desc="Naming WikiANN tags")
    return DatasetDict({"train": ds["train"], "test": concatenate_datasets([ds["validation"], ds["test"]])})


def build_conll2000() -> DatasetDict:
    import nltk
    from nltk.corpus import conll2000

    try:
        conll2000.fileids()
    except LookupError:
        nltk.download("conll2000", quiet=True)

    def _load(fileid: str) -> Dataset:
        return Dataset.from_list([
            {"tokens": [w for w, _, _ in sent], "labels": [tag for _, _, tag in sent]}
            for sent in conll2000.iob_sents(fileid)
        ])

    return DatasetDict({"train": _load("train.txt"), "test": _load("test.txt")})


def build_movie_rationales() -> DatasetDict:
    files = {
        s: hf_hub_download("eraser-benchmark/movie_rationales", f"default/{s}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
        for s in ("train", "validation", "test")
    }
    raw = load_dataset("parquet", data_files=files)
    names = TAG_ORDER["movie_rationales"]

    def _align(ex: dict) -> dict:
        words = ex["review"].split()
        rat = [0] * len(words)
        for phrase in ex["evidences"]:
            s, e = _find_sublist(words, phrase.split())
            if s is not None:
                rat[s:e] = [1] * (e - s)
        return {"tokens": words, "labels": [names[r] for r in rat]}

    mapped = raw.map(_align, remove_columns=["review", "label", "evidences"], desc="Aligning rationales")
    return DatasetDict({"train": mapped["train"], "test": concatenate_datasets([mapped["validation"], mapped["test"]])})


def build_stsb() -> DatasetDict:
    ds = load_dataset("sentence-transformers/stsb")

    def _melt(split: Dataset) -> Dataset:
        rows = [{"tokens": s.split()} for ex in split for s in (ex["sentence1"], ex["sentence2"]) if s.split()]
        return Dataset.from_list(rows)

    return DatasetDict({"train": _melt(ds["train"]), "test": _melt(concatenate_datasets([ds["validation"], ds["test"]]))})


def build_beir_queries() -> DatasetDict:
    rows = []
    for name in BEIR_SETS:
        train_ids = set(map(str, load_dataset(f"BeIR/{name}-qrels", split="train")["query-id"]))
        q = load_dataset(f"BeIR/{name}", "queries", split="queries")
        rows.extend({"tokens": t.split()} for i, t in zip(q["_id"], q["text"]) if i in train_ids and t.split())
    return _holdout(rows)


def text_fragments(text: str) -> list[str]:
    """Whitespace-prefixed word fragments whose concatenation reproduces text (exact BPE match for Pythia)."""
    return re.findall(r"\s*\S+", text)


def pile_windows(
    split: str,
    tokenizer: PreTrainedTokenizerBase,
    count: int,
    context_tokens: int = PILE_CONTEXT_TOKENS,
    seed: int = PILE_WINDOW_SEED,
) -> list[dict]:
    stream = load_dataset(PILE_REPO, split=split, streaming=True).shuffle(seed=seed, buffer_size=PILE_SHUFFLE_BUFFER)
    rng = random.Random(seed)
    rows: list[dict] = []
    min_frags = context_tokens + 1
    cand_frags = 2 * context_tokens + 32

    for ex in stream:
        frags = text_fragments(ex["text"])
        if len(frags) < min_frags:
            continue
        start = rng.randint(0, len(frags) - min_frags)
        enc = tokenizer(frags[start : start + cand_frags], is_split_into_words=True, add_special_tokens=False)
        if len(enc["input_ids"]) <= context_tokens:
            continue
        ids = enc["input_ids"][:context_tokens]
        rows.append({
            "ids": ids,
            "attn_mask": [1] * context_tokens,
            "word_ids": enc.word_ids()[:context_tokens],
            "tokens": tokenizer.convert_ids_to_tokens(ids),
            "target_id": int(enc["input_ids"][context_tokens]),
        })
        if len(rows) >= count:
            break
    if len(rows) < count:
        raise RuntimeError(f"Requested {count} Pile {split} windows, got {len(rows)}")
    return rows


def build_pile_causal() -> DatasetDict:
    tok = resolve_tokenizer("pythia")
    rows = [{k: v for k, v in r.items() if k != "target_id"} for r in pile_windows("validation", tok, PILE_TRAIN_WINDOWS)]
    return _holdout(rows)


BUILDERS = {
    "conll2003": build_conll2003,
    "wikiann": build_wikiann,
    "conll2000": build_conll2000,
    "movie_rationales": build_movie_rationales,
    "stsb": build_stsb,
    "beir_queries": build_beir_queries,
    "pile_causal": build_pile_causal,
}


# ---------------------------------------------------------------------------
# Tokenization, caching, and dataloaders
# ---------------------------------------------------------------------------

def _encode_dataset(ds: DatasetDict, tokenizer: PreTrainedTokenizerBase, family: str, max_length: int) -> DatasetDict:
    prefix_ids = tokenizer.encode("query: ", add_special_tokens=False) if family == "e5" else []

    def _encode(ex: dict) -> dict:
        enc = tokenizer(ex["tokens"], truncation=True, max_length=max(1, max_length - len(prefix_ids)), is_split_into_words=True)
        ids, wids = enc["input_ids"], enc.word_ids()
        lead = 1 if (prefix_ids and ids and ids[0] == tokenizer.cls_token_id) else 0
        ids = ids[:lead] + prefix_ids + ids[lead:]
        wids = wids[:lead] + [None] * len(prefix_ids) + wids[lead:]
        out = {
            "ids": ids,
            "attn_mask": [1] * len(ids),
            "tokens": tokenizer.convert_ids_to_tokens(ids),
            "word_ids": wids,
        }
        if "labels" in ex and ex["labels"] is not None:
            out["labels"] = [PAD_TAG if w is None else str(ex["labels"][w]) for w in wids]
        return out

    return DatasetDict({
        split: d.map(_encode, remove_columns=d.column_names, load_from_cache_file=False, desc=f"Tokenizing {split}")
        for split, d in ds.items()
    })


def _strip_specials(ds: DatasetDict, tokenizer: PreTrainedTokenizerBase) -> DatasetDict:
    def _strip(ex: dict) -> dict:
        mask = tokenizer.get_special_tokens_mask(ex["ids"], already_has_special_tokens=True)
        return {k: [v[i] for i, sp in enumerate(mask) if not sp] for k, v in ex.items()}

    return DatasetDict({split: d.map(_strip, desc=f"Stripping specials ({split})") for split, d in ds.items()})


def load_tokenized_dataset(
    dataset_name: str,
    family: str,
    tokenizer: PreTrainedTokenizerBase,
    cache_dir: str | Path,
    max_length: int = 512,
    keep_special: bool = False,
    rebuild: bool = False,
) -> DatasetDict:
    fam = canonical_family(family)
    cache_path = Path(cache_dir) / f"{dataset_name}_fam={fam}_len={max_length}"
    if cache_path.exists() and not rebuild:
        ds = load_from_disk(cache_path)
    else:
        raw = BUILDERS[dataset_name]()
        feats = raw["train"].features.copy()
        if "labels" in feats:
            feats["labels"] = Sequence(Value("string"))
            raw = raw.cast(feats)
        if {"ids", "attn_mask", "tokens", "word_ids"}.issubset(raw["train"].column_names):
            ds = raw
        else:
            ds = _encode_dataset(raw, tokenizer, fam, max_length)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        ds.save_to_disk(cache_path)

    return ds if keep_special else _strip_specials(ds, tokenizer)


def collate_batch(batch: list[dict]) -> dict:
    out = {
        "ids": pad_sequence([torch.as_tensor(x["ids"], dtype=torch.long) for x in batch], batch_first=True, padding_value=0),
        "attn_mask": pad_sequence([torch.as_tensor(x["attn_mask"], dtype=torch.long) for x in batch], batch_first=True, padding_value=0),
        "word_ids": pad_sequence(
            [torch.as_tensor([-1 if w is None else w for w in x["word_ids"]], dtype=torch.long) for x in batch],
            batch_first=True,
            padding_value=-1,
        ),
    }
    if "labels" in batch[0]:
        max_len = max(len(x["labels"]) for x in batch)
        out["labels"] = [x["labels"] + [PAD_TAG] * (max_len - len(x["labels"])) for x in batch]
    if "target_id" in batch[0]:
        out["target_id"] = torch.tensor([x["target_id"] for x in batch], dtype=torch.long)
    return out


def make_dataloaders(ds: DatasetDict, batch_size: int, num_workers: int, shuffle: bool, device: str) -> tuple[DataLoader, DataLoader]:
    pin = device.startswith("cuda")
    persist = num_workers > 0
    train_dl = DataLoader(
        ds["train"], batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        collate_fn=collate_batch, pin_memory=pin, persistent_workers=persist,
    )
    order = sorted(range(len(ds["test"])), key=lambda i: len(ds["test"][i]["ids"]))
    test_dl = DataLoader(
        ds["test"], batch_size=batch_size, sampler=order, num_workers=num_workers,
        collate_fn=collate_batch, pin_memory=pin, persistent_workers=persist,
    )
    return train_dl, test_dl


# ---------------------------------------------------------------------------
# Held-out evaluation loaders (STS-B pairs, BEIR retrieval, Pile test windows)
# ---------------------------------------------------------------------------

def encode_word_batch(
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    family: str,
    device: str,
    keep_special: bool = False,
    max_length: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode raw strings into word-aligned (ids, attn_mask, word_ids) matching training preprocessing."""
    fam = canonical_family(family)
    prefix = tokenizer.encode("query: ", add_special_tokens=False) if fam == "e5" else []
    ids_l, wid_l = [], []
    for text in texts:
        enc = tokenizer(
            text.split(),
            is_split_into_words=True,
            add_special_tokens=keep_special,
            truncation=True,
            max_length=max(1, max_length - len(prefix)),
        )
        ids, wids = enc["input_ids"], [-1 if w is None else w for w in enc.word_ids()]
        lead = 1 if (prefix and keep_special and ids and ids[0] == tokenizer.cls_token_id) else 0
        ids = ids[:lead] + prefix + ids[lead:]
        wids = wids[:lead] + [-1] * len(prefix) + wids[lead:]
        ids_l.append(torch.tensor(ids, dtype=torch.long))
        wid_l.append(torch.tensor(wids, dtype=torch.long))

    ids_t = pad_sequence(ids_l, batch_first=True, padding_value=tokenizer.pad_token_id).to(device)
    attn_t = pad_sequence([torch.ones_like(x) for x in ids_l], batch_first=True).to(device)
    wid_t = pad_sequence(wid_l, batch_first=True, padding_value=-1).to(device)
    return ids_t, attn_t, wid_t


def load_beir(name: str) -> tuple[list[str], list[str], list[str], list[str], dict[str, dict[str, int]]]:
    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in load_dataset(f"BeIR/{name}-qrels", split="test"):
        if row["score"] > 0:
            qrels[str(row["query-id"])][str(row["corpus-id"])] = int(row["score"])
    qtext = dict(zip(queries["_id"], queries["text"]))
    qids = [q for q in qrels if q in qtext]
    docs = [(t + " " + x).strip() for t, x in zip(corpus["title"], corpus["text"])]
    return list(map(str, corpus["_id"])), docs, qids, [qtext[q] for q in qids], qrels


def load_pile_test(tokenizer: PreTrainedTokenizerBase, cache_dir: str | Path, count: int = PILE_EVAL_WINDOWS) -> Dataset:
    cache_path = Path(cache_dir) / f"pile_causal_test_len={PILE_CONTEXT_TOKENS}_n={count}"
    if cache_path.exists():
        return load_from_disk(cache_path)
    ds = Dataset.from_list(pile_windows("test", tokenizer, count))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(cache_path)
    return ds
