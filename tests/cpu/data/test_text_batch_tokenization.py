#!/usr/bin/env python
"""The raw-text tokenize stage in batches: :func:`build_text_batch_processor` emits the row each document gets on its
own, and :func:`valid_token_rows` judges an Arrow batch as :func:`is_valid_example` judges its rows."""

import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline.rejected_rows import build_rejection_row, is_valid_example, valid_token_rows
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

_EOS = 7


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _document_ids(text: str) -> list[int]:
    """Ids that depend on each word, so rows swapped or shifted inside a batch do not compare equal."""
    return [10 + sum(map(ord, word)) % 1000 for word in text.split()]


class _WordTokenizer:
    """Whitespace tokenizer taking one document or a batch, as a ``transformers`` tokenizer does."""

    name_or_path = "org/word-tokenizer"
    vocab_size = 32000
    eos_token_id = _EOS
    chat_template = "{{ messages }}"

    def __init__(self):
        self.batch_sizes: list[int] = []

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        if isinstance(text, str):
            return {"input_ids": _document_ids(text), "attention_mask": [1] * len(text.split())}
        self.batch_sizes.append(len(text))
        return {"input_ids": [_document_ids(document) for document in text]}


_DOCUMENTS = ["alpha beta gamma", "", "one two three four five six", None, "solo", "   ", "x y z w"]


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("truncate", [True, False])
def test_batch_rows_match_each_document_alone(append_eos, truncate):
    max_length = 4
    tokenizer = _WordTokenizer()
    process = build_text_batch_processor(tokenizer, max_length, append_eos=append_eos, truncate=truncate)

    batch = process({"text": _DOCUMENTS, "id": list(range(len(_DOCUMENTS)))})

    expected = []
    for document in _DOCUMENTS:
        if not isinstance(document, str) or not document:
            expected.append(build_rejection_row())
            continue
        ids = _document_ids(document)
        if truncate:
            ids = ids[: max_length - 1 if append_eos else max_length]
        ids = ids + [_EOS] if append_eos else ids
        expected.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    assert batch == {
        "input_ids": [row["input_ids"] for row in expected],
        "attention_mask": [row["attention_mask"] for row in expected],
    }
    # One call for the batch's non-empty documents, the whitespace-only one among them.
    assert tokenizer.batch_sizes == [5]


def test_batch_of_only_empty_documents_makes_no_tokenizer_call():
    tokenizer = _WordTokenizer()
    batch = build_text_batch_processor(tokenizer, 8)({"text": ["", None]})
    assert batch == {"input_ids": [[0], [0]], "attention_mask": [[0], [0]]}
    assert tokenizer.batch_sizes == []


def test_a_batch_without_the_text_column_is_all_rejection_rows():
    batch = build_text_batch_processor(_WordTokenizer(), 8)({"body": ["a b", "c"]})
    assert batch == {"input_ids": [[0], [0]], "attention_mask": [[0], [0]]}


def test_a_mistyped_text_field_is_refused_by_name():
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=6, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"body": ["a b", "c"]}), _WordTokenizer(), config)


def test_an_over_length_document_keeps_its_eos_under_truncation():
    batch = build_text_batch_processor(_WordTokenizer(), 3)({"text": ["a b c d e"]})
    assert batch["input_ids"] == [[*_document_ids("a b"), _EOS]]


_TOKEN_ROWS = [
    {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1]},
    build_rejection_row(),
    {"input_ids": [5, 6, 0], "attention_mask": [1, 1, 0]},  # a padded real row
    {"input_ids": [], "attention_mask": []},
    {"input_ids": None, "attention_mask": None},
    {"input_ids": [9], "attention_mask": None},
    {"input_ids": [9, 9], "attention_mask": [0, 0]},
    {"input_ids": [0], "attention_mask": [1]},
    {"input_ids": None, "attention_mask": [1]},
    {"input_ids": [3], "attention_mask": []},
]


def _token_table(rows) -> pa.Table:
    return pa.table(
        {
            "input_ids": pa.array([row["input_ids"] for row in rows], type=pa.list_(pa.int32())),
            "attention_mask": pa.array([row["attention_mask"] for row in rows], type=pa.list_(pa.int8())),
        }
    )


def test_valid_token_rows_agrees_with_the_row_predicate():
    table = _token_table(_TOKEN_ROWS)
    expected = [is_valid_example(row) for row in _TOKEN_ROWS]
    assert True in expected and False in expected
    assert valid_token_rows(table["input_ids"], table["attention_mask"]).to_pylist() == expected


def test_valid_token_rows_reads_a_sliced_and_chunked_batch():
    """A map batch is a slice of a worker's shard, whose list offsets do not start at zero."""
    table = pa.concat_tables([_token_table(_TOKEN_ROWS[:4]), _token_table(_TOKEN_ROWS[4:])]).slice(2, 7)
    expected = [is_valid_example(row) for row in _TOKEN_ROWS[2:9]]
    assert valid_token_rows(table["input_ids"], table["attention_mask"]).to_pylist() == expected


def test_valid_token_rows_without_a_mask_reads_input_ids_alone():
    table = _token_table(_TOKEN_ROWS)
    expected = [is_valid_example({"input_ids": row["input_ids"]}) for row in _TOKEN_ROWS]
    assert valid_token_rows(table["input_ids"]).to_pylist() == expected


def test_valid_token_rows_refuses_a_column_it_cannot_judge():
    prompts = pa.chunked_array([pa.array(["hello", ""])])
    with pytest.raises(TypeError, match="is_valid_example"):
        valid_token_rows(prompts)


@pytest.mark.parametrize("num_proc", [1, 2])
def test_tokenize_dataset_keeps_document_order_and_drops_empty_rows(num_proc):
    """Through the map and the filter: every kept row is its document's, in the corpus's order, at any batch cut."""
    documents = [f"doc {index} " + "w " * (index % 7) if index % 5 else "" for index in range(2500)]
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=6, num_proc=num_proc)

    tokenized = tokenize_dataset(Dataset.from_dict({"text": documents}), _WordTokenizer(), config)

    expected = [[*_document_ids(document)[:5], _EOS] for document in documents if document]
    assert tokenized["input_ids"] == expected
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]
    assert tokenized.format["type"] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
