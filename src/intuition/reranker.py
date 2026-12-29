"""Optional local cross-encoder for ranking visible evidence."""

import json
from pathlib import Path


class LocalReranker:
    def __init__(self, model_dir: Path):
        import torch
        from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerFast

        self.torch = torch
        tokenizer_config = json.loads((model_dir / "tokenizer_config.json").read_text("utf-8"))
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(model_dir / "tokenizer.json"),
            **{key: value for key, value in tokenizer_config.items() if key.endswith("_token")},
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            local_files_only=True,
            use_safetensors=True,
            reference_compile=False,
        ).eval()
        if self.model.config.num_labels != 1:
            raise ValueError("The reranker must return a single relevance logit per passage")

    def __call__(self, query, excerpts):
        inputs = self.tokenizer(
            [query] * len(excerpts),
            excerpts,
            padding=True,
            truncation=True,
            max_length=384,
            return_tensors="pt",
        )
        with self.torch.inference_mode():
            return self.model(**inputs).logits.flatten().tolist()
