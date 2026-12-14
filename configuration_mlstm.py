from transformers import PretrainedConfig


class MLSTMConfig(PretrainedConfig):
    model_type = "mlstm_custom"  # "xlstm" is already taken by transformers

    def __init__(self, vocab_size=32000, embed_dim=256, num_blocks=8, num_heads=4,
                 tie_word_embeddings=True, **kwargs):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        kwargs.setdefault("use_cache", False)  # no incremental decoding
        super().__init__(**kwargs)
        self.tie_word_embeddings = tie_word_embeddings
