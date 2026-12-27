from transformers import PretrainedConfig


class Dory2Config(PretrainedConfig):
    model_type = "dory2"

    def __init__(
        self,
        vocab_size=131072,
        hidden_size=3072,
        intermediate_size=12288,
        num_hidden_layers=52,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="relu2",
        max_position_embeddings=262144,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        layer_types=None,
        linear_num_key_heads=8,
        linear_num_value_heads=96,
        linear_key_head_dim=64,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        n_input_layers=14,
        n_recurrent_layers=24,
        n_output_layers=14,
        n_recurrent_loops=4,
        loop_conditioning_hidden_size=256,
        loop_conditioning_max_loops=4,
        loop_adapter_rank=256,
        loop_input_mixing=True,
        recurrent_kv_cache_mode="per_loop",
        bos_token_id=1,
        eos_token_id=11,
        pad_token_id=11,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.tie_word_embeddings = tie_word_embeddings
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_num_householder = linear_num_householder
        self.n_input_layers = n_input_layers
        self.n_recurrent_layers = n_recurrent_layers
        self.n_output_layers = n_output_layers
        self.n_recurrent_loops = n_recurrent_loops
        self.loop_conditioning_hidden_size = loop_conditioning_hidden_size
        self.loop_conditioning_max_loops = loop_conditioning_max_loops
        self.loop_adapter_rank = loop_adapter_rank
        self.loop_input_mixing = loop_input_mixing
        self.recurrent_kv_cache_mode = recurrent_kv_cache_mode
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        # Dory2's released config mixes mixer kinds and per-block MLP entries in
        # `layer_types`; bypass transformers' standard layer-type validation.
        self.layer_types = layer_types
