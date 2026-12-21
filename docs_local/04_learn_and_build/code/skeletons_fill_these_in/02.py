# src/components/transformer.py, TransformerDecoderLayer.__init__ (lines 242-246)
        elif norm_type == "rmsnorm":
            self.norm1 = ...  # TODO
            if use_cross_attention:
                self.norm2 = ...  # TODO
            self.norm3 = ...  # TODO

# src/model/language_model.py, TransformerLanguageModel.__init__ (lines 97-99)
        elif config.norm_type == "rmsnorm":
            from ..components import RMSNorm
            self.final_norm = ...  # TODO

# then in your YAML:  norm_type: "rmsnorm"
