    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            ...  # TODO: weights ~ Normal(0, 0.02)
            if module.bias is not None:
                ...  # TODO: biases = 0
        elif isinstance(module, nn.Embedding):
            ...  # TODO: weights ~ Normal(0, 0.02)
            ...  # TODO (nice to have): keep the padding_idx row at 0

# BONUS, right after  self.apply(self._init_weights)  in __init__ (line 114):
#   TODO: loop over self.named_parameters(); for names ending in "out_proj.weight" or
#         "linear2.weight" (the two projections that ADD into the residual stream),
#         re-init with std = 0.02 / sqrt(2 * num_layers)
