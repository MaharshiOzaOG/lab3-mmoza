        # Initialize weights
        self.apply(self._init_weights)
        # GPT-2 trick: every residual branch ends in a projection that ADDS to x.
        # With 2 adds per layer, shrink those by 1/sqrt(2L) so the residual
        # stream's variance doesn't grow with depth.
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("linear2.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.num_layers) ** 0.5)
