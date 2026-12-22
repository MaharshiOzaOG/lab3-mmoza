            raw_loss = loss.detach()                       # metrics stay pure cross-entropy
            aux = sum(getattr(layer.ffn, "aux_loss", 0.0) for layer in self.model.layers)
            loss = loss + self.config.get("moe_aux_coef", 0.01) * aux
            loss = loss / self.gradient_accumulation_steps
