        elif norm_type == "rmsnorm":
            self.norm1 = RMSNorm(d_model)
            if use_cross_attention:
                self.norm2 = RMSNorm(d_model)
            self.norm3 = RMSNorm(d_model)
