        elif config.norm_type == "rmsnorm":
            from ..components import RMSNorm
            self.final_norm = RMSNorm(config.d_model)
