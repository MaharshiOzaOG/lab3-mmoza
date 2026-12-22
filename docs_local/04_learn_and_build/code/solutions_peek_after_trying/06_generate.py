    def generate(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=None,
                 top_p=None, do_sample=True, use_cache=True):
        self.eval()
        generated = input_ids
        past = None
        max_len = self.config.max_seq_len

        with torch.no_grad():
            for _ in range(max_new_tokens):
                if not use_cache:
                    logits, _ = self(generated[:, -max_len:])        # old way: whole sequence again
                else:
                    if past is None:
                        inp = generated[:, -max_len:]                 # step 1 ("prefill"): whole prompt
                    else:
                        inp = generated[:, -1:]                       # later steps: ONLY the new token
                    logits, _, past = self(inp, past_kvs=past, use_cache=True)
                    if past[0][0].size(2) >= max_len:                 # positions run out at max_seq_len:
                        past = None                                   # re-encode the last window next step
                logits = logits[:, -1, :]

                # ---- unchanged from here: temperature, top-k, sampling, EOS ----
                logits = logits / temperature
                if top_k is not None:
                    top_k_values, _ = torch.topk(logits, top_k, dim=-1)
                    min_top_k = top_k_values[:, -1].unsqueeze(-1)
                    logits = torch.where(logits < min_top_k, torch.full_like(logits, float("-inf")), logits)
                # (top-p: still the Phase 0 TODO)
                if do_sample:
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=-1)
                if (next_token == self.config.eos_token_id).all():
                    break
        return generated
