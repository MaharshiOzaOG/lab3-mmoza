"""Apply guide solutions to a repo copy, stage by stage. usage: apply.py REPO STAGE"""
import re, sys, pathlib
REPO = pathlib.Path(sys.argv[1]); STAGE = int(sys.argv[2]); SOL = pathlib.Path(__file__).parent / "solutions_peek_after_trying"

def snip(name): return (SOL / name).read_text()

def block_end(lines, i):
    """i = index of a 'def'/'class' header. Return index after the block."""
    ind = len(lines[i]) - len(lines[i].lstrip())
    bal = 0; j = i
    while True:  # finish signature
        bal += lines[j].count("(") - lines[j].count(")")
        if bal <= 0 and lines[j].rstrip().endswith(":"): break
        j += 1
    j += 1
    while j < len(lines):
        s = lines[j]
        if s.strip() and (len(s) - len(s.lstrip())) <= ind: break
        j += 1
    while lines[j-1].strip() == "": j -= 1
    return j

def replace_def(path, header_regex, new, nth=0):
    p = REPO / path; lines = p.read_text().split("\n")
    hits = [i for i, l in enumerate(lines) if re.match(header_regex, l)]
    i = hits[nth]; j = block_end(lines, i)
    lines[i:j] = new.rstrip("\n").split("\n"); p.write_text("\n".join(lines))

def replace_lines(path, old, new):
    p = REPO / path; t = p.read_text()
    assert t.count(old) == 1, (path, old[:60], t.count(old)); p.write_text(t.replace(old, new))

LM, TR, ATT = "src/model/language_model.py", "src/components/transformer.py", "src/components/attention.py"
FF, POS = "src/components/feedforward.py", "src/components/positional.py"

if STAGE >= 1:
    replace_def(LM, r"    def _init_weights", snip("01_init.py"))
    replace_lines(LM, "        # Initialize weights\n        self.apply(self._init_weights)\n", snip("01_init_scaled.py"))
if STAGE >= 2:
    replace_lines(TR, '''        elif norm_type == "rmsnorm":
            self.norm1 = None  # STUDENT TODO
            if use_cross_attention:
                self.norm2 = None  # STUDENT TODO
            self.norm3 = None  # STUDENT TODO
''', snip("02_rms_layer.py"))
    replace_lines(LM, '''        elif config.norm_type == "rmsnorm":
            from ..components import RMSNorm
            self.final_norm = None  # STUDENT TODO
''', snip("02_rms_model.py"))
if STAGE >= 3:
    replace_def(FF, r"class GLUFeedForward", snip("03_glu_class.py"))
    t = snip("03_create_ffn.py")
    if STAGE < 7:  # moe branches arrive in stage 7
        t = t.split('    elif ffn_type == "moe":')[0] + '    else:\n        raise ValueError(f"Unknown FFN type: {ffn_type}")\n'
    p = REPO / FF; s = p.read_text()
    a = s.index('    if ffn_type == "standard":'); b = s.index('        raise ValueError(f"Unknown FFN type: {ffn_type}")\n') + len('        raise ValueError(f"Unknown FFN type: {ffn_type}")\n')
    p.write_text(s[:a] + t + s[b:])
if STAGE >= 4:
    replace_def(POS, r"class RotaryPositionalEmbedding", snip("04_rope_class.py"))
    replace_lines(LM, '''        elif config.pos_encoding_type == "rope":
            # RoPE is applied in attention, so we just store it
            self.pos_encoding = None  # STUDENT TODO (use head_dim)
''', snip("04_rope_model_init.py"))
    replace_def(ATT, r"    def forward", snip("04_mha_forward.py"), nth=1)  # nth=1: MHA (0 = SDPA)
    replace_def(TR, r"    def forward", snip("04_layer_forward.py"), nth=1)  # nth=1: decoder layer
    replace_def(LM, r"    def forward", snip("04_model_forward.py"))
if STAGE >= 5:
    replace_def(ATT, r"class GroupedQueryAttention", snip("05_gqa_class.py"))
    replace_lines(TR, '''        elif attention_type == "gqa":
            if num_kv_heads is None:
                num_kv_heads = num_heads // 2
            self.self_attention = None  # STUDENT TODO
''', snip("05_layer_init.py"))
if STAGE >= 6:
    replace_def(ATT, r"def create_causal_mask", snip("06_causal_mask.py"))
    replace_def(ATT, r"    def forward", snip("06_mha_forward.py"), nth=1)
    replace_def(ATT, r"    def forward", snip("06_gqa_forward.py"), nth=2)
    replace_def(TR, r"    def forward", snip("06_layer_forward.py"), nth=1)
    replace_def(POS, r"    def forward", snip("06_sin_forward.py"), nth=0)
    replace_def(LM, r"    def forward", snip("06_model_forward.py"))
    replace_def(LM, r"    def generate", snip("06_generate.py"))
if STAGE >= 7:
    replace_def(FF, r"class MixtureOfExperts", snip("07_moe_class.py") + "\n\n\n" + snip("07_deepseek_class.py"))
    replace_lines(TR, '''        ffn_type: str = "standard",
        use_cross_attention: bool = False,
    ):''', '''        ffn_type: str = "standard",
        use_cross_attention: bool = False,
        num_experts: int = 8,
        top_k_experts: int = 2,
    ):''')
    replace_lines(TR, '''        self.ffn = create_ffn(ffn_type=ffn_type,d_model=d_model, d_ff=d_ff, dropout=dropout, activation=activation)  # STUDENT TODO
''', snip("07_layer_ffn.py"))
    replace_lines(LM, '''                                            use_cross_attention=False,
''', '''                                            use_cross_attention=False,
                                            num_experts=config.num_experts,
                                            top_k_experts=config.top_k_experts,
''')
    replace_lines("src/model/config.py", '''valid_ffn_types = ["standard", "glu", "swiglu", "geglu", "moe"]''',
                  '''valid_ffn_types = ["standard", "glu", "swiglu", "geglu", "moe", "moe_ds"]''')
    replace_lines("src/training/trainer.py", '''            raw_loss = loss.detach()
            loss = loss / self.gradient_accumulation_steps
''', snip("07_trainer.py"))
print("applied stage", STAGE)
