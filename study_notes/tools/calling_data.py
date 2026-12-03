"""
Call trees for the two calling pipelines (single source of truth).

Each node is one CALL that really happens at run time, in execution order.

    d   = where the CALLEE is defined          (click the name)
    s   = the exact line in the CALLER that makes the call   (click the "called at" chip)
    nth = use the nth line that matches s (when the same text appears twice)

Spec syntax (same as links.py):
    path::Symbol@text          first line inside Symbol containing text
    path::Symbol@a..b          line range
    path@text                  first line in the file containing text
    torch:relpath@text         a line inside the INSTALLED PyTorch (linked to the same
                               commit on github.com/pytorch/pytorch)

Kinds (colour on the page):
    entry  you type a command          loop  a for-loop (children run N times)
    fn     your plain function/method  mod   your nn.Module (forward/__init__)
    disp   nn.Module.__call__ hop      torch PyTorch internal
    op     one tensor line in your code (no function of yours)
    out    something that leaves the program (file / terminal)
    note   explanation only            ref   "same as #N" (jump)
"""

# --------------------------------------------------------------------------- helpers


def N(name, d=None, s=None, k="fn", sum="", ret="", io="", ch=None, nth=1, warn=None,
      stage=None, closed=False, ref=None, runs=None):
    return dict(name=name, d=d, s=s, k=k, sum=sum, ret=ret, io=io, ch=ch or [], nth=nth,
                warn=warn, stage=stage, closed=closed, ref=ref, runs=runs)


def DISP(target, s, nth=1, sum_extra="", ch=None, full=False, closed=False):
    """The hidden hop every `module(...)` call makes before it reaches `forward`."""
    hops = [
        N("nn.Module.__call__  =  _wrapped_call_impl", k="torch",
          d="torch:nn/modules/module.py@__call__: Callable[..., Any] = _wrapped_call_impl",
          sum="Python sees obj(...). It looks up type(obj).__call__. nn.Module sets __call__ = _wrapped_call_impl "
              "(this line). Your classes inherit it - you never wrote __call__."),
        N("_wrapped_call_impl(self, *args)", k="torch",
          d="torch:nn/modules/module.py@def _wrapped_call_impl",
          s="torch:nn/modules/module.py@return self._call_impl(*args, **kwargs)",
          sum="If the module was torch.compile'd, jump to the compiled version; otherwise call _call_impl."),
        N("_call_impl:  forward_call = self.forward", k="torch",
          d="torch:nn/modules/module.py@def _call_impl",
          s="torch:nn/modules/module.py@forward_call = (self._slow_forward",
          sum="Fetches self.forward. Because self is YOUR class, Python's attribute lookup finds YOUR forward "
              "(method resolution order), not nn.Module.forward - like a virtual-function / vtable lookup."),
        N("no hooks registered  →  return forward_call(*args, **kwargs)", k="torch",
          s="torch:nn/modules/module.py@return forward_call(*args, **kwargs)",
          sum="Fast path: no forward/backward hooks exist (true in this lab), so it jumps straight into your "
              "forward with the same arguments. With hooks it would run pre-hooks, forward, then post-hooks."),
    ]
    return N(
        f"⚡ module call  →  {target}.forward", k="disp", s=s, nth=nth, closed=closed and not full,
        sum=("This line calls an nn.Module object like a function. That does NOT jump to forward directly: "
             "it goes through nn.Module.__call__ (inherited), which ends in self.forward(...). "
             + sum_extra).strip(),
        ret=f"whatever {target}.forward returns, unchanged",
        ch=(hops if full else [hops[0]]) + [_called_from_call_impl(c) for c in (ch or [])],
    )


CALL_IMPL = "torch:nn/modules/module.py@return forward_call(*args, **kwargs)"


def _called_from_call_impl(node):
    """The real caller of every forward() is this line inside nn.Module._call_impl."""
    if node["k"] in ("mod", "torch", "ref") and not node["s"]:
        node["s"] = CALL_IMPL
    return node


# --------------------------------------------------------------------------- shared subtrees


def tokenizer_load(site, root=""):
    return N("load_tokenizer(path)", d=f"{root}src/tokenizer/loading.py::load_tokenizer", s=site,
             sum="Reads the tokenizer JSON, picks the right class, and loads the vocabulary + merges.",
             io="path (str) → tokenizer object", ret="tokenizer: used to read vocab_size / pad / eos ids, and to encode / decode",
             ch=[
                 N("detect_tokenizer_type(path)", d=f"{root}src/tokenizer/loading.py::detect_tokenizer_type",
                   s=f"{root}src/tokenizer/loading.py::load_tokenizer@tokenizer_type = detect_tokenizer_type(",
                   sum="json.load the file and look at its 'model.type' / keys to decide char / bpe / byte_bpe.",
                   ret="'byte_bpe' for english_bytebpe_8k.json"),
                 N("ByteLevelBPETokenizer()", k="fn", d=f"{root}src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.__init__",
                   s=f"{root}src/tokenizer/loading.py::load_tokenizer@tokenizer = ByteLevelBPETokenizer()",
                   sum="Empty wrapper object; special ids default to PAD 0, BOS 1, EOS 2, UNK 3."),
                 N("tokenizer.load(path)", d=f"{root}src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.load",
                   s=f"{root}src/tokenizer/loading.py::load_tokenizer@tokenizer.load(tokenizer_path)",
                   sum="Builds the Hugging Face (Rust) Tokenizer from the JSON, then copies the special-token ids into Python attributes.",
                   ch=[
                       N("Tokenizer.from_file(path)", k="torch",
                         s=f"{root}src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.load@Tokenizer.from_file(path)",
                         sum="Hugging Face `tokenizers` library (Rust). Parses 8192 vocab entries + 7932 merge rules."),
                       N("_sync_from_tokenizer()", d=f"{root}src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer._sync_from_tokenizer",
                         s=f"{root}src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.load@self._sync_from_tokenizer()",
                         sum="Sets vocab_size = 8192 and looks up the ids of <PAD> <BOS> <EOS> <UNK>."),
                   ]),
             ])


def model_build(site, root="", closed=False):
    M = f"{root}src/model/language_model.py::TransformerLanguageModel.__init__"
    T = f"{root}src/components/transformer.py::TransformerDecoderLayer.__init__"
    A = f"{root}src/components/attention.py::MultiHeadAttention.__init__"
    F = f"{root}src/components/feedforward.py"
    return N("TransformerLanguageModel(model_config)  — BUILD", k="mod", d=M, s=site, stage="build", closed=closed,
             sum="🏗 THE MODEL IS BUILT HERE. Creating the object runs __init__, which creates every sub-module and "
                 "allocates every weight tensor (random values). Nothing is computed on data yet.",
             io="ModelConfig → nn.Module tree with 5 256 704 params (tiny)", ret="model object (weights on CPU until .to(device))",
             ch=[
                 N("nn.Module.__init__()", k="torch", s=f"{M}@super().__init__()",
                   d="torch:nn/modules/module.py@def __init__(self, *args: Any, **kwargs: Any)",
                   sum="Creates the bookkeeping dicts (_parameters, _buffers, _modules). Every later "
                       "`self.x = nn.Something(...)` is caught by Module.__setattr__ and registered as a child."),
                 N("nn.Embedding(8192, d, padding_idx=0)", k="torch", s=f"{M}@self.token_embedding = nn.Embedding(",
                   d="torch:nn/modules/sparse.py@class Embedding(Module)",
                   sum="Allocates the (vocab_size × d_model) table. Row i = the vector for token id i."),
                 N("SinusoidalPositionalEncoding(d, max_len, dropout)", k="mod", s=f"{M}@self.pos_encoding = SinusoidalPositionalEncoding(",
                   d=f"{root}src/components/positional.py::SinusoidalPositionalEncoding.__init__",
                   sum="Precomputes the (1, 512, d) sin/cos table once and stores it with register_buffer: saved in the "
                       "state_dict, moved by .to(device), but NOT a trainable parameter.",
                   ch=[N("register_buffer('pe', pe)", k="torch",
                         s=f"{root}src/components/positional.py::SinusoidalPositionalEncoding.__init__@self.register_buffer(",
                         sum="Registers a non-trainable tensor on the module.")]),
                 N("for _ in range(num_layers):  nn.ModuleList([...])", k="loop", s=f"{M}@for _ in range(config.num_layers)",
                   runs="num_layers = 4 (tiny) / 6 (small)",
                   sum="Builds one TransformerDecoderLayer per iteration; ModuleList registers them so their weights "
                       "are found by model.parameters() and state_dict().",
                   ch=[N("TransformerDecoderLayer(...)", k="mod", d=T, s=f"{M}@TransformerDecoderLayer(",
                         sum="One block: attention + FFN + 2 LayerNorms + dropout.",
                         ch=[
                             N("MultiHeadAttention(d, heads, dropout)", k="mod", d=A,
                               s=f"{T}@self.self_attention = MultiHeadAttention(",
                               sum="Creates q_proj, k_proj, v_proj, out_proj (each nn.Linear d×d) and the "
                                   "ScaledDotProductAttention sub-module.",
                               ch=[N("4 × nn.Linear(d, d)", k="torch", s=f"{A}@self.q_proj = nn.Linear(..self.out_proj = nn.Linear(",
                                     d="torch:nn/modules/linear.py@class Linear(Module)",
                                     sum="Each allocates weight (d×d) + bias (d)."),
                                   N("ScaledDotProductAttention(dropout)", k="mod", s=f"{A}@self.attention = ScaledDotProductAttention(",
                                     d=f"{root}src/components/attention.py::ScaledDotProductAttention.__init__",
                                     sum="No weights: only a Dropout. It is a Module so it can be called and switched train/eval.")]),
                             N("create_ffn('standard', ...)", d=f"{F}::create_ffn", s=f"{T}@self.ffn = create_ffn(",
                               sum="Factory: picks the FFN class from ffn_type.",
                               ret="PositionWiseFeedForward → stored as self.ffn",
                               ch=[N("PositionWiseFeedForward(d, d_ff, dropout, 'gelu')", k="mod",
                                     d=f"{F}::PositionWiseFeedForward.__init__", s=f"{F}::create_ffn@return PositionWiseFeedForward(",
                                     sum="linear1 (d→4d), linear2 (4d→d), activation, dropout.",
                                     ch=[N("get_activation('gelu')", d=f"{root}src/components/activation.py::get_activation",
                                           s=f"{F}::PositionWiseFeedForward.__init__@self.activation = get_activation(",
                                           sum="Dictionary lookup name → activation module.", ret="GELU() module")])]),
                             N("LayerNorm(d) ×2  (norm1, norm3)", k="mod", d=f"{root}src/components/normalization.py::LayerNorm.__init__",
                               s=f"{T}@self.norm1 = LayerNorm(d_model)",
                               sum="weight = ones(d), bias = zeros(d) as nn.Parameter. norm2 is only for cross-attention (unused)."),
                         ])]),
                 N("final_norm = LayerNorm(d)", k="mod", s=f"{M}@self.final_norm = LayerNorm(config.d_model)",
                   d=f"{root}src/components/normalization.py::LayerNorm.__init__", sum="One more LayerNorm after the last layer."),
                 N("lm_head = nn.Linear(d, 8192, bias=False)", k="torch", s=f"{M}@self.lm_head = nn.Linear(",
                   sum="Output projection d → vocab."),
                 N("weight tying", k="op", s=f"{M}@self.lm_head.weight = self.token_embedding.weight  # STUDENT TODO",
                   sum="lm_head.weight now IS the embedding table (same tensor object). One 8192×d matrix is used "
                       "at the input (row gather) and at the output (GEMM)."),
                 N("self.apply(self._init_weights)", k="torch", s=f"{M}@self.apply(self._init_weights)",
                   d="torch:nn/modules/module.py@def apply(self, fn",
                   sum="Walks every sub-module recursively and calls fn(module) on each.",
                   ch=[N("_init_weights(module)  ×every module", d=f"{root}src/model/language_model.py::TransformerLanguageModel._init_weights",
                         s="torch:nn/modules/module.py@fn(self)",
                         sum="All branches are `pass` (TODO) → PyTorch's default init stays (Embedding = N(0,1)).",
                         warn="F3: initial loss ≈ 202 instead of ≈ 9")]),
             ])


def model_forward(root="", closed=False):
    F_ = f"{root}src/model/language_model.py::TransformerLanguageModel.forward"
    L = f"{root}src/components/transformer.py::TransformerDecoderLayer.forward"
    MH = f"{root}src/components/attention.py::MultiHeadAttention.forward"
    SD = f"{root}src/components/attention.py::ScaledDotProductAttention.forward"
    FF = f"{root}src/components/feedforward.py::PositionWiseFeedForward.forward"
    LN = f"{root}src/components/normalization.py::LayerNorm.forward"

    def linear(name, site, what):
        return DISP("nn.Linear", site, ch=[N(f"nn.Linear.forward  ({name})", k="torch",
                                              d="torch:nn/modules/linear.py@def forward(self, input: Tensor)",
                                              sum=what,
                                              ch=[N("F.linear(input, weight, bias)", k="torch",
                                                    s="torch:nn/modules/linear.py@return F.linear(input, self.weight, self.bias)",
                                                    sum="ATen (C++) → cuBLAS on GPU / BLAS on CPU: one GEMM  y = x·Wᵀ + b.")])])

    def dropout(site, nth=1, what="Zeroes each element with prob p and scales the rest by 1/(1-p) in train(); identity in eval()."):
        return DISP("nn.Dropout", site, nth=nth, ch=[N("nn.Dropout.forward", k="torch",
                                                         d="torch:nn/modules/dropout.py@return F.dropout(", sum=what)])

    def layernorm(name, site, nth=1):
        return DISP("LayerNorm", site, nth=nth, ch=[N(f"LayerNorm.forward  ({name})", k="mod", d=LN,
            sum="Per token: mean and variance over the d features, normalise, then × weight + bias.",
            io="(B,T,d) → (B,T,d)",
            ch=[N("mean = torch.mean(x, -1)", k="op", s=f"{LN}@mean = torch.mean("),
                N("var = torch.var(x, -1, unbiased=False)", k="op", s=f"{LN}@var = torch.var("),
                N("(x − mean) / √(var + eps)", k="op", s=f"{LN}@x_norm = (x - mean) / torch.sqrt"),
                N("× weight + bias", k="op", s=f"{LN}@x_norm = x_norm * self.weight + self.bias")])])

    return N("TransformerLanguageModel.forward(input_ids, attention_mask)", k="mod", d=F_, stage="forward", closed=closed,
             sum="🧠 THE MODEL'S COMPUTATION STARTS HERE. ids → embedding → + position → masks → N decoder layers → "
                 "final norm → lm_head.",
             io="input_ids (B,T) int64 → logits (B,T,8192) float", ret="(logits, hidden_states=None) → back to the caller's `logits, _ = ...`",
             ch=[
                 N("batch_size, seq_len = input_ids.shape", k="op", s=f"{F_}@batch_size, seq_len = input_ids.shape"),
                 DISP("nn.Embedding", f"{F_}@x = self.token_embedding(input_ids)", ch=[
                     N("nn.Embedding.forward", k="torch", d="torch:nn/modules/sparse.py@return F.embedding(",
                       sum="A GATHER: for every id, copy row id of the 8192×d table. No multiply.", io="(B,T) → (B,T,d)")]),
                 DISP("SinusoidalPositionalEncoding", f"{F_}@x = self.pos_encoding(x)  # STUDENT", ch=[
                     N("SinusoidalPositionalEncoding.forward", k="mod",
                       d=f"{root}src/components/positional.py::SinusoidalPositionalEncoding.forward", io="(B,T,d) → (B,T,d)",
                       ch=[N("x + pe[:, :T]", k="op", s=f"{root}src/components/positional.py::SinusoidalPositionalEncoding.forward@x = x + self.pe[",
                             sum="Adds the precomputed sin/cos row of each position (broadcast over the batch)."),
                           dropout(f"{root}src/components/positional.py::SinusoidalPositionalEncoding.forward@return self.dropout(x)")])]),
                 N("create_causal_mask(T, device)", d=f"{root}src/components/attention.py::create_causal_mask",
                   s=f"{F_}@causal_mask = create_causal_mask(seq_len",
                   sum="Plain function (not a Module, so no __call__ hop). Lower-triangular ones: query i may see keys j ≤ i.",
                   ret="(1,1,T,T) → causal_mask"),
                 N("create_padding_mask(input_ids, 0)", d=f"{root}src/components/attention.py::create_padding_mask",
                   s=f"{F_}@padding_mask = create_padding_mask(input_ids",
                   sum="1 where the token is not PAD. Note: recomputed from input_ids; the attention_mask argument is only used as an on/off flag.",
                   ret="(B,1,1,T) → padding_mask", warn="F7"),
                 N("mask = causal_mask * padding_mask", k="op", s=f"{F_}@mask = causal_mask * padding_mask",
                   sum="Broadcast multiply → (B,1,T,T). This one mask is passed to every layer."),
                 N("for layer in self.layers:", k="loop", s=f"{F_}@for layer in self.layers:", runs="num_layers (4 tiny / 6 small)",
                   sum="Iterating a ModuleList yields the layer objects in order (ModuleList.__iter__). The OUTPUT x of "
                       "layer i is the INPUT x of layer i+1 - the residual stream.",
                   ch=[DISP("TransformerDecoderLayer", f"{F_}@x = layer(x, self_attn_mask=mask)  # STUDENT", ch=[
                       N("TransformerDecoderLayer.forward(x, self_attn_mask=mask)", k="mod", d=L, io="(B,T,d) → (B,T,d)",
                         sum="norm_position picks the branch: 'pre' (tiny.yaml, small.yaml) shown here. 'post' "
                             "(tiny_post.yaml = the checkpoint in the repo) runs the same calls in the order "
                             "attention → +residual → norm1 → ffn → +residual → norm3.",
                         ch=[
                             N("if self.norm_position == 'pre':", k="op", s=f"{L}@if self.norm_position == ",
                               sum="Branch on the config. The post-norm branch starts at the `else:` a few lines below."),
                             layernorm("norm1", f"{L}@normed = self.norm1(x)"),
                             DISP("MultiHeadAttention", f"{L}@attn_output, _ = self.self_attention(normed, normed, normed", ch=[
                                 N("MultiHeadAttention.forward(q=normed, k=normed, v=normed, mask)", k="mod", d=MH,
                                   io="(B,T,d) → (B,T,d), weights (B,H,T,T)",
                                   ch=[
                                       linear("q_proj", f"{MH}@Q = self.q_proj(query)", "Q = x·W_qᵀ + b_q."),
                                       linear("k_proj", f"{MH}@K = self.k_proj(key)", "K = x·W_kᵀ + b_k."),
                                       linear("v_proj", f"{MH}@V = self.v_proj(value)", "V = x·W_vᵀ + b_v."),
                                       N("self._split_heads(Q / K / V)  ×3", d=f"{root}src/components/attention.py::MultiHeadAttention._split_heads",
                                         s=f"{MH}@Q = self._split_heads(Q)",
                                         sum="A PLAIN METHOD call (name starts with _ and it is not a Module): goes straight to the "
                                             "function, no __call__ hop. view(B,T,H,hd) + transpose(1,2): no data math.",
                                         io="(B,T,d) → (B,H,T,hd)"),
                                       DISP("ScaledDotProductAttention", f"{MH}@attn_output, attention_weights = self.attention(Q, K, V, mask)", ch=[
                                           N("ScaledDotProductAttention.forward(Q, K, V, mask)", k="mod", d=SD,
                                             io="(B,H,T,hd) → (B,H,T,hd)",
                                             ch=[N("scores = Q·Kᵀ / √d_k", k="op", s=f"{SD}@scores = torch.matmul(query",
                                                   sum="Batched GEMM (B·H matrices of T×T)."),
                                                 N("masked_fill(mask == 0, −inf)", k="op", s=f"{SD}@scores = scores.masked_fill("),
                                                 N("softmax over keys", k="op", s=f"{SD}@attention_weights = F.softmax(scores"),
                                                 dropout(f"{SD}@attention_weights = self.dropout(attention_weights)"),
                                                 N("output = weights · V", k="op", s=f"{SD}@output = torch.matmul(attention_weights")])]),
                                       N("self._combine_heads(attn_output)", d=f"{root}src/components/attention.py::MultiHeadAttention._combine_heads",
                                         s=f"{MH}@attn_output = self._combine_heads(attn_output)",
                                         sum="Plain method. transpose back + contiguous() (real memory copy) + view → (B,T,d)."),
                                       linear("out_proj", f"{MH}@output = self.out_proj(attn_output)", "Mixes the heads."),
                                   ], ret="(output, attention_weights) → `attn_output, _` in the layer")]),
                             dropout(f"{L}@x = x + self.dropout(attn_output)"),
                             N("x = x + dropout(attn_output)   (residual #1)", k="op", s=f"{L}@x = x + self.dropout(attn_output)"),
                             layernorm("norm3", f"{L}@normed = self.norm3(x)"),
                             DISP("PositionWiseFeedForward", f"{L}@ffn_output = self.ffn(normed)", ch=[
                                 N("PositionWiseFeedForward.forward", k="mod", d=FF, io="(B,T,d) → (B,T,d)",
                                   ch=[linear("linear1", f"{FF}@x = self.linear1(x)", "Expand d → 4d."),
                                       DISP("GELU", f"{FF}@x = self.activation(x)", ch=[
                                           N("GELU.forward", k="mod", d=f"{root}src/components/activation.py::GELU.forward",
                                             sum="x·Φ(x) (tanh approximation). Element-wise.",
                                             ch=[N("F.gelu(x, approximate='tanh')", k="torch",
                                                   s=f"{root}src/components/activation.py::GELU.forward@return F.gelu(")])]),
                                       dropout(f"{FF}@x = self.dropout(x)"),
                                       linear("linear2", f"{FF}@x = self.linear2(x)", "Project 4d → d.")])]),
                             N("x = x + dropout(ffn_output)   (residual #2)", k="op", s=f"{L}@x = x + self.dropout(ffn_output)",
                               ret="x → next iteration of `for layer in self.layers` (or to final_norm after the last)"),
                         ])])]),
                 layernorm("final_norm", f"{F_}@x = self.final_norm(x)  # STUDENT"),
                 linear("lm_head (tied)", f"{F_}@logits = self.lm_head(x)  # STUDENT",
                        "Score for every word: (B·T, d)·(d, 8192). 37 % of the forward FLOPs in the tiny model."),
                 N("return logits, hidden_states", k="op", s=f"{F_}@return logits, hidden_states",
                   sum="Back up through _call_impl → __call__ → the line that wrote self.model(...)."),
             ])


# --------------------------------------------------------------------------- TRAINING

TM = "scripts/train_model.py::main"
TR = "src/training/trainer.py"
LOSS = "src/training/loss.py"


def loss_call(site, nth=1):
    LF = f"{LOSS}::LanguageModelingLoss.forward"
    return DISP("LanguageModelingLoss", site, nth=nth, ch=[
        N("LanguageModelingLoss.forward(logits, targets)", k="mod", d=LF, stage="loss",
          io="logits (B,T,8192), targets (B,T) → scalar",
          ch=[N("logits.view(-1, V)", k="op", s=f"{LF}@logits = logits.view(-1"),
              N("targets.view(-1)", k="op", s=f"{LF}@targets = targets.view(-1)", warn="F12: fails on non-contiguous targets"),
              N("F.cross_entropy(..., ignore_index=PAD)", k="torch", s=f"{LF}@loss = F.cross_entropy(",
                d="torch:nn/functional.py@def cross_entropy(",
                sum="log_softmax + pick −log p(correct id) per position, average over non-PAD positions.")],
          ret="loss (0-dim tensor that remembers the whole graph) → `loss` in the caller")])


def metrics_call(site):
    CM = f"{LOSS}::compute_all_metrics"
    return N("compute_all_metrics(logits, targets, loss)", d=CM, s=site,
             sum="Pure measurement - no gradients flow from here.", ret="dict(loss, perplexity, accuracy, top5_accuracy) → metrics_tracker.update",
             ch=[N("compute_perplexity(loss)", d=f"{LOSS}::compute_perplexity", s=f"{CM}@compute_perplexity(loss.item())", sum="exp(loss)", warn="F6"),
                 N("compute_accuracy(...)", d=f"{LOSS}::compute_accuracy", s=f"{CM}@compute_accuracy(logits, targets",
                   sum="argmax == target on non-PAD positions."),
                 N("compute_top_k_accuracy(k=5)", d=f"{LOSS}::compute_top_k_accuracy", s=f"{CM}@compute_top_k_accuracy(logits",
                   sum="target among the 5 highest logits?")])


def dataloader_iter(site, dataset_note):
    return N("next(dataloader)  — PyTorch fetches one batch", k="torch", s=site,
             d="torch:utils/data/dataloader.py@def __next__(self)",
             sum="A `for` over a DataLoader calls iter() once, then __next__() per batch. The DataLoader asks its sampler for "
                 "batch_size indices, calls YOUR dataset's __getitem__ for each, then YOUR collate_fn on the list.",
             ret="(input_ids, target_ids, attention_mask) → unpacked by the for statement",
             ch=[N("_MapDatasetFetcher.fetch(indices)", k="torch", d="torch:utils/data/_utils/fetch.py@def fetch(self, possibly_batched_index):..",
                   s="torch:utils/data/dataloader.py@data = self._dataset_fetcher.fetch(index)"),
                 N("dataset[idx]  ×batch_size  → PackedTokenDataset.__getitem__", d="src/data/packed_dataset.py::PackedTokenDataset.__getitem__",
                   s="torch:utils/data/_utils/fetch.py@data = [self.dataset[idx] for idx in possibly_batched_index]",
                   sum="dataset[idx] is Python syntax for type(dataset).__getitem__(dataset, idx). " + dataset_note,
                   io="idx → (input_ids (L−1,), target_ids (L−1,))",
                   ch=[N("tokens[start : start+length]  (memmap read)", k="op",
                         s="src/data/packed_dataset.py::PackedTokenDataset.__getitem__@token_ids = np.asarray(",
                         sum="Reads only this story's uint16 ids from tokens.bin on disk (OS page cache)."),
                       N("shift by one", k="op", s="src/data/packed_dataset.py::PackedTokenDataset.__getitem__@input_ids = torch.from_numpy(..target_ids = torch.from_numpy(",
                         sum="input = ids[:-1], target = ids[1:] → position t must predict token t+1.")]),
                 N("collate_fn(list_of_pairs)  (via the lambda)", d="src/data/dataloader.py::collate_fn",
                   s="torch:utils/data/_utils/fetch.py@return self.collate_fn(data)",
                   sum="The DataLoader stored `collate = lambda batch: collate_fn(batch, pad_token_id)`; it calls it here.",
                   io="list of 16 pairs → 3 tensors (B, T_max)",
                   ch=[N("pad_sequence(..., padding_value=0)  ×2", k="torch", s="src/data/dataloader.py::collate_fn@input_ids_padded = input_ids_padded = pad_sequence(",
                         sum="Pads every row to the longest story in this batch."),
                       N("attention_mask = (ids != PAD)", k="op", s="src/data/dataloader.py::collate_fn@attention_mask = (input_ids_padded")])])


TRAIN = N("$ python scripts/train_model.py --config configs/tiny.yaml", k="entry", stage="input",
          d="scripts/train_model.py",
          sum="YOU type this. Python executes the file top to bottom: imports (which load every src/ module), "
              "function definitions, and finally `if __name__ == '__main__': main()` - the first real call.",
          ch=[N("main()", k="fn", d=TM, s="scripts/train_model.py@if __name__ == ..    main()",
                sum="The conductor. Everything below is called, directly or indirectly, from here.",
                ch=[
                    N("parser.parse_args()", k="torch", s=f"{TM}@args = parser.parse_args()",
                      sum="argparse reads sys.argv: --config, plus optional overrides (--batch_size, --seed, --resume_from …).",
                      ret="args namespace"),
                    N("load_config(args.config)", d="scripts/train_model.py::load_config", s=f"{TM}@config = load_config(args.config)",
                      stage="config", sum="yaml.safe_load → nested dict {model:…, data:…, training:…}.",
                      io="configs/tiny.yaml → dict", ret="config → read everywhere below"),
                    N("--experiment merge + CLI overrides", k="op", s=f"{TM}@if args.experiment is not None:..if args.bucketed:",
                      sum="Optional: merge an experiment section, then overwrite keys with any CLI flags."),
                    N("set_seed(seed)", d="scripts/train_model.py::set_seed", s=f"{TM}@set_seed(seed)",
                      sum="Seeds random, numpy, torch, cuda → repeatable shuffles, dropout and init."),
                    N("torch.device('cuda' / 'cpu')", k="op", s=f"{TM}@device = torch.device("),
                    tokenizer_load(f"{TM}@tokenizer = load_tokenizer("),
                    N("ModelConfig(vocab_size=…, d_model=…, …)", k="fn", d="src/model/config.py::ModelConfig",
                      s=f"{TM}@model_config = ModelConfig(", stage="build",
                      sum="A @dataclass: the generated __init__ stores every field, then calls __post_init__ automatically.",
                      ch=[N("__post_init__()", d="src/model/config.py::ModelConfig.__post_init__",
                            sum="Called automatically by the dataclass-generated __init__ (no line of yours calls it). Validation: d_model % num_heads == 0, known names; fills defaults like num_kv_heads.")],
                      ret="model_config → TransformerLanguageModel(...) and train_config['model_config']"),
                    model_build(f"{TM}@model = TransformerLanguageModel(model_config)"),
                    N("model.to(device)", k="torch", s=f"{TM}@model = model.to(device)", d="torch:nn/modules/module.py@def to(self, *args, **kwargs)",
                      sum="Copies every parameter and buffer to the GPU (no-op on CPU)."),
                    N("maybe_wrap_data_parallel(model, device)", d="scripts/train_model.py::maybe_wrap_data_parallel",
                      s=f"{TM}@model = maybe_wrap_data_parallel(",
                      sum="With >1 GPU, wraps in nn.DataParallel: then self.model(x) calls DataParallel.forward, which "
                          "splits the batch, replicates the model and calls YOUR forward on each GPU.",
                      ret="model (maybe wrapped) → create_trainer"),
                    N("get_num_params()", d="src/model/language_model.py::TransformerLanguageModel.get_num_params",
                      s=f"{TM}@model_for_stats.get_num_params()", sum="Sum of numel over parameters (tied weight counted once)."),
                    N("create_lm_dataset(config, tokenizer, 'train')", d="scripts/train_model.py::create_lm_dataset",
                      s=f"{TM}@train_dataset = create_lm_dataset(", stage="data",
                      sum="Called twice (train, then val with the same calls).", ret="dataset object → create_dataloader",
                      ch=[N("is_packed_dataset_dir(data_path)", d="src/data/packed_dataset.py::is_packed_dataset_dir",
                            s="scripts/train_model.py::create_lm_dataset@if is_packed_dataset_dir(data_path):",
                            sum="True if metadata.json exists → use the packed (memmap) dataset."),
                          N("PackedTokenDataset(data_dir, split)", k="fn", d="src/data/packed_dataset.py::PackedTokenDataset.__init__",
                            s="scripts/train_model.py::create_lm_dataset@return PackedTokenDataset(",
                            sum="Opens tokens.bin as np.memmap and loads offsets / lengths / {split}_idx. Reads NO tokens yet.",
                            ch=[N("np.memmap(tokens.bin)", k="op", s="src/data/packed_dataset.py::PackedTokenDataset.__init__@self.tokens = np.memmap("),
                                N("np.load(offsets / lengths / split_idx)", k="op",
                                  s="src/data/packed_dataset.py::PackedTokenDataset.__init__@self.offsets = np.load(..self.indices = np.load(")])]),
                    N("create_lm_dataset(config, tokenizer, 'val')", k="ref", s=f"{TM}@val_dataset = create_lm_dataset(", ref="prev"),
                    N("create_dataloader(train_dataset, batch_size, shuffle=True)", d="src/data/dataloader.py::create_dataloader",
                      s=f"{TM}@train_dataloader = train_loader_fn(",
                      sum="train_loader_fn is create_dataloader unless --bucketed. Builds a torch DataLoader; nothing is loaded yet.",
                      ret="train_dataloader → create_trainer → Trainer.train_epoch's for-loop",
                      ch=[N("collate = lambda batch: collate_fn(batch, pad_token_id)", k="op",
                            s="src/data/dataloader.py::create_dataloader@collate = lambda batch",
                            sum="Stores a function to be called LATER by the DataLoader (a callback)."),
                          N("DataLoader(dataset, collate_fn=collate, …)", k="torch", s="src/data/dataloader.py::create_dataloader@dataloader =  DataLoader(",
                            d="torch:utils/data/dataloader.py@class DataLoader(")]),
                    N("create_dataloader(val_dataset, shuffle=False)", k="ref", s=f"{TM}@val_dataloader = create_dataloader(", ref="prev"),
                    N("train_config = {...}", k="op", s=f"{TM}@train_config = {{..}}",
                      sum="Flat dict for the Trainer. total_steps = batches × epochs (F5).",
                      ch=[N("model_config.to_dict()", d="src/model/config.py::ModelConfig.to_dict", s=f"{TM}@model_config.to_dict()",
                            sum="Saved inside every checkpoint so inference can rebuild the same architecture.")]),
                    N("create_trainer(model, loaders, train_config, device)", d=f"{TR}::create_trainer", s=f"{TM}@trainer = create_trainer(",
                      stage="trainer", ret="trainer → trainer.train(...)",
                      ch=[N("torch.optim.AdamW(model.parameters(), lr, wd)", k="torch", s=f"{TR}::create_trainer@optimizer = torch.optim.AdamW(",
                            d="torch:optim/adamw.py@class AdamW(Adam)",
                            sum="Keeps a reference to every parameter tensor and will allocate m and v per weight at the first step."),
                          N("create_scheduler(optimizer, 'warmup_cosine', …)", d="src/training/scheduler.py::create_scheduler",
                            s=f"{TR}::create_trainer@scheduler = create_scheduler(",
                            ch=[N("WarmupCosineScheduler(optimizer, warmup, total)", d="src/training/scheduler.py::WarmupCosineScheduler.__init__",
                                  s="src/training/scheduler.py::create_scheduler@return WarmupCosineScheduler(",
                                  sum="Remembers base_lr from optimizer.param_groups; current_step = 0.")]),
                          N("Trainer(model, …, optimizer, scheduler, config, device)", d=f"{TR}::Trainer.__init__",
                            s=f"{TR}::create_trainer@trainer = Trainer(",
                            ch=[N("LanguageModelingLoss(pad_token_id=0)", k="mod", d=f"{LOSS}::LanguageModelingLoss.__init__",
                                  s=f"{TR}::Trainer.__init__@self.loss_fn = LanguageModelingLoss(",
                                  sum="The loss is an nn.Module too → self.loss_fn(...) later goes through __call__."),
                                N("GradScaler(enabled=use_amp)", k="torch", s=f"{TR}::Trainer.__init__@self.scaler = GradScaler(",
                                  sum="Disabled (use_amp: false) → its methods are pass-throughs."),
                                N("checkpoint_dir.mkdir()", k="op", s=f"{TR}::Trainer.__init__@self.checkpoint_dir.mkdir(")])]),
                    N("trainer.load_checkpoint(path)  (only with --resume_from)", d=f"{TR}::Trainer.load_checkpoint",
                      s=f"{TM}@trainer.load_checkpoint(args.resume_from)", closed=True),
                    N("trainer.train(num_epochs)", d=f"{TR}::Trainer.train", s=f"{TM}@trainer.train(num_epochs=", stage="train",
                      sum="Main loop. Returns nothing; its outputs are files on disk and printed metrics.",
                      ch=[N("for epoch in range(current_epoch, num_epochs):", k="loop", s=f"{TR}::Trainer.train@for epoch in range(",
                            runs="num_epochs (1 in the yaml, 3 in your report)",
                            ch=[N("self.train_epoch()", d=f"{TR}::Trainer.train_epoch", s=f"{TR}::Trainer.train@train_metrics = self.train_epoch()",
                                  stage="epoch", ret="dict of mean train metrics → printed",
                                  ch=[N("self.model.train()", k="torch", s=f"{TR}::Trainer.train_epoch@self.model.train()",
                                        d="torch:nn/modules/module.py@def train(self, mode: bool = True)",
                                        sum="Sets .training = True on every sub-module → Dropout is active. NOT training itself!"),
                                      N("MetricsTracker()", d=f"{LOSS}::MetricsTracker.__init__", s=f"{TR}::Trainer.train_epoch@metrics_tracker = MetricsTracker()"),
                                      N("optimizer.zero_grad()", k="torch", s=f"{TR}::Trainer.train_epoch@self.optimizer.zero_grad(set_to_none=True)",
                                        d="torch:optim/optimizer.py@def zero_grad("),
                                      N("for batch_idx, (input_ids, target_ids, attention_mask) in enumerate(pbar):", k="loop",
                                        s=f"{TR}::Trainer.train_epoch@for batch_idx, (input_ids", stage="batch",
                                        runs="len(train_dataloader) ≈ 3 017 batches per epoch (tiny, batch 16)",
                                        sum="pbar = tqdm(train_dataloader); each iteration pulls one batch from the DataLoader.",
                                        ch=[
                                            dataloader_iter(f"{TR}::Trainer.train_epoch@for batch_idx, (input_ids",
                                                            "Here: PackedTokenDataset.__getitem__."),
                                            N(".to(self.device)  ×3", k="op",
                                              s=f"{TR}::Trainer.train_epoch@input_ids = input_ids.to(..attention_mask = attention_mask.to(",
                                              sum="Host → GPU copies of the batch."),
                                            N("if self.use_amp:  → False → else branch", k="op", s=f"{TR}::Trainer.train_epoch@if self.use_amp:",
                                              sum="With use_amp: true the same two calls run inside autocast (FP16 tensor cores)."),
                                            DISP("TransformerLanguageModel", f"{TR}::Trainer.train_epoch@logits, _ = self.model(input_ids, attention_mask=attention_mask)",
                                                 nth=2, full=True,
                                                 sum_extra="THIS is the line where training enters the model. self.model is the object "
                                                           "built by TransformerLanguageModel(model_config).",
                                                 ch=[model_forward()]),
                                            loss_call(f"{TR}::Trainer.train_epoch@loss = self.loss_fn(logits, target_ids)", nth=2),
                                            N("raw_loss = loss.detach()", k="op", s=f"{TR}::Trainer.train_epoch@raw_loss = loss.detach()",
                                              sum="A copy without the graph, kept for metrics."),
                                            N("loss = loss / accumulation_steps", k="op", s=f"{TR}::Trainer.train_epoch@loss = loss / self.gradient_accumulation_steps"),
                                            N("loss.backward()", k="torch", s=f"{TR}::Trainer.train_epoch@loss.backward()", stage="backward",
                                              d="torch:_tensor.py@def backward(",
                                              sum="Starts the autograd engine: it walks the graph recorded during forward in REVERSE "
                                                  "(lm_head → final_norm → layer 3 … layer 0 → embedding) and ADDS ∂loss/∂w into every "
                                                  "parameter's .grad. You never call a backward() of your modules: autograd derives it.",
                                              ret="nothing; side effect = .grad filled on all 67 parameter tensors",
                                              ch=[N("torch.autograd.backward(...)", k="torch", s="torch:_tensor.py@torch.autograd.backward(",
                                                    d="torch:autograd/__init__.py@def backward("),
                                                  N("_engine_run_backward → C++ autograd engine", k="torch",
                                                    s="torch:autograd/__init__.py@_engine_run_backward(",
                                                    sum="Runs the backward kernel of every op (GEMMᵀ for each Linear, softmax backward, "
                                                        "scatter-add into the embedding rows …).")]),
                                            N("should_step = (batch_idx+1) % accum == 0 or last batch", k="op", s=f"{TR}::Trainer.train_epoch@should_step = (",
                                              sum="accumulation_steps = 1 → true every batch."),
                                            N("clip_grad_norm_(params, 1.0)", k="torch", s=f"{TR}::Trainer.train_epoch@torch.nn.utils.clip_grad_norm_(",
                                              d="torch:nn/utils/clip_grad.py@def clip_grad_norm_(", stage="step",
                                              sum="Global L2 norm of all grads; if > 1.0, scale every grad down by the same factor."),
                                            N("optimizer.step()  (AdamW)", k="torch", s=f"{TR}::Trainer.train_epoch@self.optimizer.step()",
                                              d="torch:optim/adam.py@def step(self, closure=None):",
                                              sum="AdamW inherits Adam.step: update m, v, then w ← w − lr·m̂/(√v̂+ε) − lr·wd·w. "
                                                  "THIS is where the weights change.", ret="updated weights (in place)"),
                                            N("optimizer.zero_grad()", k="torch", s=f"{TR}::Trainer.train_epoch@self.optimizer.zero_grad(set_to_none=True)", nth=2,
                                              sum=".grad = None so the next backward starts from zero."),
                                            N("scheduler.step()", d="src/training/scheduler.py::WarmupCosineScheduler.step",
                                              s=f"{TR}::Trainer.train_epoch@self.scheduler.step()",
                                              sum="current_step += 1, compute warm-up / cosine lr, write it into optimizer.param_groups.", warn="F4"),
                                            N("global_step += 1", k="op", s=f"{TR}::Trainer.train_epoch@self.global_step += 1"),
                                            metrics_call(f"{TR}::Trainer.train_epoch@batch_metrics = compute_all_metrics("),
                                            N("metrics_tracker.update(**batch_metrics)", d=f"{LOSS}::MetricsTracker.update",
                                              s=f"{TR}::Trainer.train_epoch@metrics_tracker.update(**batch_metrics)", sum="Running sums and counts."),
                                            N("pbar.set_postfix(loss, ppl, acc)", k="out", s=f"{TR}::Trainer.train_epoch@pbar.set_postfix(",
                                              sum="The progress bar you watch in the terminal."),
                                        ]),
                                      N("return metrics_tracker.compute()", d=f"{LOSS}::MetricsTracker.compute",
                                        s=f"{TR}::Trainer.train_epoch@return metrics_tracker.compute()", sum="sum / count per metric."),
                                  ]),
                                N("self.validate()", d=f"{TR}::Trainer.validate", s=f"{TR}::Trainer.train@val_metrics = self.validate()",
                                  stage="validate", ret="val metrics → val_loss decides best_model.pt",
                                  ch=[N("self.model.eval()", k="torch", s=f"{TR}::Trainer.validate@self.model.eval()",
                                        d="torch:nn/modules/module.py@def eval(self)", sum="training = False everywhere → Dropout becomes identity."),
                                      N("with torch.no_grad():", k="op", s=f"{TR}::Trainer.validate@with torch.no_grad():",
                                        sum="No graph is recorded → less memory, no backward possible."),
                                      N("for input_ids, target_ids, attention_mask in pbar:", k="loop", s=f"{TR}::Trainer.validate@for input_ids, target_ids",
                                        runs="len(val_dataloader)",
                                        ch=[N("next(val_dataloader) → __getitem__ → collate_fn", k="ref", ref="dl",
                                              s=f"{TR}::Trainer.validate@for input_ids, target_ids"),
                                            DISP("TransformerLanguageModel", f"{TR}::Trainer.validate@logits, _ = self.model(", ch=[
                                                N("TransformerLanguageModel.forward  (same calls as in training)", k="ref", ref="fwd",
                                                  d="src/model/language_model.py::TransformerLanguageModel.forward")]),
                                            N("self.loss_fn(logits, target_ids)  → LanguageModelingLoss.forward", k="ref", ref="loss",
                                              s=f"{TR}::Trainer.validate@loss = self.loss_fn(logits, target_ids)"),
                                            metrics_call(f"{TR}::Trainer.validate@batch_metrics = compute_all_metrics("),
                                            N("metrics_tracker.update", d=f"{LOSS}::MetricsTracker.update",
                                              s=f"{TR}::Trainer.validate@metrics_tracker.update(**batch_metrics)")]),
                                      N("return metrics_tracker.compute()", d=f"{LOSS}::MetricsTracker.compute",
                                        s=f"{TR}::Trainer.validate@return metrics_tracker.compute()")]),
                                N("self.save_checkpoint(f'checkpoint_epoch_{N}.pt')", d=f"{TR}::Trainer.save_checkpoint",
                                  s=f"{TR}::Trainer.train@self.save_checkpoint(filename=f", stage="save",
                                  ch=[N("checkpoint = {...}", k="op", s=f"{TR}::Trainer.save_checkpoint@checkpoint = {{..}}",
                                        sum="epoch, global_step, model / optimizer / scheduler state, best_val_loss, config (with model_config)."),
                                      N("model.state_dict()", k="torch", s=f"{TR}::Trainer.save_checkpoint@self.model.state_dict()",
                                        d="torch:nn/modules/module.py@def state_dict(self, *args",
                                        sum="Ordered dict name → tensor for all 69 entries (params + the pe buffer)."),
                                      N("optimizer.state_dict()", k="torch", s=f"{TR}::Trainer.save_checkpoint@self.optimizer.state_dict()",
                                        sum="AdamW's m and v for every weight (2× the model size)."),
                                      N("scheduler.state_dict()", d="src/training/scheduler.py::_SchedulerMixin.state_dict",
                                        s=f"{TR}::Trainer.save_checkpoint@self.scheduler.state_dict()"),
                                      N("torch.save(checkpoint, path)", k="out", s=f"{TR}::Trainer.save_checkpoint@torch.save(checkpoint, checkpoint_path)",
                                        sum="📦 OUTPUT: checkpoints/<run>/checkpoint_epoch_N.pt (pickle of the dict).")]),
                                N("if val_loss < best_val_loss:  save_checkpoint(…, is_best=True)", d=f"{TR}::Trainer.save_checkpoint",
                                  s=f"{TR}::Trainer.train@if val_loss < self.best_val_loss:..is_best=True",
                                  sum="Same function again (F9: epoch file written twice).",
                                  ch=[N("torch.save(checkpoint, best_model.pt)", k="out", s=f"{TR}::Trainer.save_checkpoint@torch.save(checkpoint, best_path)",
                                        stage="output", sum="📦 FINAL OUTPUT: best_model.pt - the file inference loads.")]),
                            ])]),
                ])])


# --------------------------------------------------------------------------- INFERENCE

GT = "scripts/generate_text.py::main"
GEN = "src/generation/generator.py"
SI = "submission/standalone_inference.py"
SR = "submission/"


def encode_call(site, root=""):
    E = f"{root}src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.encode"
    return N("tokenizer.encode(prompt, add_special_tokens=True)", d=E, s=site, stage="encode",
             sum="Text → token ids.", io="'Once upon a time' → [1, …ids…, 2]", warn="F2: wraps the prompt in <BOS> … <EOS>",
             ret="python list of ints → torch.tensor([...])",
             ch=[N("self.tokenizer.encode(text).ids", k="torch", s=f"{E}@token_ids = self.tokenizer.encode(text).ids",
                   sum="Hugging Face tokenizers (Rust): UTF-8 bytes → byte symbols → apply the 7932 merges in priority order."),
                 N("[BOS] + ids + [EOS]", k="op", s=f"{E}@token_ids = [self.bos_token_id]")])


def decode_call(site, root=""):
    D = f"{root}src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.decode"
    return N("tokenizer.decode(ids, skip_special_tokens=True)", d=D, s=site, stage="decode",
             sum="Token ids → text.", io="[1, 9203, …] → 'Once upon a time …'",
             ch=[N("drop special ids", k="op", s=f"{D}@ids = [token_id for token_id"),
                 N("self.tokenizer.decode(ids)", k="torch", s=f"{D}@return self.tokenizer.decode(",
                   sum="Rust: id → byte string → join → UTF-8 decode.")])


def sample_step(prefix_site, k_site=None, p_site=None, g=GEN + "::TextGenerator._generate_tokens"):
    return [
        N("logits[:, -1, :]", k="op", s=f"{g}@logits = logits[:, -1, :]",
          sum="Only the LAST position's scores matter for the next token: (B, T, 8192) → (B, 8192)."),
        N("logits / temperature", k="op", s=f"{g}@logits = logits / temperature"),
        N("self._top_k_filtering(logits, k)", d=f"{GEN}::TextGenerator._top_k_filtering", s=f"{g}@logits = self._top_k_filtering(",
          sum="Plain method: keep the k largest scores, set the rest to −inf.",
          ch=[N("torch.topk", k="op", s=f"{GEN}::TextGenerator._top_k_filtering@top_k_values, top_k_indices = torch.topk("),
              N("scatter_ into a −inf tensor", k="op", s=f"{GEN}::TextGenerator._top_k_filtering@filtered_logits.scatter_(dim=-1, index=top_k_indices, src=top_k_values)  # STUDENT")]),
        N("self._top_p_filtering(logits, p)", d=f"{GEN}::TextGenerator._top_p_filtering", s=f"{g}@logits = self._top_p_filtering(",
          sum="Sort, softmax, cumsum; drop tokens after the probability mass passes p (keep at least the best one).",
          ch=[N("sort / softmax / cumsum", k="op", s=f"{GEN}::TextGenerator._top_p_filtering@sorted_logits, sorted_indices = torch.sort(..cumulative_probs = torch.cumsum("),
              N("scatter back", k="op", s=f"{GEN}::TextGenerator._top_p_filtering@filtered_logits.scatter_(")]),
        N("probs = softmax(logits)", k="op", s=f"{g}@probs = F.softmax(logits, dim=-1)"),
        N("next_token = multinomial(probs, 1)   (greedy: argmax)", k="op", s=f"{g}@next_token = torch.multinomial(",
          sum="Draws one id at random with those probabilities. With --greedy: argmax."),
        N("generated = cat([generated, next_token])", k="op", s=f"{g}@generated = torch.cat([generated, next_token]",
          sum="Sequence grows by one; the NEXT iteration feeds the whole longer sequence back in (no KV cache, F10)."),
        N("if next_token == EOS for all rows: break", k="op", s=f"{g}@if (next_token == self.tokenizer.eos_token_id).all():",
          sum="Practically never true for this model (P(EOS) ≈ 8e-10) → runs all max_new_tokens."),
    ]


def load_model_block(root, cfg_node, site_model, site_load, site_strip, site_to, site_eval, site_torchload, cfg_first=False):
    blk = [
        N("torch.load(checkpoint, map_location=device)", k="torch", s=site_torchload, stage="load",
          sum="Unpickles the dict that Trainer.save_checkpoint wrote.", io="best_model.pt → dict"),
        cfg_node,
        model_build(site_model, root=root, closed=True),
        N("maybe_strip_module_prefix(state_dict)", d=site_strip.split("@")[0].replace("main", "maybe_strip_module_prefix")
          if "generate_text" in site_strip else f"{SI}::maybe_strip_module_prefix", s=site_strip,
          sum="Removes 'module.' from names if the checkpoint was saved from DataParallel."),
        N("model.load_state_dict(state_dict)", k="torch", s=site_load, d="torch:nn/modules/module.py@def load_state_dict(",
          sum="Copies every saved tensor into the parameter with the same name (shapes must match exactly). "
              "The random weights from __init__ are overwritten → this is now YOUR trained model."),
        N("model.to(device)", k="torch", s=site_to),
        N("model.eval()", k="torch", s=site_eval, d="torch:nn/modules/module.py@def eval(self)", sum="Dropout off."),
    ]
    if cfg_first:  # standalone reads model_config.json before torch.load
        blk[0], blk[1] = blk[1], blk[0]
    return blk


INFER = N("Inference: two ways to run the trained model", k="note", stage="input",
          sum="A) scripts/generate_text.py - the general CLI (TextGenerator / beam search).  "
              "B) submission/standalone_inference.py - the graded script (calls model.generate). Both end in "
              "TransformerLanguageModel.forward, once per generated token.",
          ch=[
              N("A)  $ python scripts/generate_text.py --checkpoint best_model.pt --tokenizer …json --prompt 'Once upon a time'",
                k="entry", d="scripts/generate_text.py", stage="input",
                sum="YOU type this. Imports load src/…; then `main()` is the first real call.",
                ch=[N("main()", d=GT, s="scripts/generate_text.py@if __name__ == ..    main()",
                      ch=[N("parser.parse_args()", k="torch", s=f"{GT}@args = parser.parse_args()",
                            sum="--checkpoint, --tokenizer, --prompt, --max_new_tokens, --temperature, --top_k, --top_p, --greedy, --beam_width …"),
                          N("torch.device(...)", k="op", s=f"{GT}@device = torch.device("),
                          tokenizer_load(f"{GT}@tokenizer = load_tokenizer(args.tokenizer)"),
                          *load_model_block(
                              "",
                              N("ModelConfig.from_dict(checkpoint['config']['model_config'])", d="src/model/config.py::ModelConfig.from_dict",
                                s=f"{GT}@model_config = ModelConfig.from_dict(model_config)",
                                sum="Rebuilds the exact architecture the checkpoint was trained with (cls(**dict) → __post_init__).",
                                ch=[N("cls(**config_dict) → __init__ → __post_init__", d="src/model/config.py::ModelConfig.__post_init__",
                                      s="src/model/config.py::ModelConfig.from_dict@return cls(**config_dict)")]),
                              f"{GT}@model = TransformerLanguageModel(model_config)", f"{GT}@model.load_state_dict(state_dict)",
                              f"{GT}@state_dict = maybe_strip_module_prefix(state_dict)", f"{GT}@model = model.to(device)",
                              f"{GT}@model.eval()", f"{GT}@checkpoint = torch.load(args.checkpoint"),
                          N("TextGenerator(model, tokenizer, device)", d=f"{GEN}::TextGenerator.__init__",
                            s=f"{GT}@generator = TextGenerator(model, tokenizer, device)", sum="Just stores the three objects."),
                          N("generator.generate(prompt, max_new_tokens, temperature, top_k, top_p, do_sample, n)",
                            d=f"{GEN}::TextGenerator.generate", s=f"{GT}@generated_texts = generator.generate(", stage="generate",
                            sum="Default path (no --compare, beam_width 1).", ret="list of strings → printed by main",
                            ch=[encode_call(f"{GEN}::TextGenerator.generate@input_ids = self.tokenizer.encode(prompt"),
                                N("torch.tensor([ids])", k="op", s=f"{GEN}::TextGenerator.generate@input_ids = torch.tensor([input_ids]",
                                  sum="(1, T_prompt) int64 on the device."),
                                N("repeat(num_return_sequences, 1)", k="op", s=f"{GEN}::TextGenerator.generate@input_ids = input_ids.repeat("),
                                N("self._generate_tokens(input_ids, …)", d=f"{GEN}::TextGenerator._generate_tokens",
                                  s=f"{GEN}::TextGenerator.generate@generated_ids = self._generate_tokens(",
                                  sum="The autoregressive loop. Plain method call (no __call__ hop).",
                                  ret="(n, T_prompt + new) ids → decode",
                                  ch=[N("for _ in range(max_new_tokens):", k="loop",
                                        s=f"{GEN}::TextGenerator._generate_tokens@for _ in range(max_new_tokens):",
                                        runs="max_new_tokens (or until EOS)", stage="loop",
                                        sum="One iteration = one new token = one FULL forward pass over the whole sequence so far.",
                                        ch=[DISP("TransformerLanguageModel", f"{GEN}::TextGenerator._generate_tokens@logits, _ = self.model(generated)",
                                                 full=True, sum_extra="THIS is where inference enters the model. attention_mask is "
                                                 "not passed → forward uses only the causal mask.",
                                                 ch=[model_forward(closed=True)]),
                                            *sample_step(None)])]),
                                N("for ids in generated_ids:", k="loop", s=f"{GEN}::TextGenerator.generate@for ids in generated_ids:",
                                  runs="num_return_sequences",
                                  ch=[decode_call(f"{GEN}::TextGenerator.generate@text = self.tokenizer.decode(ids.tolist()")])]),
                          N("BeamSearchGenerator(...).generate(prompt)   (only with --beam_width > 1)", d=f"{GEN}::BeamSearchGenerator.generate",
                            s=f"{GT}@beam_generator.generate(", closed=True,
                            sum="Keeps beam_width sequences; per step, ONE forward per beam, log_softmax, top-k extensions, keep the best by "
                                "length-normalised score.",
                            ch=[N("for _ in range(max_new_tokens):", k="loop", s=f"{GEN}::BeamSearchGenerator.generate@for _ in range(max_new_tokens):",
                                  runs="max_new_tokens",
                                  ch=[N("for seq, score in beams:", k="loop", s=f"{GEN}::BeamSearchGenerator.generate@for seq, score in beams:", runs="beam_width",
                                        ch=[DISP("TransformerLanguageModel", f"{GEN}::BeamSearchGenerator.generate@logits, _ = self.model(seq)", ch=[
                                            N("TransformerLanguageModel.forward", k="ref", ref="fwd",
                                              d="src/model/language_model.py::TransformerLanguageModel.forward")]),
                                            N("log_softmax → topk(beam_width)", k="op", s=f"{GEN}::BeamSearchGenerator.generate@log_probs = F.log_softmax(")]),
                                      N("keep best beam_width candidates", k="op", s=f"{GEN}::BeamSearchGenerator.generate@candidates.sort(")]),
                                decode_call(f"{GEN}::BeamSearchGenerator.generate@generated_text = self.tokenizer.decode(")]),
                          N("print(text)", k="out", s=f"{GT}@print(text)", stage="output",
                            sum="🖨 OUTPUT: the generated story in your terminal."),
                      ])]),

              N("B)  $ python submission/standalone_inference.py --prompt '…' --seed 0", k="entry", d=SI,
                sum="The graded path. Uses its OWN copy of the code in submission/src/ (identical to src/), and links below point there.",
                ch=[N("main()", d=f"{SI}::main", s=f"{SI}@raise SystemExit(main())",
                      ch=[N("parse_args()", d=f"{SI}::parse_args", s=f"{SI}::main@args = parse_args()"),
                          N("maybe_set_seed(seed)", d=f"{SI}::maybe_set_seed", s=f"{SI}::main@maybe_set_seed(args.seed)"),
                          N("resolve_device('auto')", d=f"{SI}::resolve_device", s=f"{SI}::main@device = resolve_device("),
                          N("load_runtime(device)", d=f"{SI}::load_runtime", s=f"{SI}::main@runtime = load_runtime(device=device)",
                            ret="dict(model, tokenizer, device, …) → generate_with_runtime",
                            ch=[tokenizer_load(f"{SI}::load_runtime@tokenizer = load_tokenizer(", root=SR),
                                *load_model_block(
                                    SR,
                                    N("ModelConfig.load('model_config.json')", d=f"{SR}src/model/config.py::ModelConfig.load",
                                      s=f"{SI}::load_runtime@model_config = ModelConfig.load(",
                                      sum="Reads the architecture from a SEPARATE json file (not from the checkpoint).",
                                      warn="F1: this json says small (d 384, 6 layers) but best_model.pt is tiny → load_state_dict fails"),
                                    f"{SI}::load_runtime@model = TransformerLanguageModel(model_config)",
                                    f"{SI}::load_runtime@model.load_state_dict(state_dict, strict=True)",
                                    f"{SI}::load_runtime@state_dict = maybe_strip_module_prefix(state_dict)",
                                    f"{SI}::load_runtime@model.to(device)", f"{SI}::load_runtime@model.eval()",
                                    f"{SI}::load_runtime@checkpoint = torch.load(", cfg_first=True)]),
                          N("generate_with_runtime(runtime, prompt, …)", d=f"{SI}::generate_with_runtime",
                            s=f"{SI}::main@generation = generate_with_runtime(", stage="generate",
                            ret="dict(generated_text, response_text, num_generated_tokens …) → result json",
                            ch=[encode_call(f"{SI}::generate_with_runtime@input_ids_list = tokenizer.encode(prompt", root=SR),
                                N("torch.tensor([ids])", k="op", s=f"{SI}::generate_with_runtime@input_ids = torch.tensor("),
                                N("do_sample = temperature≠1 or top_k or top_p", k="op", s=f"{SI}::generate_with_runtime@do_sample = ("),
                                N("model.generate(input_ids, …)", k="mod", d=f"{SR}src/model/language_model.py::TransformerLanguageModel.generate",
                                  s=f"{SI}::generate_with_runtime@generated = model.generate(",
                                  sum="A PLAIN METHOD of your model - `.generate(...)` is an attribute call, so it does NOT go through "
                                      "__call__. Inside, `self(generated)` DOES (it calls the object itself).",
                                  warn="F8: top_p is ignored", ret="(1, T_prompt + new) ids",
                                  ch=[N("self.eval()", k="torch", s=f"{SR}src/model/language_model.py::TransformerLanguageModel.generate@self.eval()"),
                                      N("for _ in range(max_new_tokens):", k="loop", runs="max_new_tokens (or until EOS)",
                                        s=f"{SR}src/model/language_model.py::TransformerLanguageModel.generate@for _ in range(max_new_tokens):",
                                        ch=[DISP("TransformerLanguageModel", f"{SR}src/model/language_model.py::TransformerLanguageModel.generate@logits, _ = self(generated)",
                                                 sum_extra="Here the module calls ITSELF: self(generated) → type(self).__call__ → self.forward.",
                                                 ch=[model_forward(root=SR, closed=True)]),
                                            N("logits[:, -1, :] / temperature", k="op",
                                              s=f"{SR}src/model/language_model.py::TransformerLanguageModel.generate@logits = logits[:, -1, :]..logits = logits / temperature  # STUDENT TODO"),
                                            N("top-k via torch.topk + where", k="op",
                                              s=f"{SR}src/model/language_model.py::TransformerLanguageModel.generate@top_k_values, _ = torch.topk("),
                                            N("top-p: pass (ignored)", k="op",
                                              s=f"{SR}src/model/language_model.py::TransformerLanguageModel.generate@if top_p is not None:..pass  # STUDENT TODO",
                                              warn="F8"),
                                            N("softmax → multinomial   (or argmax)", k="op",
                                              s=f"{SR}src/model/language_model.py::TransformerLanguageModel.generate@probs = F.softmax(..next_token = torch.multinomial("),
                                            N("cat + EOS check", k="op",
                                              s=f"{SR}src/model/language_model.py::TransformerLanguageModel.generate@generated = torch.cat([generated, next_token]..break")])]),
                                N("response_ids = full_ids[len(prompt_ids):]", k="op", s=f"{SI}::generate_with_runtime@response_ids = full_ids["),
                                decode_call(f"{SI}::generate_with_runtime@generated_text = tokenizer.decode(full_ids", root=SR),
                                N("tokenizer.decode(response_ids)", k="ref", ref="prev",
                                  s=f"{SI}::generate_with_runtime@response_text = tokenizer.decode(response_ids")]),
                          N("result = {...}  (timing, sizes, params)", k="op", s=f"{SI}::main@result = {{..}}"),
                          N("json.dumps → write output.json + stdout", k="out", s=f"{SI}::main@json_text = json.dumps(result..sys.stdout.write(",
                            stage="output", sum="🖨 OUTPUT: the JSON the grader / validate_submission_inference.py reads."),
                      ])]),
          ])
