# 07 · Training loop: loss → gradients → AdamW → schedule → checkpoint

[← 06 Hardware view](06_hardware_view.md) · **07** · [08 Generation →](08_generation.md) · [map](README.md#the-map)

> [!TIP]
> **Hardware analogy.** Training is a closed control loop. The forward pass is the plant, the **loss** is the error
> signal, **backward** computes the sensitivity of the error to every weight (∂loss/∂w), the **optimizer** is the
> controller that nudges each weight against its gradient, and the **scheduler** is the gain schedule (small gain while
> starting up, decaying gain near the end). A **checkpoint** is a full state snapshot so the loop can be resumed.

```mermaid
sequenceDiagram
    autonumber
    participant T as Trainer.train
    participant E as train_epoch
    participant DL as DataLoader + collate_fn
    participant M as model.forward
    participant L as LanguageModelingLoss
    participant O as AdamW
    participant S as WarmupCosineScheduler
    participant V as validate
    participant C as save_checkpoint
    loop every epoch
        T->>E: train_epoch()
        loop every batch
            E->>DL: next batch
            DL-->>E: input_ids, target_ids, attention_mask (B,T)
            E->>M: model(input_ids, attention_mask)
            M-->>E: logits (B,T,8192)
            E->>L: loss_fn(logits, target_ids)
            L-->>E: scalar loss
            E->>E: (loss / accum).backward() fills .grad
            alt every accum_steps batches
                E->>E: clip_grad_norm_(params, 1.0)
                E->>O: optimizer.step() then zero_grad()
                E->>S: scheduler.step() sets lr for the next step
            end
            E->>E: compute_all_metrics, MetricsTracker.update
        end
        E-->>T: train metrics (epoch averages)
        T->>V: validate()
        V-->>T: val metrics
        T->>C: save checkpoint_epoch_N.pt (+ best_model.pt if val loss improved)
    end
```

---

<a id="t_trainer"></a>
### Box 19 · `create_trainer(model, train_loader, val_loader, config, device)`

| | |
|---|---|
| 📍 **Where** | [`create_trainer` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L323-L368 "src/training/trainer.py::create_trainer") |
| 📞 **Called by** | `train_model.main()` with the flat `train_config` dict |
| ⚙️ **Computes** | `AdamW(model.parameters(), lr, weight_decay)` → `create_scheduler(...)` → `Trainer(...)` |
| ➡️ **Returns → goes to** | `Trainer` → `trainer.train(num_epochs)` |

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                              weight_decay=config.get("weight_decay", 0.0))
scheduler = create_scheduler(optimizer, scheduler_type=config["scheduler_type"],
                             warmup_steps=config.get("warmup_steps", 0),
                             total_steps=config.get("total_steps", 1),
                             min_lr=config.get("min_lr", 0.0))
```

**AdamW in one line per weight** `w`: keep running averages `m ← β₁m + (1−β₁)g`, `v ← β₂v + (1−β₂)g²`; update
`w ← w − lr·(m̂/(√v̂ + ε) + 0.01·w)`. Every weight gets its *own* effective step size; the `0.01·w` term (weight decay)
pulls weights towards 0. Note it is applied to **all** parameters here, including LayerNorm gains and the embedding.

### `Trainer.__init__`: what the trainer holds

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L48-L100 "src/training/trainer.py::Trainer.__init__") `loss_fn = LanguageModelingLoss(pad_token_id)`,
`use_amp = config.use_amp and device is cuda`, `scaler = GradScaler(enabled=use_amp)`, `max_grad_norm`,
`gradient_accumulation_steps`, counters `current_epoch / global_step / best_val_loss = inf`, and creates `checkpoint_dir`.

---

<a id="t_sched"></a>
### Box 20 · `WarmupCosineScheduler` (via `create_scheduler("warmup_cosine")`)

| | |
|---|---|
| 📍 **Where** | [`create_scheduler` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/scheduler.py#L223-L268 "src/training/scheduler.py::create_scheduler") · [`WarmupCosineScheduler.step` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/scheduler.py#L155-L172 "src/training/scheduler.py::WarmupCosineScheduler.step") · state via [`_SchedulerMixin` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/scheduler.py#L16-L23 "src/training/scheduler.py::_SchedulerMixin") |
| 📞 **Called by** | built by `create_trainer`; `.step()` called by `train_epoch` **after every optimizer step**; `.state_dict()` by `save_checkpoint` |
| ⚙️ **Computes** | step < warmup: `lr = base·step/warmup`; after: `lr = min + ½(base − min)(1 + cos(π·progress))` |
| ➡️ **Goes to** | writes `param_group["lr"]` inside the AdamW object (nothing is returned) |

```python
self.current_step += 1
if self.warmup_steps > 0 and self.current_step < self.warmup_steps:
    lr = self.base_lr * (self.current_step / self.warmup_steps)
else:
    progress = min(max(self.current_step - self.warmup_steps, 0) / decay_steps, 1.0)
    lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
for param_group in self.optimizer.param_groups:
    param_group["lr"] = lr
```

![lr schedule](figures/07_lr_schedule.png)

| Why warm up? | Why decay? |
|---|---|
| At step 0 AdamW's `v` estimate is based on one gradient → steps can be wild; a small lr until the statistics settle | Large lr keeps bouncing around the minimum; shrinking it lets the weights settle into it |

> [!NOTE]
> **Two quirks visible in the figure.** (1) The very first `optimizer.step()` uses the **full** 3e-4 (the scheduler only
> edits lr *after* step 1), then drops to 1.5e-6 — a one-step spike. (2) `total_steps = len(train_loader) × epochs`
> counts **batches**; with `gradient_accumulation_steps > 1` there are fewer optimizer steps, so the cosine would
> stop part-way down. Harmless with the configs in the repo (accumulation = 1).

Other schedule types you can pick with `scheduler_type`:
[`warmup` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/scheduler.py#L26-L70 "src/training/scheduler.py::WarmupScheduler") (linear warm-up, then constant) ·
[`cosine` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/scheduler.py#L73-L120 "src/training/scheduler.py::CosineAnnealingScheduler") ·
[`linear` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/scheduler.py#L179-L220 "src/training/scheduler.py::LinearScheduler") (linear decay).

---

<a id="t_train"></a>
### Box 21 · `Trainer.train(num_epochs)`

| | |
|---|---|
| 📍 **Where** | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L279-L318 "src/training/trainer.py::Trainer.train") |
| 📞 **Called by** | `train_model.main()` (last real line) |
| ⚙️ **Computes** | `for epoch in range(current_epoch, num_epochs)`: `train_epoch()` → `validate()` → `save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")` → if `val_loss < best_val_loss`: save again with `is_best=True` (also writes `best_model.pt`) |
| ➡️ **Returns** | `None` — results are the files + printed metrics |

Starting the range at `current_epoch` is what makes `--resume_from` continue where it stopped (`load_checkpoint` restores it).

<a id="s_epoch"></a>
### Box 22 · `Trainer.train_epoch()`: the inner loop, line by line

| | |
|---|---|
| 📍 **Where** | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L102-L180 "src/training/trainer.py::Trainer.train_epoch") |
| 📞 **Called by** | `Trainer.train` once per epoch |
| ➡️ **Returns → goes to** | `metrics_tracker.compute()` = epoch averages → printed by `train` |

<a id="s_batch"></a>
**Box 23 · batch to device** [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L116-L119 "src/training/trainer.py::Trainer.train_epoch@for batch_idx, (input_ids..attention_mask = attention_mask.to") —
`model.train()` (dropout ON) was called at the top; each tensor is copied host → device.

<a id="s_fwd"></a>
**Box 24 · forward** [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L121-L124 "src/training/trainer.py::Trainer.train_epoch@if self.use_amp:..loss = self.loss_fn(logits, target_ids)") — `logits, _ = self.model(input_ids, attention_mask=attention_mask)` → [04 · forward](04_model_forward.md#m_fwd).

<a id="amp"></a>
With `use_amp` the forward + loss run under `autocast(device_type="cuda")` → matmuls in FP16 on tensor cores ([06 §3](06_hardware_view.md#units)).

<a id="s_loss"></a>
#### Box 25 · `LanguageModelingLoss.forward(logits, targets)`

| | |
|---|---|
| 📍 **Where** | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/loss.py#L34-L67 "src/training/loss.py::LanguageModelingLoss.forward") |
| 📞 **Called by** | `train_epoch`, `validate` |
| ⚙️ **Computes** | reshape `(B,T,V) → (B·T, V)`, `(B,T) → (B·T)`; `F.cross_entropy(..., ignore_index=pad)` = mean over non-PAD positions of `−log softmax(logits)[target]` |
| ➡️ **Returns → goes to** | 0-dim tensor → `.backward()` and → metrics |

```python
logits  = logits.view(-1, logits.size(-1))     # (B*T, 8192)
targets = targets.view(-1)                     # (B*T,)
loss = F.cross_entropy(logits, targets, ignore_index=self.pad_token_id,
                       label_smoothing=self.label_smoothing)
```

How to read a loss value: random guessing over 8 192 tokens = ln 8192 = **9.01**. Your 3-epoch tiny model reached
val **3.63** → "as unsure as choosing uniformly among e³·⁶³ ≈ 38 tokens" (that number is the perplexity).

<a id="s_back"></a>
#### Box 26 · `loss / accum_steps → backward()`

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L132-L138 "src/training/trainer.py::Trainer.train_epoch@raw_loss = loss.detach()..loss.backward()")

```python
raw_loss = loss.detach()                          # un-scaled copy, only for logging
loss = loss / self.gradient_accumulation_steps    # so k accumulated batches = one average
if self.use_amp: self.scaler.scale(loss).backward()
else:            loss.backward()                  # ADDS d(loss)/dw into every w.grad
```

`.backward()` **accumulates** into `.grad` (it does not overwrite). That is exactly what makes gradient accumulation
work — and why `zero_grad()` is needed after each optimizer step. Dividing by `k` makes `k` small batches behave like
one `k×` bigger batch; `raw_loss` keeps the metric on the normal scale.

<a id="s_step"></a>
#### Box 27 · clip → `optimizer.step()` → `zero_grad()` → `scheduler.step()`

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L140-L161 "src/training/trainer.py::Trainer.train_epoch@should_step = ..self.global_step += 1")

![grad accumulation](figures/07_grad_accumulation.png)

| Line | Why |
|---|---|
| `should_step = (batch_idx+1) % accum == 0 or last batch` | only every *k*-th batch updates weights (the last partial group too) |
| `scaler.unscale_(optimizer)` (AMP) | gradients were multiplied by the loss scale; undo before clipping |
| `clip_grad_norm_(params, 1.0)` | if ‖all gradients‖₂ > 1.0, scale them all down to norm 1.0 → protects against a single huge step |
| `optimizer.step()` / `scaler.step` | AdamW update (AMP: skipped if an inf/NaN gradient is found) |
| `optimizer.zero_grad(set_to_none=True)` | free the `.grad` buffers for the next accumulation window |
| `scheduler.step()` · `global_step += 1` | lr for the next update · counter saved in the checkpoint |

<a id="s_metrics"></a>
#### Box 28 · `compute_all_metrics` → `MetricsTracker`

| | |
|---|---|
| 📍 **Where** | [`compute_all_metrics` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/loss.py#L248-L273 "src/training/loss.py::compute_all_metrics") · [`compute_perplexity` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/loss.py#L70-L95 "src/training/loss.py::compute_perplexity") · [`compute_accuracy` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/loss.py#L98-L133 "src/training/loss.py::compute_accuracy") · [`compute_top_k_accuracy` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/loss.py#L136-L175 "src/training/loss.py::compute_top_k_accuracy") · [`MetricsTracker` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/loss.py#L178-L244 "src/training/loss.py::MetricsTracker") |
| 📞 **Called by** | `train_epoch` (with `logits.detach()`, `raw_loss`) and `validate`, every batch |
| ⚙️ **Computes** | `loss`, `perplexity = exp(loss)`, `accuracy` = argmax == target over non-PAD, `top5_accuracy` = target ∈ top-5 |
| ➡️ **Returns → goes to** | dict → `MetricsTracker.update(**)` (running sum + count) → tqdm bar → `compute()` at epoch end |

> [!NOTE]
> The tracker averages **per batch**, and perplexity is computed **per batch** then averaged. Since `exp` is convex,
> mean(exp(loss)) ≥ exp(mean(loss)) — your report shows exactly this: val loss 3.63 → exp = 37.7, reported
> perplexity **38.21**; small: exp(3.09) = 22.0 vs **22.31**. A token-weighted `exp(total_loss / total_tokens)` is the textbook value.

<a id="s_val"></a>
### Box 29 · `Trainer.validate()`

| | |
|---|---|
| 📍 **Where** | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L182-L212 "src/training/trainer.py::Trainer.validate") |
| 📞 **Called by** | `Trainer.train` after every epoch |
| ⚙️ **Computes** | `model.eval()` (dropout OFF) + `torch.no_grad()` (no graph, no `.grad`) → same forward, loss and metrics on the val loader |
| ➡️ **Returns → goes to** | val metrics → `val_metrics["loss"]` decides `best_model.pt` |

<a id="s_save"></a>
### Box 30 · `Trainer.save_checkpoint(filename, is_best)` and `load_checkpoint(path)`

| | |
|---|---|
| 📍 **Where** | [`save_checkpoint` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L214-L248 "src/training/trainer.py::Trainer.save_checkpoint") · [`load_checkpoint` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L250-L277 "src/training/trainer.py::Trainer.load_checkpoint") |
| 📞 **Called by** | `train` each epoch; `load_checkpoint` by `train_model.main` when `--resume_from` is given |
| ➡️ **Writes** | `torch.save(dict)` to `checkpoint_dir/filename`, plus `best_model.pt` if `is_best` |

<a id="f_ckpt"></a>
### Box 31 · What is inside a checkpoint (the real `submission/best_model.pt`)

| Key | Value in the repo file | Needed for |
|---|---|---|
| `epoch` | `0` (= after the 1st epoch) | resume: which epoch to start from |
| `global_step` | `3017` | resume: scheduler position, logging |
| `model_state_dict` | 69 tensors, 5.26 M parameters | **inference** + resume |
| `optimizer_state_dict` | AdamW `m`, `v`, step per parameter | resume (without it AdamW restarts cold) |
| `scheduler_state_dict` | `{"current_step": 3017}` | resume |
| `best_val_loss` | `4.426` | resume: when to write the next `best_model.pt` |
| `config` | the `train_config` dict incl. **`model_config`** (d=256, L=4, H=4, **post**-norm) | rebuild the architecture at inference |
| `scaler_state_dict` | (only with AMP) | resume AMP |

> [!NOTE]
> When the val loss improves, `train` calls `save_checkpoint` **twice** with the same filename, so
> `checkpoint_epoch_N.pt` is written two times and `best_model.pt` once — wasted I/O, not a bug.

**Next:** using the checkpoint to write stories → [08 Generation](08_generation.md)
