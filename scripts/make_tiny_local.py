"""LOCAL TESTS ONLY: a tiny random Qwen2 model + tokenizer + synthetic locked data files (no downloads).

    python scripts/make_tiny_local.py /tmp/pa4_tiny     -> /tmp/pa4_tiny/{model,data}
Use with PA4_T1_MODEL_DIR=/tmp/pa4_tiny/model PA4_T1_DATA_DIR=/tmp/pa4_tiny/data. Never used on Kaggle.
"""
import gzip, json, random, sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

out = Path(sys.argv[1])
words = ["the", "a", "cat", "dog", "runs", "jumps", "over", "under", "house", "tree", "red", "blue", "quickly",
         "slowly", "man", "woman", "is", "was", "and", "then", "ball", "car", "park", "eats", "food", "water"]
rng = random.Random(0)
text = [" ".join(rng.choice(words) for _ in range(rng.randint(5, 60))) + "." for _ in range(400)]
tk = Tokenizer(models.BPE(unk_token="[UNK]"))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.train_from_iterator(text, trainers.BpeTrainer(vocab_size=256, special_tokens=["[UNK]", "<|endoftext|>"],
                                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", unk_token="[UNK]")
V = len(tok)
cfg = Qwen2Config(vocab_size=V, hidden_size=128, intermediate_size=384, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=True, torch_dtype="float16")
torch.manual_seed(0)
m = Qwen2ForCausalLM(cfg)
for n, p in m.named_parameters():  # q/k/v biases nonzero like Qwen2.5
    if n.endswith("bias"):
        p.data.normal_(0, 0.02)
m = m.half()
(out / "model").mkdir(parents=True, exist_ok=True)
m.save_pretrained(out / "model")
tok.save_pretrained(out / "model")

d = out / "data"; d.mkdir(parents=True, exist_ok=True)
def save(name, rows):
    with gzip.open(d / name, "wt") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
rand = lambda n: [rng.randrange(V) for _ in range(n)]
save("c4_calibration_locked.jsonl.gz", [dict(source_row=i, token_offset=0, token_ids=rand(512)) for i in range(16)])
save("c4_development_locked.jsonl.gz", [dict(source_row=100 + i, token_offset=0, token_ids=rand(512)) for i in range(8)])
for nm in ["wikitext2_test_windows_locked.jsonl.gz", "c4_validation_windows_locked.jsonl.gz"]:
    rows = []
    for i in range(10):
        L = rng.choice([512, 300, 40])
        rows.append(dict(source=nm, source_row=i, token_offset=0, token_ids=rand(L), score_target_offsets=[1, L], scored_tokens=L - 1))
    save(nm, rows)
hs = []
for i in range(24):
    hs.append(dict(order=i, source_row_index=i, example=dict(ind=i, activity_label="Sports", ctx_a=text[i][:60], ctx_b="then the [title] man",
              endings=[text[i + k][:rng.randint(10, 50)] for k in range(1, 5)], label=str(rng.randrange(4)))))
save("hellaswag_val_locked.jsonl.gz", hs)
print("vocab", V, "->", out)
