"""LOCAL TESTS ONLY: tiny random Qwen2 model (head_dim 128, GQA 4:2) + a byte-level BPE tokenizer with the Qwen
chat-template layout, <|im_start|>/<|im_end|> specials and single-digit tokens. Never used on Kaggle.

    python scripts/make_tiny_local_t2.py /tmp/pa4_tiny_t2  ->  PA4_T2_MODEL_DIR=/tmp/pa4_tiny_t2
"""
import random
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

CHAT = ("{%- if messages[0]['role'] == 'system' %}{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}"
        "{%- else %}{{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n' }}{%- endif %}"
        "{%- for message in messages %}{%- if not (message.role == 'system' and loop.first) %}"
        "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}{%- endif %}{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}")
out = Path(sys.argv[1])
rng = random.Random(0)
words = ["Ledger", "line", "market", "shipped", "parcels", "to", "warehouse", "at", "checkpoint", "station", "library",
         "IMPORTANT", "RECORD", "access", "code", "for", "CASE", "is", "QUESTION_BEGIN", "What", "the", "Reply", "with",
         "only", "five", "digits", "university", "orchard", "laboratory", "START", "MIDDLE", "END"]
text = [" ".join(rng.choice(words) for _ in range(30)) + f" {rng.randrange(10**5)}.\n" for _ in range(2000)]
tk = Tokenizer(models.BPE(unk_token="[UNK]"))
tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)])
from tokenizers import decoders
tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(text, trainers.BpeTrainer(vocab_size=600, special_tokens=["[UNK]", "<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", unk_token="[UNK]", pad_token="<|endoftext|>",
                              additional_special_tokens=["<|im_start|>", "<|im_end|>"])
tok.chat_template = CHAT
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=512, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=32768, tie_word_embeddings=True)
torch.manual_seed(0)
m = Qwen2ForCausalLM(cfg)
for n, p in m.named_parameters():
    if n.endswith("bias"):
        p.data.normal_(0, 0.02)
m = m.half()
out.mkdir(parents=True, exist_ok=True)
m.save_pretrained(out)
tok.save_pretrained(out)
print("vocab", len(tok), "->", out)
