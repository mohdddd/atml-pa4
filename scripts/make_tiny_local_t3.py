"""LOCAL TESTS ONLY: two tiny random Qwen2 models (target 2 layers / draft 1 layer) sharing one byte-level BPE
tokenizer with the Qwen chat-template layout and <|im_end|> / <|endoftext|> specials, plus a generation_config that
mimics Qwen2.5-Instruct's defaults (which our samplers must ignore). Never used on Kaggle.

    python scripts/make_tiny_local_t3.py /tmp/t3  ->  PA4_T3_TARGET_DIR=/tmp/t3/target PA4_T3_DRAFT_DIR=/tmp/t3/draft
"""
import random
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GenerationConfig, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
from make_tiny_local_t2 import CHAT  # noqa: E402  (same chat template layout)

out = Path(sys.argv[1])
rng = random.Random(0)
words = ["Janet", "ducks", "lay", "eggs", "per", "day", "How", "many", "dollars", "does", "she", "make", "Read", "this",
         "report", "date", "Return", "only", "the", "month", "Invoice", "purchased", "crates", "Shipping", "label", "code",
         "January", "February", "March", "answer", "is", "total", "+", "=", "\\boxed{", "}", "####"]
text = [" ".join(rng.choice(words) for _ in range(25)) + f" {rng.randrange(10**4)}.\n" for _ in range(3000)]
tk = Tokenizer(models.BPE(unk_token="[UNK]"))
tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)])
tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(text, trainers.BpeTrainer(vocab_size=700, special_tokens=["[UNK]", "<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", unk_token="[UNK]", pad_token="<|endoftext|>",
                              additional_special_tokens=["<|im_start|>", "<|im_end|>"])
tok.chat_template = CHAT
V = len(tok) + 8  # padded logit dimension, like Qwen's 151,936 > len(tokenizer)
gc = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1,
                      eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")],
                      pad_token_id=tok.pad_token_id)
for name, layers, hid, seed in (("target", 2, 256, 0), ("draft", 1, 128, 1)):
    cfg = Qwen2Config(vocab_size=V, hidden_size=hid, intermediate_size=2 * hid, num_hidden_layers=layers, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=True)
    torch.manual_seed(seed)
    m = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        m.model.embed_tokens.weight.mul_(4.0)  # sharper (but not one-hot) next-token distributions
    m = m.half()
    m.generation_config = gc
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(d)
    tok.save_pretrained(d)
print("vocab", len(tok), "logits", V, "->", out)
