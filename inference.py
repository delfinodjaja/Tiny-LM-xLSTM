"""python inference.py yourname/modelname "Once upon a time" """
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CONTEXT = 512  # block size used in training


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens=120, temperature=0.8, top_k=50,
             repetition_penalty=1.1):
    """temperature=0 means greedy: plain argmax, no penalty, no top-k."""
    device = model.device.type
    ids = tok.encode(prompt, add_special_tokens=False)
    start = len(ids)
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-CONTEXT:]], device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(input_ids=x).logits
        logits = logits[0, -1].float()
        logits[len(tok):] = -float("inf")  # spare ids the tokenizer never produces

        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            if repetition_penalty != 1.0:
                seen = torch.tensor(list(set(ids[-256:])), device=device)
                s = logits[seen]
                logits[seen] = torch.where(s > 0, s / repetition_penalty, s * repetition_penalty)
            logits = logits / temperature
            if top_k > 0:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[-1]
                logits[logits < kth] = -float("inf")
            nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1))

        if nxt == tok.eos_token_id:
            break
        ids.append(nxt)
    return tok.decode(ids[start:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="Hugging Face repo ID or local folder")
    ap.add_argument("prompt")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=50, help="0 = off")
    ap.add_argument("--repetition-penalty", type=float, default=1.1, help="1.0 = off")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                                                 dtype=torch.float32)
    model.to(device).eval()

    print(args.prompt + generate(model, tok, args.prompt, args.max_new_tokens,
                                 args.temperature, args.top_k, args.repetition_penalty))


if __name__ == "__main__":
    main()