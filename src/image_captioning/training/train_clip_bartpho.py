import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

from image_captioning.data.clip_feature_dataset import ClipCaptionDataset
from image_captioning.models.clip_bartpho import ClipBartpho


def norm(s):
    return " ".join(s.lower().strip().split())


# ---------------- CIDEr-D (IDF tính trên toàn tập train) ----------------
def _ngrams(words, n=4):
    c = Counter()
    for k in range(1, n + 1):
        for i in range(len(words) - k + 1):
            c[tuple(words[i : i + k])] += 1
    return c


class CiderD:
    def __init__(self, refs, n=4, sigma=6.0):
        """refs: dict khóa -> list caption đã chuẩn hóa."""
        self.n, self.sigma = n, sigma
        self.df = defaultdict(float)
        cooked = {}
        for key, caps in refs.items():
            cs = [_ngrams(c.split(), n) for c in caps]
            cooked[key] = (cs, [len(c.split()) for c in caps])
            for g in set(g for c in cs for g in c):
                self.df[g] += 1.0
        self.log_n = math.log(float(len(refs)))
        self.ref = {}
        for key, (cs, lens) in cooked.items():
            self.ref[key] = [(*self._vec(c), l) for c, l in zip(cs, lens)]

    def _vec(self, counts):
        vec = [dict() for _ in range(self.n)]
        nrm = [0.0] * self.n
        for g, tf in counts.items():
            k = len(g) - 1
            df = math.log(max(1.0, self.df.get(g, 0.0)))
            vec[k][g] = tf * (self.log_n - df)
            nrm[k] += vec[k][g] ** 2
        return vec, [math.sqrt(x) for x in nrm]

    def score(self, key, hyp):
        words = hyp.split()
        hv, hn = self._vec(_ngrams(words, self.n))
        hl = len(words)
        total = 0.0
        for rv, rn, rl in self.ref[key]:
            pen = math.exp(-((hl - rl) ** 2) / (2 * self.sigma ** 2))
            for k in range(self.n):
                v = sum(min(val, rv[k].get(g, 0.0)) * rv[k].get(g, 0.0)
                        for g, val in hv[k].items())
                if hn[k] != 0 and rn[k] != 0:
                    v /= hn[k] * rn[k]
                total += v * pen
        return total / self.n / len(self.ref[key]) * 10.0


# ---------------- Đánh giá trên val (CIDEr + BLEU-4 chuẩn) ----------------
@torch.no_grad()
def evaluate(model, ds, tok, device, use_cuda, beams=3, bs=32):
    model.eval()
    n = len(ds.features)
    preds = []
    for s in range(0, n, bs):
        f = ds.features[s : s + bs].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            preds.extend(model.generate(f, tok, num_beams=beams))
    res = {i: [norm(preds[i])] for i in range(n)}
    gts = {i: [norm(c) for c in ds.refs[i]] for i in range(n)}
    cider, _ = Cider().compute_score(gts, res)
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    return cider, bleu[3], preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--ckpt", default="checkpoints/clip_bartpho/best.pt")
    p.add_argument("--out", default="checkpoints/clip_bartpho/best_scst.pt")
    p.add_argument("--batch_size", type=int, default=8, help="số ẢNH mỗi bước")
    p.add_argument("--num_samples", type=int, default=5, help="K câu sinh ngẫu nhiên mỗi ảnh")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr_bart", type=float, default=5e-6)
    p.add_argument("--lr_proj", type=float, default=1e-5)
    p.add_argument("--max_len", type=int, default=40)
    p.add_argument("--patience", type=int, default=5)
    args = p.parse_args()

    root = Path(args.root)
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    B, K = args.batch_size, args.num_samples

    ckpt = torch.load(root / args.ckpt, map_location="cpu")
    bart_name = ckpt["args"]["bart_name"]
    tok = AutoTokenizer.from_pretrained(bart_name)
    pad_id, eos_id = tok.pad_token_id, tok.eos_token_id

    model = ClipBartpho(bart_name)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.set_stage("full")  # mở toàn bộ tham số, nhưng learning rate rất nhỏ

    tr = ClipCaptionDataset(root / "data/processed/train.jsonl", root / "data/clip_features/train.pt")
    va = ClipCaptionDataset(root / "data/processed/val.jsonl", root / "data/clip_features/val.pt")
    n_train = len(tr.features)

    print("Đang xây IDF cho CIDEr-D từ tập train...")
    cider = CiderD({i: [norm(c) for c in tr.refs[i]] for i in range(n_train)})

    proj_params = list(model.ln.parameters()) + list(model.proj.parameters())
    proj_ids = {id(q) for q in proj_params}
    bart_params = [q for q in model.parameters() if q.requires_grad and id(q) not in proj_ids]
    opt = torch.optim.AdamW(
        [{"params": proj_params, "lr": args.lr_proj},
         {"params": bart_params, "lr": args.lr_bart}],
        weight_decay=0.0,
    )

    best_cider, best_b4, _ = evaluate(model, va, tok, device, use_cuda)
    print(f"Điểm val ban đầu (trước SCST): CIDEr {best_cider:.4f} | BLEU-4 {best_b4:.4f}")
    saved, bad = False, 0

    for epoch in range(1, args.epochs + 1):
        model.eval()  # tắt dropout để chính sách lúc sinh mẫu và lúc tính log-prob giống nhau
        perm = torch.randperm(n_train).tolist()
        sum_r, cnt = 0.0, 0
        pbar = tqdm(range(0, n_train, B), desc=f"SCST epoch {epoch}")
        for s in pbar:
            ids = perm[s : s + B]
            nb = len(ids)
            feats = ds_feats = tr.features[ids].to(device)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                vis = model.encode_image(feats)                 # có gradient
                vis_rep = vis.repeat_interleave(K, dim=0)       # [nb*K, 197, d]
                with torch.no_grad():
                    seqs = model.bart.generate(
                        encoder_outputs=BaseModelOutput(last_hidden_state=vis_rep.detach()),
                        decoder_start_token_id=eos_id,
                        do_sample=True, top_k=0, top_p=1.0, temperature=1.0,
                        num_beams=1, no_repeat_ngram_size=0, max_length=args.max_len,
                    )
                dec_in, target = seqs[:, :-1], seqs[:, 1:]
                logits = model.bart(
                    encoder_outputs=BaseModelOutput(last_hidden_state=vis_rep),
                    decoder_input_ids=dec_in,
                ).logits

            logp = torch.log_softmax(logits.float(), dim=-1)
            logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)  # [nb*K, T-1]
            mask = (target != pad_id).float()

            hyps = tok.batch_decode(seqs, skip_special_tokens=True)
            rewards = torch.tensor(
                [[cider.score(ids[b], norm(hyps[b * K + k])) for k in range(K)] for b in range(nb)],
                device=device, dtype=torch.float32,
            )                                                          # [nb, K]
            baseline = (rewards.sum(1, keepdim=True) - rewards) / (K - 1)  # trung bình K-1 câu còn lại
            adv = (rewards - baseline).reshape(-1, 1)

            loss = -(adv * logp * mask).sum() / mask.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

            sum_r += rewards.mean().item()
            cnt += 1
            pbar.set_postfix(reward=f"{sum_r / cnt:.3f}")

        val_cider, val_b4, preds = evaluate(model, va, tok, device, use_cuda)
        print(f"epoch {epoch} | reward train TB {sum_r / cnt:.3f} | "
              f"val CIDEr {val_cider:.4f} | val BLEU-4 {val_b4:.4f}")
        for i in range(3):
            print(f"  [{i}] sinh: {preds[i]}\n      gốc: {va.refs[i][0]}")

        if val_cider > best_cider:
            best_cider, bad, saved = val_cider, 0, True
            out = root / args.out
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "args": ckpt["args"]}, out)
            print(f"  -> lưu {args.out} (val CIDEr {val_cider:.4f})")
        else:
            bad += 1
            if bad >= args.patience:
                print("Dừng sớm.")
                break

    if not saved:
        print("SCST không vượt được điểm val ban đầu nên không lưu checkpoint mới.")


if __name__ == "__main__":
    main()