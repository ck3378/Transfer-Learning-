"""Text embeddings for the vocabulary with the same CLIP model as the image embeddings.
    python lb/text.py ViT-H-14-quickgelu dfn5b dfnH
Saves features/txt_<tag>.pt: {tpl: (C, D) per template, 'desc', 'sup', 'wn_names', 'wn_sup', 'wn_<tpl>'}"""
import os, sys
import torch, torch.nn.functional as F
torch.set_num_threads(6)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vocab

OUT = os.environ.get("LB_OUT", "../../local_runs")
dev = os.environ.get("LB_DEV") or ("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def enc(model, tok, texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        out.append(F.normalize(model.encode_text(tok(texts[i:i + bs]).to(dev)).float(), dim=1).cpu())
    return torch.cat(out)


def main(name, pre, tag):
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pre)
    model = model.eval().to(dev)
    tok = open_clip.get_tokenizer(name)
    desc, sup = vocab.in1k()
    first = [d.split(",")[0].strip() for d in desc]
    res = {"desc": desc, "sup": sup}
    for g in ["bird", "dog", "reptile", "animal"]:
        res[f"gen_{g}"] = enc(model, tok, [vocab.TEMPLATES["gen"].format(g=g, d=d) for d in desc])
    res["gen_nog"] = enc(model, tok, [vocab.TEMPLATES["gen_nog"].format(d=d) for d in desc])
    res["nat"] = enc(model, tok, [vocab.TEMPLATES["nat"].format(n=n) for n in first])
    res["photo"] = enc(model, tok, [vocab.TEMPLATES["photo"].format(n=n) for n in first])
    # all synonyms averaged
    syn = []
    for d in desc:
        e = enc(model, tok, [vocab.TEMPLATES["nat"].format(n=n.strip()) for n in d.split(",")])
        syn.append(F.normalize(e.mean(0), dim=0))
    res["nat_syn"] = torch.stack(syn)
    wn_names, wn_sup = vocab.wordnet_extra(desc)
    res["wn_names"], res["wn_sup"] = wn_names, wn_sup
    res["wn_nat"] = enc(model, tok, [vocab.TEMPLATES["nat"].format(n=n) for n in wn_names])
    res["wn_gen_nog"] = enc(model, tok, [vocab.TEMPLATES["gen_nog"].format(d=n) for n in wn_names])
    for g in ["bird", "dog", "reptile", "animal"]:
        res[f"wn_gen_{g}"] = enc(model, tok, [vocab.TEMPLATES["gen"].format(g=g, d=n) for n in wn_names])
    res["scale"] = float(model.logit_scale.exp())
    torch.save(res, os.path.join(OUT, "features", f"txt_{tag}.pt"))
    print("saved", len(desc), len(wn_names), res["scale"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
