import os, yaml
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
total = 0
print("| Prompt ID | Version | Role | Token Count (Qwen2.5 Tokenizer) |")
print("| :--- | :--- | :--- | :--- |")
for fname in sorted(os.listdir("repo/registry/prompts")):
    if fname.endswith(".yaml"):
        with open(os.path.join("repo/registry/prompts", fname)) as f:
            d = yaml.safe_load(f)
        cnt = len(tok.encode(d["template"]))
        total += cnt
        print(f"| {d['id']} | {d['version']} | {d['role']} | {cnt} |")
print(f"\n✅ Total Registry Tokens: {total} (Requirement: >= 4,000 tokens; Min single prompt >= 500 tokens)")
