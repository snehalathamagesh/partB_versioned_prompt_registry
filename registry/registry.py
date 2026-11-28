import os, yaml
from jinja2 import Template

class PromptRegistry:
    def __init__(self, prompts_dir="repo/registry/prompts"):
        self.prompts = {}
        for fname in sorted(os.listdir(prompts_dir)):
            if fname.endswith(".yaml"):
                with open(os.path.join(prompts_dir, fname)) as f:
                    data = yaml.safe_load(f)
                    self.prompts[(data["id"], data["version"])] = data

    def list_prompts(self):
        return [{"id": k[0], "version": k[1], "role": v["role"]} for k, v in self.prompts.items()]

    def get(self, prompt_id, version="1.0.0", model=None):
        entry = self.prompts.get((prompt_id, version))
        if not entry:
            raise KeyError(f"Prompt {prompt_id} v{version} not found")
        variant_cfg = entry.get("model_variants", {}).get(model, {}) if model else {}
        return {**entry, "resolved_variant": variant_cfg}

    def render(self, prompt_id, version="1.0.0", model=None, **kwargs):
        entry = self.get(prompt_id, version=version, model=model)
        rendered = Template(entry["template"]).render(**kwargs)
        return rendered, entry
