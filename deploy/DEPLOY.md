# Deployment (Hugging Face)

Author: Sanchita Sunil. Hugging Face account: `sally77`.

| What | Where | Contents |
|---|---|---|
| Model repo | https://huggingface.co/sally77/odir5k-dual-eye-convnext | `model.pth`, `config.json`, `model.onnx`, model card (`deploy/model_card.md`) |
| Live demo (static Space) | https://huggingface.co/spaces/sally77/odir5k-dual-eye-demo, direct URL https://sally77-odir5k-dual-eye-demo.static.hf.space | everything in `web/`, plus `deploy/space_static_README.md` as `README.md` |

The demo is a static site: the model runs in the browser with ONNX Runtime Web and is downloaded from the
model repo. Static Spaces are free. Gradio Spaces need a paid Hugging Face plan, so `app.py` is not hosted;
`deploy/space_gradio_README.md` is its Space README if that changes (`sdk: gradio`).

`deploy/space_static_README.md` sets the COOP/COEP headers that make the page cross-origin isolated, which
lets ONNX Runtime use several CPU threads when WebGPU is not available.

## Updating

Log in first (`python -m huggingface_hub.cli.hf auth login`, token with Write access; paste it only into
that prompt). The commands use the Python API because on Windows the `hf` CLI expands `*` wildcards itself.

```bash
# 1) After retraining / re-exporting: weights, config and the ONNX export
python evaluate_v2.py ...                      # writes checkpoints/v2/model.pth + config.json
python scripts/export_onnx.py --check 40       # writes checkpoints/v2/model.onnx and compares with PyTorch

python - <<'EOF'
from huggingface_hub import HfApi
api, M = HfApi(), "sally77/odir5k-dual-eye-convnext"
for local, remote in [("checkpoints/v2/model.pth", "model.pth"), ("checkpoints/v2/config.json", "config.json"),
                      ("checkpoints/v2/model.onnx", "model.onnx"), ("deploy/model_card.md", "README.md")]:
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=M)
EOF

# 2) The site
python - <<'EOF'
from huggingface_hub import HfApi
api, S = HfApi(), "sally77/odir5k-dual-eye-demo"
api.create_repo(S, repo_type="space", space_sdk="static", exist_ok=True)
api.upload_folder(folder_path="web", repo_id=S, repo_type="space")
api.upload_file(path_or_fileobj="deploy/space_static_README.md", path_in_repo="README.md", repo_id=S, repo_type="space")
EOF
```

When the published model changes, bump `CACHE_NAME` in `web/app.js` so returning visitors download the
new file instead of the copy their browser kept.

To test the site locally against a local model, serve the repo and open
`web/index.html?model=<url of a folder with model.onnx and config.json>/`. Add `&cpu` to force the CPU
backend.
