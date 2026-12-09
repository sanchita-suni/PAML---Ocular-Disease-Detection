# Deploying v2 to Hugging Face (not done yet: run these yourself)

Author: Sanchita Sunil. Prerequisites: `checkpoints/v2/model.pth` and `checkpoints/v2/config.json`
exist (written by `evaluate_v2.py`). `hf` may not be on PATH on Windows; `python -m huggingface_hub.cli.hf`
is the same CLI.

```bash
HF="python -m huggingface_hub.cli.hf"
$HF auth login            # paste the token into the prompt, never into chat or a file in the repo
$HF auth whoami           # note your username -> USER below

USER=your-hf-username
MODEL=$USER/odir5k-dual-eye-convnext
SPACE=$USER/odir5k-dual-eye-demo

# 1) Model repo: weights + config + model card
$HF repos create $MODEL --repo-type model --exist-ok
$HF upload $MODEL checkpoints/v2/model.pth model.pth
$HF upload $MODEL checkpoints/v2/config.json config.json
$HF upload $MODEL deploy/model_card.md README.md

# 2) Space: code only (weights are downloaded from the model repo at startup)
$HF repos create $SPACE --repo-type space --space-sdk gradio --exist-ok
$HF upload $SPACE . . --repo-type space --include "app.py" --include "inference.py" --include "requirements.txt" --include "odir/*.py"
$HF upload $SPACE deploy/space_README.md README.md --repo-type space
```

If your HF username is not `sanchita-suni`, either change the default `HF_MODEL_REPO` in `inference.py`
before uploading, or set a Space variable `HF_MODEL_REPO=<USER>/odir5k-dual-eye-convnext`
(Space -> Settings -> Variables).

Then put the Space URL into the README link placeholder.
