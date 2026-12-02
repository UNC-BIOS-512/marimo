# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface-hub",
#     "marimo",
#     "numpy",
#     "open-clip-torch==4.2.2",
#     "pillow",
#     "torch>=2.11,<2.12",
#     "torchvision>=0.26,<0.27",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import tarfile, urllib.request
    from pathlib import Path

    # Download the Oxford-IIIT Pet pictures one time (about 800 MB)
    pet_dir = Path("pets")
    if not (pet_dir / "done").exists():
        pet_dir.mkdir(exist_ok=True)
        _tar = pet_dir / "images.tar.gz"
        urllib.request.urlretrieve(
            "https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz", _tar
        )
        with tarfile.open(_tar) as _t:
            _t.extractall(pet_dir, filter="data")
        (pet_dir / "done").touch()

    pet_files = sorted(
        p.name
        for p in (pet_dir / "images").glob("*.jpg")
        if not p.name.startswith(".")
    )
    len(pet_files)
    return pet_dir, pet_files


@app.cell
def _(mo, pet_files):
    image_picker = mo.ui.dropdown(
        options=pet_files,
        value="Bengal_168.jpg",
        label="Pick a picture",
        searchable=True,
    )
    image_picker
    return (image_picker,)


@app.cell
def _(image_picker, mo, pet_dir):
    mo.image(
        src=pet_dir / "images" / image_picker.value,
        width=400,
        caption=image_picker.value,
    )
    return


@app.cell
def _(pet_dir, pet_files):
    import io, random
    import numpy as np
    import torch, open_clip
    from PIL import Image
    from huggingface_hub import hf_hub_download

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, _, clip_prep = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="openai"
    )
    clip_model = clip_model.eval().to(device)

    # SAE file: one line of text, then the weights
    with open(
        hf_hub_download("osunlp/SAE_CLIP_24K_ViT-B-16_IN1K", "sae.pt"), "rb"
    ) as _f:
        _f.readline()
        sae = torch.load(
            io.BytesIO(_f.read()), map_location=device, weights_only=True
        )

    _acts = {}
    _hook = lambda m, i, o: _acts.update(x=o)
    clip_model.visual.transformer.resblocks[10].register_forward_hook(_hook)

    def patch_tokens(images):
        """196 patch vectors for each image (CLS dropped)."""
        _x = torch.stack([clip_prep(im.convert("RGB")) for im in images]).to(
            device
        )
        with torch.no_grad():
            clip_model.encode_image(_x)
        _o = _acts["x"]
        if _o.shape[0] != len(images):
            _o = _o.permute(1, 0, 2)
        return _o[:, 1:, :]

    # Average patch vector, estimated from 512 pet images
    _names = random.Random(0).sample(pet_files, 512)
    act_mean = torch.cat(
        [
            patch_tokens(
                [
                    Image.open(pet_dir / "images" / n)
                    for n in _names[k : k + 64]
                ]
            ).mean(1)
            for k in range(0, 512, 64)
        ]
    ).mean(0)
    act_scalar = 0.4406  # from the data README

    def latent_map(name, latent_id):
        """14 x 14 grid of scores for one image and one latent."""
        _x = (
            patch_tokens([Image.open(pet_dir / "images" / name)])[0] - act_mean
        ) / act_scalar
        _h = (_x - sae["b_dec"]) @ sae["W_enc"][:, latent_id] + sae["b_enc"][
            latent_id
        ]
        return torch.relu(_h).reshape(14, 14).cpu().numpy()

    return Image, latent_map, np


@app.cell
def _(mo):
    latent_box = mo.ui.number(
        start=0, stop=24575, value=4227, label="latent_id"
    )
    opacity_slider = mo.ui.slider(
        0, 1, step=0.05, value=0.8, label="Overlay strength"
    )
    vmax_slider = mo.ui.slider(
        1, 20, step=0.5, value=4.5, label="Score for full color"
    )
    mo.vstack([latent_box, opacity_slider, vmax_slider])
    return latent_box, opacity_slider, vmax_slider


@app.cell
def _(
    Image,
    image_picker,
    latent_box,
    latent_map,
    mo,
    np,
    opacity_slider,
    pet_dir,
    vmax_slider,
):
    _scores = latent_map(image_picker.value, int(latent_box.value))

    # Same resize and center crop that CLIP sees
    _img = Image.open(pet_dir / "images" / image_picker.value).convert("RGB")
    _s = 224 / min(_img.size)
    _img = _img.resize(
        (round(_img.width * _s), round(_img.height * _s)), Image.BICUBIC
    )
    _l, _t = (_img.width - 224) // 2, (_img.height - 224) // 2
    _img = _img.crop((_l, _t, _l + 224, _t + 224))

    _a = np.clip(_scores / vmax_slider.value, 0, 1) * opacity_slider.value
    _a = np.kron(_a, np.ones((16, 16)))[..., None]
    # Scores alone: white = 0, orange = full color
    _c = np.clip(_scores / vmax_slider.value, 0, 1)
    _c = np.kron(_c, np.ones((16, 16)))[..., None]
    _only = (255 * (1 - _c) + np.array([255, 140, 0]) * _c).astype(np.uint8)
    _only[::16, :] = 180
    _only[:, ::16] = 180

    _over = (np.array(_img) * (1 - _a) + np.array([255, 140, 0]) * _a).astype(
        np.uint8
    )

    mo.vstack(
        [
            mo.hstack(
                [
                    mo.image(_img, width=336, caption="What CLIP sees"),
                    mo.image(
                        Image.fromarray(_only),
                        width=336,
                        caption="Activations",
                    ),
                    mo.image(
                        Image.fromarray(_over), width=336, caption="Overlay"
                    ),
                ],
                justify="start",
            ),
            mo.md(f"Highest patch score: **{_scores.max():.2f}**"),
        ]
    )
    return


if __name__ == "__main__":
    app.run()

