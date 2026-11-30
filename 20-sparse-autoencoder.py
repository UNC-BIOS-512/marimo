import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import io

    import marimo as mo
    import numpy as np
    import pandas as pd
    import torch

    torch.manual_seed(0)
    np.random.seed(0)

    D_IN = 2
    D_SAE = 5
    STEPS = 20_000
    BATCH = 1024
    RESAMPLE_EVERY = 2_500
    DEAD_WINDOW = 500
    return (
        BATCH,
        DEAD_WINDOW,
        D_IN,
        D_SAE,
        RESAMPLE_EVERY,
        STEPS,
        io,
        mo,
        np,
        pd,
        torch,
    )


@app.cell
def _(mo):
    csv_upload = mo.ui.file(filetypes=[".csv"], label="hidden_activations.csv")
    l1_slider = mo.ui.slider(
        0.05, 1.0, step=0.05, value=0.2, label="L1 coefficient"
    )
    run_button = mo.ui.run_button(label="Train SAE")
    mo.hstack(
        [csv_upload, l1_slider, run_button], justify="start", align="end"
    )
    return csv_upload, l1_slider, run_button


@app.cell(hide_code=True)
def _(D_SAE, mo):
    _ins = [(90, 175), (90, 245)]
    _zs = [(450, 70 + i * 65) for i in range(D_SAE)]
    _outs = [(810, 175), (810, 245)]
    _line = '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="currentColor" stroke-opacity="0.3"/>'
    _wires = "".join(
        _line.format(a[0] + 16, a[1], b[0] - 16, b[1])
        for a in _ins
        for b in _zs
    )
    _wires += "".join(
        _line.format(a[0] + 16, a[1], b[0] - 16, b[1])
        for a in _zs
        for b in _outs
    )

    def _node(p, label, latent):
        style = (
            'fill="#2a9d8f" fill-opacity="0.25" stroke="#2a9d8f" stroke-width="2"'
            if latent
            else 'fill="none" stroke="currentColor" stroke-width="1.5"'
        )
        return (
            f'<circle cx="{p[0]}" cy="{p[1]}" r="16" {style}/>'
            f'<text x="{p[0]}" y="{p[1] + 4}" font-size="12">{label}</text>'
        )

    def _t(x, y, s, bold=False, size=12):
        w = ' font-weight="600"' if bold else ' opacity="0.7"'
        return f'<text x="{x}" y="{y}" font-size="{size}"{w}>{s}</text>'

    _nodes = (
        "".join(_node(p, f"h{i + 1}", False) for i, p in enumerate(_ins))
        + "".join(_node(p, f"z{i + 1}", True) for i, p in enumerate(_zs))
        + "".join(_node(p, f"ĥ{i + 1}", False) for i, p in enumerate(_outs))
    )
    _labels = "".join(
        [
            _t(90, 40, "Input h", True),
            _t(90, 56, "2 values"),
            _t(450, 30, "Latents z", True),
            _t(450, 46, "5 values, ReLU, mostly 0"),
            _t(810, 40, "Output ĥ", True),
            _t(810, 56, "2 values"),
            _t(270, 130, "Encoder", True),
            _t(270, 146, "W_enc (2×5), b_enc"),
            _t(270, 162, "first: h − b_dec"),
            _t(630, 130, "Decoder", True),
            _t(630, 146, "W_dec (5×2), rows scaled to length 1"),
            _t(630, 162, "then: + b_dec"),
            _t(750, 390, "Reconstruction loss", True),
            _t(750, 408, "mean over inputs of (ĥ − h)²"),
            _t(450, 414, "Sparsity loss", True),
            _t(450, 430, "L1 coefficient × sum of z"),
        ]
    )
    _boxes = (
        '<rect x="640" y="370" width="220" height="50" rx="4" fill="none" stroke="currentColor" stroke-opacity="0.5"/>'
        '<rect x="340" y="395" width="220" height="45" rx="4" fill="none" stroke="currentColor" stroke-opacity="0.5"/>'
        '<line x1="810" y1="266" x2="810" y2="368" stroke="currentColor" stroke-opacity="0.6" marker-end="url(#ar)"/>'
        '<line x1="450" y1="358" x2="450" y2="393" stroke="currentColor" stroke-opacity="0.6" marker-end="url(#ar)"/>'
    )
    _defs = (
        '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor" fill-opacity="0.6"/></marker></defs>'
    )
    mo.Html(
        f'<svg viewBox="0 0 900 450" style="width:100%;max-width:900px;text-anchor:middle" role="img" '
        f'aria-label="SAE architecture: 2 inputs, 5 ReLU latents, 2 outputs, reconstruction and L1 sparsity losses">'
        f"{_defs}{_wires}{_nodes}{_labels}{_boxes}</svg>"
    )
    return


@app.cell
def _(csv_upload, io, mo, pd, torch):
    mo.stop(
        not csv_upload.value,
        mo.md("Upload `hidden_activations.csv` to begin."),
    )
    df = pd.read_csv(io.BytesIO(csv_upload.contents()))
    # Only h1 and h2 go to the model; the other columns are kept for export.
    H = torch.tensor(df[["h1", "h2"]].values, dtype=torch.float32)
    H.shape
    return H, df


@app.cell
def _(
    BATCH,
    DEAD_WINDOW,
    D_IN,
    D_SAE,
    H,
    RESAMPLE_EVERY,
    STEPS,
    l1_slider,
    mo,
    run_button,
    torch,
):
    mo.stop(not run_button.value, mo.md("Click **Train SAE** to start."))

    L1_COEFF = l1_slider.value
    torch.manual_seed(0)

    W_enc = torch.randn(D_IN, D_SAE, requires_grad=True)
    W_dec = torch.randn(D_SAE, D_IN, requires_grad=True)
    b_enc = torch.zeros(D_SAE, requires_grad=True)
    b_dec = torch.zeros(D_IN, requires_grad=True)

    def sae_forward(h):
        z = torch.relu((h - b_dec) @ W_enc + b_enc)
        W_dec_unit = W_dec / W_dec.norm(dim=1, keepdim=True)
        return z, z @ W_dec_unit + b_dec

    opt = torch.optim.Adam([W_enc, W_dec, b_enc, b_dec], lr=1e-3)
    last_active = torch.zeros(D_SAE)  # last step each latent was nonzero

    for step in range(1, STEPS + 1):
        h = H[torch.randint(0, len(H), (BATCH,))]
        z, h_hat = sae_forward(h)
        recon_loss = ((h_hat - h) ** 2).mean(dim=1).mean()
        sparsity_loss = z.sum(dim=1).mean()
        loss = recon_loss + L1_COEFF * sparsity_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

        last_active[(z > 0).any(dim=0)] = step
        if step % RESAMPLE_EVERY == 0:
            dead = (step - last_active) >= DEAD_WINDOW
            with torch.no_grad():
                for _j in torch.where(dead)[0]:
                    v = torch.randn(D_IN)
                    v = v / v.norm()
                    W_dec[_j] = v
                    W_enc[:, _j] = v
                    b_enc[_j] = 0.0
            last_active[dead] = step

    mo.md(
        f"L1 coefficient: **{L1_COEFF}**  \n"
        f"Final reconstruction loss: **{recon_loss.item():.5f}**  \n"
        f"Final sparsity loss: **{sparsity_loss.item():.5f}**"
    )
    return W_dec, W_enc, b_dec, b_enc, sae_forward


@app.cell
def _(D_SAE, H, np, pd, sae_forward, torch):
    with torch.no_grad():
        Z, H_HAT = sae_forward(H)
    active_frac = (Z > 0).float().mean(dim=0).numpy()
    check = pd.DataFrame(
        {
            "latent": [f"z{j + 1}" for j in range(D_SAE)],
            "active_frac": active_frac.round(4),
            "flag": np.where(
                active_frac == 0,
                "dead",
                np.where(active_frac > 0.05, "multi-feature?", "ok"),
            ),
        }
    )
    check
    return H_HAT, Z


@app.cell
def _(D_SAE, H_HAT, W_dec, W_enc, Z, b_dec, b_enc, df, np, pd, torch):
    Zn = Z.numpy()
    out = df.copy()
    for _k in range(D_SAE):
        out[f"z{_k + 1}"] = Zn[:, _k]
    out["h1_hat"] = H_HAT[:, 0].numpy()
    out["h2_hat"] = H_HAT[:, 1].numpy()
    names = np.array([f"z{j + 1}" for j in range(D_SAE)])
    out["top_latent"] = np.where(
        Zn.max(axis=1) > 0, names[Zn.argmax(axis=1)], "none"
    )
    out.to_csv("sae_output.csv", index=False)

    with torch.no_grad():
        dec = (W_dec / W_dec.norm(dim=1, keepdim=True)).numpy()
    latents = pd.DataFrame(
        {
            "latent": names,
            "dec_h1": dec[:, 0],
            "dec_h2": dec[:, 1],
            "enc_h1": W_enc.detach().numpy()[0],
            "enc_h2": W_enc.detach().numpy()[1],
            "b_enc": b_enc.detach().numpy(),
        }
    )
    latents.to_csv("sae_latents.csv", index=False)

    print("b_dec:", b_dec.detach().numpy())
    pd.read_csv("sae_output.csv").head()
    return (out,)


@app.cell
def _(mo, out):
    # `out` is a dependency so this runs after the files are saved.
    # It reads the saved files, so the downloads match what is on disk.
    out
    mo.hstack(
        [
            mo.download(
                data=lambda: open("sae_output.csv", "rb").read(),
                filename="sae_output.csv",
                mimetype="text/csv",
                label="Download sae_output.csv",
            ),
            mo.download(
                data=lambda: open("sae_latents.csv", "rb").read(),
                filename="sae_latents.csv",
                mimetype="text/csv",
                label="Download sae_latents.csv",
            ),
        ],
        justify="start",
    )
    return


if __name__ == "__main__":
    app.run()
