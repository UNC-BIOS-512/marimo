import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import torch
    import altair as alt

    torch.manual_seed(0)
    np.random.seed(0)

    N_FEATURES = 5
    N_HIDDEN = 2
    FEATURE_PROB = 0.025
    STEPS = 10_000
    BATCH = 1024
    N_ROWS = 200_000
    return (
        BATCH,
        FEATURE_PROB,
        N_FEATURES,
        N_HIDDEN,
        N_ROWS,
        STEPS,
        alt,
        np,
        pd,
        torch,
    )


@app.cell
def _(FEATURE_PROB, N_FEATURES, torch):
    def make_batch(n):
        # each feature is on with prob FEATURE_PROB; when on, its value is uniform in [0, 1]
        on = torch.rand(n, N_FEATURES) < FEATURE_PROB
        return on * torch.rand(n, N_FEATURES)

    return (make_batch,)


@app.cell
def _(BATCH, N_FEATURES, N_HIDDEN, STEPS, make_batch, torch):
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.W = torch.nn.Parameter(
                torch.randn(N_HIDDEN, N_FEATURES) * 0.5
            )
            self.b = torch.nn.Parameter(torch.zeros(N_FEATURES))

        def forward(self, x):
            h = x @ self.W.T
            return torch.relu(h @ self.W + self.b)

    model = ToyModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(STEPS):
        _x = make_batch(BATCH)
        _loss = ((_x - model(_x)) ** 2).mean()
        opt.zero_grad()
        _loss.backward()
        opt.step()

    W = model.W.detach().numpy()
    print(f"final loss: {_loss.item():.5f}")
    return W, model


@app.cell
def _(W, np):
    col_norms = np.linalg.norm(W, axis=0)
    print("column norms:", np.round(col_norms, 3))
    if (col_norms < 0.5).any():
        print("WARNING: a column norm is below 0.5. Change the seed.")
    else:
        print("OK: all column norms are >= 0.5.")
    return


@app.cell
def _(N_FEATURES, N_ROWS, W, make_batch, model, np, pd, torch):
    x = make_batch(N_ROWS)
    with torch.no_grad():
        h = x @ model.W.T

    _x_np = x.numpy()
    _n_on = (_x_np > 0).sum(axis=1)
    _names = np.array([f"x{i + 1}" for i in range(N_FEATURES)])
    _active = np.where(
        _n_on == 0,
        "none",
        np.where(_n_on == 1, _names[_x_np.argmax(axis=1)], "multiple"),
    )

    df = pd.DataFrame(h.numpy(), columns=["h1", "h2"])
    df[_names] = _x_np
    df["active"] = _active

    df.to_csv("hidden_activations.csv", index=False)
    np.savetxt("W.csv", W, delimiter=",")

    print(df["active"].value_counts())
    df.head()
    return (df,)


@app.cell
def _(mo):
    # reads the saved files, so the downloads match what is on disk
    mo.hstack(
        [
            mo.download(
                data=lambda: open("hidden_activations.csv", "rb").read(),
                filename="hidden_activations.csv",
                mimetype="text/csv",
                label="Download hidden_activations.csv",
            ),
            mo.download(
                data=lambda: open("W.csv", "rb").read(),
                filename="W.csv",
                mimetype="text/csv",
                label="Download W.csv",
            ),
        ],
        justify="start",
    )
    return


@app.cell
def _(N_FEATURES, W, alt, df, np, pd):
    _sample = df[df["active"] != "none"].sample(5000, random_state=0)
    _order = [f"x{i + 1}" for i in range(N_FEATURES)] + ["multiple"]
    _scale = alt.Scale(domain=_order, scheme="tableau10")
    _lim = float(np.abs(_sample[["h1", "h2"]].to_numpy()).max()) * 1.05
    _axis = alt.Scale(domain=[-_lim, _lim])

    _points = (
        alt.Chart(_sample)
        .mark_circle(size=12, opacity=0.9)
        .encode(
            x=alt.X("h1", scale=_axis),
            y=alt.Y("h2", scale=_axis),
            color=alt.Color("active", scale=_scale),
        )
    )

    # one line per column of W, from the origin
    _spokes = pd.DataFrame(
        {
            "active": _order[:N_FEATURES],
            "h1": W[0],
            "h2": W[1],
            "h1_0": 0.0,
            "h2_0": 0.0,
        }
    )
    _lines = (
        alt.Chart(_spokes)
        .mark_rule(strokeWidth=2)
        .encode(
            x="h1_0",
            y="h2_0",
            x2="h1",
            y2="h2",
            color=alt.Color("active", scale=_scale, legend=None),
        )
    )

    (_points + _lines).properties(width=450, height=450)
    return


@app.cell(hide_code=True)
def _(N_FEATURES, N_HIDDEN, W, alt, pd):
    # network diagram: input (5) -> hidden (2) -> output (5)
    # both weight layers come from W (the output layer uses W.T)
    _y_feat = {i: N_FEATURES - 1 - i for i in range(N_FEATURES)}
    _y_hid = {0: 2.5, 1: 1.5}

    _edges = pd.DataFrame(
        [
            {
                "x0": 0,
                "y0": _y_feat[i],
                "x1": 1,
                "y1": _y_hid[j],
                "w": float(W[j, i]),
                "layer": "input to hidden",
            }
            for i in range(N_FEATURES)
            for j in range(N_HIDDEN)
        ]
        + [
            {
                "x0": 1,
                "y0": _y_hid[j],
                "x1": 2,
                "y1": _y_feat[i],
                "w": float(W[j, i]),
                "layer": "hidden to output",
            }
            for i in range(N_FEATURES)
            for j in range(N_HIDDEN)
        ]
    )
    _edges["abs_w"] = _edges["w"].abs()

    _nodes = pd.DataFrame(
        [
            {"x": 0, "y": _y_feat[i], "label": f"x{i + 1}"}
            for i in range(N_FEATURES)
        ]
        + [
            {"x": 1, "y": _y_hid[j], "label": f"h{j + 1}"}
            for j in range(N_HIDDEN)
        ]
        + [
            {"x": 2, "y": _y_feat[i], "label": f"x̂{i + 1}"}
            for i in range(N_FEATURES)
        ]
    )

    _m = float(_edges["abs_w"].max())
    _xs = alt.Scale(domain=[-0.4, 2.4])
    _ys = alt.Scale(domain=[-0.5, 4.5])

    _lines = (
        alt.Chart(_edges)
        .mark_rule(opacity=0.8)
        .encode(
            x=alt.X("x0", scale=_xs, axis=None),
            x2="x1",
            y=alt.Y("y0", scale=_ys, axis=None),
            y2="y1",
            color=alt.Color(
                "w",
                scale=alt.Scale(scheme="redblue", domain=[-_m, _m]),
                title="weight",
            ),
            size=alt.Size(
                "abs_w", scale=alt.Scale(range=[0.5, 5]), legend=None
            ),
        )
    )
    _dots = (
        alt.Chart(_nodes)
        .mark_circle(size=900, color="white", stroke="black", strokeWidth=1.5)
        .encode(
            x=alt.X("x", scale=_xs, axis=None),
            y=alt.Y("y", scale=_ys, axis=None),
        )
    )
    _text = (
        alt.Chart(_nodes)
        .mark_text(fontSize=13)
        .encode(
            x=alt.X("x", scale=_xs),
            y=alt.Y("y", scale=_ys),
            text="label",
        )
    )

    (_lines + _dots + _text).properties(width=450, height=300).configure_view(
        stroke=None
    )
    return


if __name__ == "__main__":
    app.run()
