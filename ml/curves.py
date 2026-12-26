from ml.data import OUT


def draw(grid, chosen, key, caption):
    """One trace per run. Emphasize the selected configuration."""
    end = max(len(x[key]) for x in grid) - 1
    vals = [v for x in grid for v in x[key]]
    low, high = min(vals), max(vals)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="680" height="320" viewBox="0 0 680 320">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial,sans-serif" fill="#172c48" font-size="14">',
           f'<text x="60" y="27" font-size="17" font-weight="bold">{caption}</text>']
    for i in range(5):
        h = 54 + i*53
        svg.extend([f'<path d="M60 {h} H655" stroke="#d8e3e6"/>',
                    f'<text x="5" y="{h+5}">{high-(high-low)*i/4:.2f}</text>',
                    f'<text x="{60+148*i}" y="291" text-anchor="middle">{round(end*i/4)+(key=="sse")}</text>'])
    for r in sorted(grid, key=lambda row: row == chosen):
        color, width = ("#03796a", 3.5) if r == chosen else ("#adbed2", 1.2)
        pts = " ".join(f"{60+592*i/end:.1f},{54+212*(high-v)/(high-low):.2f}" for i, v in enumerate(r[key]))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}"/>')
    svg.append('<text x="330" y="314">Iteration</text></g></svg>')
    (OUT / (key+".svg")).write_text("\n".join(svg), encoding="utf8")


def charts():
    import json
    def read(name):
        return json.loads((OUT / (name + ".json")).read_text(encoding="utf8"))
    grid, cfg = read("lr_grid"), read("supervised")["chosen"]
    pick = next(g for g in grid if all(g[k] == v for k, v in cfg.items()))
    draw(grid, pick, "loss", "LR loss    " + "    ".join(f"{k} = {v}" for k, v in cfg.items()))
    pick = read("cluster")["selected"]
    draw(read("cluster_grid"), pick, "sse", f'K-Means SSE    k = {pick["k"]}    seed = {pick["seed"]}')


if __name__ == "__main__":
    charts()
