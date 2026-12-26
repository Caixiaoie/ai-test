import numpy as np


def explain(model, user, item, scores, items):
    history = model.R[user]
    product = history * model.S[:, item]
    source = int(product.argmax())
    item_score, latent = (round(float(s[item]), 6) for s in scores[:2])
    dot = float(model.P[user] @ model.Q[item])
    details = dict(history=int(history.sum()), item_score=item_score, factor_score=latent,
                   dot=round(dot, 6), source=None, cosine=None)
    if product[source] > 0 and item_score > 0:
        old = items[source]
        details.update(source=old["item_id"], cosine=round(float(product[source]), 6))
        why = f'你看过{old["category"]}「{old["item_id"]}」，与本条的余弦相似度为 {product[source]:.3f}。'
    else:
        why = f'已有 {int(history.sum())} 条交互，社交模型预测内积为 {dot:.4f}。'
    return dict(**items[item], reason=why, proof=details, score=round(item_score + latent, 6))
