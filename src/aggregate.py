import torch


def decide(p_new, Ps, n_train, strategy="max", tau=0.5, tau_bad=0.9):
    """
    One image.
    p_new: [k]    each classifier's probability of "new"
    Ps:    [k, C] each classifier's probabilities mapped to global class ids
    Returns a global class id, NEW (= n_train) or BAD (= n_train + 1).
    """
    NEW, BAD = n_train, n_train + 1
    k = p_new.numel()

    known = [i for i in range(k) if p_new[i] < tau]   # classifiers that accept the image

    match len(known):

        # every classifier says "new"
        case 0:
            if p_new.mean() > tau_bad:
                return BAD
            return NEW

        # exactly one classifier knows it -> take its class
        case 1:
            return int(Ps[known[0]].argmax())

        # two or more classifiers know it
        case _:
            preds = {int(Ps[i].argmax()) for i in known}

            if len(preds) == 1:                        # 3a: they agree
                return preds.pop()

            match strategy:                            # 3b: they disagree
                case "max":
                    return int(Ps[known].max(0).values.argmax())
                case "mean":
                    S = Ps[known]
                    return int((S.sum(0) / (S > 0).sum(0).clamp(min=1)).argmax())
                case "reject":
                    return NEW
                case _:
                    raise ValueError(f"unknown strategy {strategy}")


def aggregate(logits_list, slices, n_train, strategy="max", tau=0.5, tau_bad=0.9):
    p_new, Ps = [], []
    for logits, (s, e) in zip(logits_list, slices):
        p = logits.softmax(1)
        P = torch.zeros(p.size(0), n_train)
        P[:, [c for c in range(n_train) if not (s <= c < e)]] = p[:, :-1]
        p_new.append(p[:, -1])
        Ps.append(P)
    p_new, Ps = torch.stack(p_new, 1), torch.stack(Ps, 0)    # [n,k], [k,n,C]

    pred = torch.tensor([decide(p_new[j], Ps[:, j], n_train, strategy, tau, tau_bad)
                         for j in range(p_new.size(0))])
    return pred, p_new.mean(1)       # prediction