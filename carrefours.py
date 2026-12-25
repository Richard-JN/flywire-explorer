"""
Les carrefours du cerveau : le connectome vu comme un réseau de transport.

Origines  : des neurones sensoriels (vue, odorat, toucher et ouïe, goût, humidité et
            température) et des neurones qui remontent du corps.
Destinations : les neurones descendants et moteurs, qui commandent le corps.

Pour chaque paire origine → destination, on prend le plus court chemin (le moins de
synapses à franchir, en ne gardant que les connexions d'au moins 5 synapses), comme une
matrice origine-destination en génie des transports. La « part du trafic » d'un neurone est
la part de ces plus courts chemins qui passent par lui (centralité d'intermédiarité de
Brandes, restreinte aux origines et destinations, calculée sur un échantillon d'origines).

Ensuite on « ferme » les carrefours les plus chargés, puis autant de neurones pris au hasard,
et on mesure combien de paires restent reliées et combien d'étapes il faut en moyenne.
"""
from __future__ import annotations

import time

import numpy as np

SENS = [
    ("vue", "Vue", lambda n: (n.super_class == "sensory") & (n.cell_class == "visual")),
    ("odorat", "Odorat", lambda n: (n.super_class == "sensory") & (n.cell_class == "olfactory")),
    ("toucher", "Toucher et ouïe", lambda n: (n.super_class == "sensory") & (n.cell_class == "mechanosensory")),
    ("gout", "Goût", lambda n: n.cell_class == "gustatory"),
    ("climat", "Humidité et température",
     lambda n: (n.super_class == "sensory") & n.cell_class.isin(["hygrosensory", "thermosensory"])),
    ("corps", "Signaux du corps", lambda n: n.super_class.isin(["ascending", "sensory_ascending"])
     & (n.cell_class == "AN")),
]
NIVEAUX = [0, 10, 25, 50, 100, 250, 500, 1000, 2000]


def _graphe(c, seuil: int, retires: np.ndarray | None = None):
    import igraph as ig
    a = c.a[c.a.syn >= seuil]
    pre, post = a.pre.values, a.post.values
    if retires is not None and len(retires):
        garde = np.ones(c.N, dtype=bool)
        garde[retires] = False
        m = garde[pre] & garde[post]
        pre, post = pre[m], post[m]
    return ig.Graph(n=c.N, edges=np.column_stack([pre, post]), directed=True)


def _mesure(G, sources, cibles):
    d = np.array(G.distances(source=sources.tolist(), target=cibles.tolist(), mode="out"), dtype=float)
    ok = np.isfinite(d)
    return float(ok.mean()), float(d[ok].mean()) if ok.any() else float("nan")


def analyser(c, n_par_sens: int = 300, seuil: int = 5, graine: int = 0, robustesse: bool = True,
             progres: bool = True) -> dict:
    t0 = time.time()
    n = c.n.fillna({"super_class": "", "cell_class": ""})
    rng = np.random.default_rng(graine)
    cibles = np.flatnonzero(n.super_class.isin(["descending", "motor"]).to_numpy())
    G = _graphe(c, seuil)
    exclus = np.zeros(c.N, dtype=bool)
    exclus[cibles] = True
    parts, sources_par_sens, resume = {}, {}, []
    for cle, nom, filtre in SENS:
        tous = np.flatnonzero(filtre(n).fillna(False).to_numpy())
        exclus[tous] = True
        src = np.sort(rng.choice(tous, size=min(n_par_sens, len(tous)), replace=False))
        sources_par_sens[cle] = src
        b = np.array(G.betweenness(directed=True, sources=src.tolist(), targets=cibles.tolist()))
        frac, etapes = _mesure(G, src, cibles)
        paires = frac * len(src) * len(cibles)
        parts[cle] = b / max(paires, 1.0)  # part des plus courts chemins qui passent par chaque neurone
        resume.append({"cle": cle, "nom": nom, "neurones": int(len(tous)), "echantillon": int(len(src)),
                       "relies": round(100 * frac, 1), "etapes": round(etapes, 2)})
        if progres:
            print(f"  {nom:<24} {len(src):>4} origines · {100 * frac:5.1f} % des paires reliées · "
                  f"{etapes:.2f} étapes en moyenne ({time.time() - t0:.0f} s)")
    # score global : moyenne des parts sur les sens (chaque sens pèse autant)
    score = np.mean([parts[k] for k, _, _ in SENS], axis=0)
    score[exclus] = 0.0  # on garde les carrefours intermédiaires (ni origine ni destination)
    ordre = np.argsort(-score)
    res = {"seuil": seuil, "cibles": int(len(cibles)), "sens": resume, "score": score,
           "parts": parts, "ordre": ordre}

    if robustesse:
        src_eval = np.concatenate([s[:100] for s in sources_par_sens.values()])
        candidats = np.flatnonzero(~exclus)
        courbes = {"carrefours": [], "hasard": []}
        for k in NIVEAUX:
            for mode in ("carrefours", "hasard"):
                retires = ordre[:k] if mode == "carrefours" else rng.choice(candidats, size=k, replace=False)
                frac, etapes = _mesure(_graphe(c, seuil, retires), src_eval, cibles)
                courbes[mode].append({"k": k, "relies": round(100 * frac, 1), "etapes": round(etapes, 2)})
            if progres:
                ca, ha = courbes["carrefours"][-1], courbes["hasard"][-1]
                print(f"  {k:>5} fermés : carrefours {ca['relies']:5.1f} % reliées ({ca['etapes']:.2f} ét.)"
                      f" · hasard {ha['relies']:5.1f} % ({ha['etapes']:.2f} ét.)")
        res["robustesse"] = courbes
    return res


def cmd_carrefours(args, charger) -> None:
    try:
        import igraph  # noqa: F401
    except ImportError:
        raise SystemExit("Erreur : cette commande a besoin d'igraph.  pip install igraph")
    c = charger(args)
    print(f"Carrefours entre les sens et les neurones de sortie (connexions ≥ {args.seuil} synapses)")
    r = analyser(c, args.origines, args.seuil, args.graine, robustesse=not args.sans_robustesse)
    print(f"\nLes {args.top} carrefours les plus chargés (part des plus courts chemins, moyenne des sens) :")
    print(f"{'part':>7}  {'classe':<18} neurone")
    for i in r["ordre"][:args.top]:
        print(f"{100 * r['score'][i]:6.2f} %  {str(c.n.super_class.iloc[i]):<18} {c.decrire(i)}")
    print("\n(Les fermetures retirent des neurones sans recalculer le classement entre deux étapes.)")
