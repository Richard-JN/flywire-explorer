"""
Prépare les données de la page web (page/data/*.json) à partir du connectome et de
simulations. Appelé par :  python flywire_explorer.py exporter-page
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["optic", "central", "sensory", "visual_projection", "ascending", "descending",
           "sensory_ascending", "visual_centrifugal", "motor", "endocrine"]
NOMS_CLASSES = {
    "optic": "Lobes optiques", "central": "Cerveau central", "sensory": "Sensoriels",
    "visual_projection": "Projection visuelle", "ascending": "Ascendants (du corps)",
    "descending": "Descendants (vers le corps)", "sensory_ascending": "Sensoriels ascendants",
    "visual_centrifugal": "Centrifuges visuels", "motor": "Moteurs", "endocrine": "Endocrines",
}
NT_COURT = {"acetylcholine": "ACh", "glutamate": "Glu", "gaba": "GABA", "dopamine": "DA",
            "serotonin": "5-HT", "octopamine": "OA", "histamine": "HA", "tyramine": "TA"}

# Neurones vedettes de la page : (étiquette affichée, argument de résolution, côté, explication)
VEDETTES = [
    ("MN9 (trompe)", "720575940660219265", None,
     "Neurone moteur qui fait sortir la trompe pour manger (identifiant utilisé par Shiu et al.)."),
    ("DNp01, fibre géante", "DNp01", "right",
     "Le neurone de la fuite : il déclenche le saut quand une ombre fonce sur la mouche."),
    ("Récepteurs du sucre", "sugar", "right",
     "Neurones gustatifs du bout de la trompe (labelle) qui détectent le sucre."),
    ("APL", "APL", "right",
     "Un seul neurone géant qui freine tout le corps pédonculé (mémoire des odeurs)."),
    ("LPLC2", "LPLC2", "right",
     "Détecteurs d'objets qui grossissent vite (une menace qui approche)."),
]

SCENARIOS = [
    dict(id="sucre", titre="Goûter du sucre",
         texte="On stimule les 24 récepteurs du sucre du côté droit à 150 Hz.",
         stim=["sugar", "sugar/low_salt"], cote="right", freq=150.0),
    dict(id="sucre-amer", titre="Sucre + amer",
         texte="Même stimulation du sucre, plus les 21 récepteurs de l'amertume du côté droit à 150 Hz.",
         stim=["sugar", "sugar/low_salt"], cote="right", freq=150.0,
         stim2=["bitter"], freq2=150.0),
    dict(id="menace", titre="Une ombre qui approche",
         texte="On stimule les détecteurs de menace LPLC2 et LC4 du côté droit à 100 Hz.",
         stim=["LPLC2", "LC4"], cote="right", freq=100.0),
]


def um(df: pd.DataFrame) -> np.ndarray:
    """Coordonnées FlyWire (voxels 4×4×40 nm) en micromètres, centrées et y vers le haut."""
    x = df.pos_x.to_numpy(float) * 0.004
    y = df.pos_y.to_numpy(float) * 0.004
    z = df.pos_z.to_numpy(float) * 0.040
    return np.stack([x - 520.0, -(y - 250.0), z - 150.0], axis=1)


def ecrire(chemin: Path, obj) -> None:
    chemin.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  {chemin.name}: {chemin.stat().st_size / 1024:.0f} Ko")


def exporter(c, sortie: Path, simuler, partenaires, args) -> None:
    d = sortie / "data"
    d.mkdir(parents=True, exist_ok=True)
    n = c.n
    ok = n.pos_x.notna().to_numpy()
    xyz = np.zeros((c.N, 3))
    xyz[ok] = um(n[ok])
    cls = n.super_class.fillna("").to_numpy(dtype=object)
    code = np.array([CLASSES.index(k) if k in CLASSES else len(CLASSES) for k in cls], dtype=np.int16)

    # 1. Nuage de points du cerveau : un échantillon reproductible de 45 000 neurones
    rng = np.random.default_rng(783)
    cand = np.flatnonzero(ok)
    ech = np.sort(rng.choice(cand, size=min(45000, len(cand)), replace=False))
    a = c.a
    stats = {
        "neurones": int(c.N), "paires": int(len(a)), "paires5": int((a.syn >= 5).sum()),
        "synapses": int(a.syn.sum()),
        "classes": [{"id": k, "nom": NOMS_CLASSES[k], "n": int((cls == k).sum())} for k in CLASSES],
        "nt": [{"nt": NT_COURT.get(k, k), "n": int(v)}
               for k, v in n.nt.fillna("inconnu").value_counts().items()],
    }
    ecrire(d / "cerveau.json", {
        "classes": [NOMS_CLASSES[k] for k in CLASSES] + ["Autre"],
        "pts": np.round(xyz[ech]).astype(int).ravel().tolist(),
        "cls": code[ech].tolist(), "stats": stats,
    })

    # 2. Neurones vedettes : fiche, partenaires par type, positions des partenaires
    vedettes = []
    for nom, arg, cote, expl in VEDETTES:
        idx, _ = c.resoudre(arg, cote)
        ent = partenaires(c, idx, "entrees", 5, True).head(12)
        sor = partenaires(c, idx, "sorties", 5, True).head(12)

        def pos_part(sens):
            cle, autre = ("post", "pre") if sens == "entrees" else ("pre", "post")
            sel = a[np.isin(a[cle].values, idx) & (a.syn.values >= 5)]
            g = sel.groupby(autre).syn.sum().sort_values(ascending=False).head(150)
            j = g.index.to_numpy()
            j_ok = j[ok[j]]
            return [[*np.round(xyz[k]).astype(int).tolist(), int(g[k])] for k in j_ok]

        r = n.iloc[idx[0]]
        vedettes.append({
            "nom": nom, "explication": expl, "n": int(len(idx)),
            "type": str(c.etiquette[idx[0]]), "classe": NOMS_CLASSES.get(str(r.super_class), str(r.super_class)),
            "nt": NT_COURT.get(str(r.nt), "?"),
            "id": str(r.root_id) if len(idx) == 1 else None,
            "pos": [np.round(xyz[k]).astype(int).tolist() for k in idx if ok[k]],
            "entrees": [{"t": str(x.partenaire), "s": int(x.synapses), "n": int(x.neurones), "nt": x.nt}
                        for x in ent.itertuples()],
            "sorties": [{"t": str(x.partenaire), "s": int(x.synapses), "n": int(x.neurones), "nt": x.nt}
                        for x in sor.itertuples()],
            "pe": pos_part("entrees"), "ps": pos_part("sorties"),
        })
    ecrire(d / "vedettes.json", vedettes)

    # 3. Simulations
    # neurones de sortie suivis, côté droit (le côté stimulé)
    mn9 = c.index.get_indexer([720575940660219265])
    assert (mn9 >= 0).all(), "MN9 introuvable"
    dnp01 = c.resoudre("DNp01", "right")[0]
    sims = []
    for sc in SCENARIOS:
        t0 = time.time()
        stim = np.unique(np.concatenate([c.resoudre(s, sc["cote"])[0] for s in sc["stim"]]))
        stim2 = (np.unique(np.concatenate([c.resoudre(s, sc["cote"])[0] for s in sc["stim2"]]))
                 if sc.get("stim2") else None)
        taux, pointes = simuler(c, stim, sc["freq"], 1000.0, args.essais, stim2=stim2,
                                freq2=sc.get("freq2", 0.0), graine=1, raster=np.arange(c.N),
                                progres=False)
        p = np.array(pointes, dtype=float).reshape(-1, 3)
        actifs = np.flatnonzero(taux > 0)
        # latence de la 1re impulsion (moyenne sur les essais où le neurone a tiré)
        lat = {}
        if len(p):
            dfp = pd.DataFrame(p, columns=["e", "k", "t"])
            lat = dfp.groupby(["k", "e"]).t.min().groupby("k").mean().to_dict()
        stimules = set(stim.tolist()) | (set(stim2.tolist()) if stim2 is not None else set())
        ordre = [i for i in actifs[np.argsort(-taux[actifs])]]
        top = [i for i in ordre if i not in stimules][:25]
        # raster : essai 0, les 40 neurones non stimulés les plus actifs + 8 stimulés
        ras_ids = [i for i in ordre if i in stimules][:8] + top[:32]
        pos_r = {k: j for j, k in enumerate(ras_ids)}
        raster = [[pos_r[int(k)], round(t, 1)] for e, k, t in p if e == 0 and int(k) in pos_r]
        sims.append({
            "id": sc["id"], "titre": sc["titre"], "texte": sc["texte"],
            "n_stim": len(stimules), "n_actifs": int(len(actifs)),
            "mn9": round(float(taux[mn9].mean()), 1),
            "dnp01": round(float(taux[dnp01].mean()), 1),
            "actifs": [[*np.round(xyz[i]).astype(int).tolist(), round(float(taux[i]), 1),
                        round(float(lat.get(i, 999)), 1), int(i in stimules)]
                       for i in actifs if ok[i]],
            "top": [{"t": c.decrire(i), "c": NOMS_CLASSES.get(str(n.super_class.iloc[i]), "?"),
                     "hz": round(float(taux[i]), 1)} for i in top],
            "raster": raster,
            "raster_noms": [str(c.etiquette[i]) + (" (stimulé)" if i in stimules else "") for i in ras_ids],
        })
        print(f"  scénario {sc['id']} : {len(actifs)} neurones actifs, MN9 {sims[-1]['mn9']} Hz, "
              f"DNp01 {sims[-1]['dnp01']} Hz ({time.time() - t0:.0f} s)")

    # 4. Pourquoi corriger les signes : activité totale au fil du temps (1 essai, 200 ms)
    sc = SCENARIOS[0]
    stim = np.unique(np.concatenate([c.resoudre(s, sc["cote"])[0] for s in sc["stim"]]))
    courbes = {}
    for signes in ["shiu", "corriges"]:
        _, pts = simuler(c, stim, 150.0, 200.0, 1, graine=1, raster=np.arange(c.N), progres=False,
                         signes=signes)
        t = np.array([x[2] for x in pts])
        k = np.array([x[1] for x in pts])
        bins = np.arange(0, 205, 5)
        courbes[signes] = [int(len(np.unique(k[(t >= b) & (t < b + 5)]))) for b in bins[:-1]]
    ecrire(d / "simulations.json", {"scenarios": sims, "signes": courbes, "pas_ms": 5})
    try:
        import igraph  # noqa: F401
        exporter_carrefours(c, sortie)
    except ImportError:
        print("  (igraph absent : section des carrefours non régénérée)")
    print(f"Données de la page écrites dans {d}")


def exporter_carrefours(c, sortie: Path, n_par_sens: int = 300) -> None:
    """Écrit data/carrefours.json : carrefours les plus chargés, par sens, et résistance."""
    import carrefours
    d = Path(sortie) / "data"
    d.mkdir(parents=True, exist_ok=True)
    n = c.n
    ok = n.pos_x.notna().to_numpy()
    xyz = np.zeros((c.N, 3))
    xyz[ok] = um(n[ok])
    r = carrefours.analyser(c, n_par_sens=n_par_sens, progres=True)
    score, exclus = r["score"], r["score"] == 0

    def fiche(i, part):
        return {"t": c.decrire(i).split(" #")[0], "id": str(n.root_id.iloc[i]),
                "c": NOMS_CLASSES.get(str(n.super_class.iloc[i]), "?"),
                "p": round(100 * float(part), 2), "xyz": np.round(xyz[i]).astype(int).tolist()}

    par_sens = []
    for s in r["sens"]:
        part = r["parts"][s["cle"]].copy()
        part[exclus] = 0
        top = np.argsort(-part)[:10]
        par_sens.append({**s, "top": [fiche(i, part[i]) for i in top if ok[i]]})
    top = [i for i in r["ordre"][:400] if ok[i]]
    ecrire(d / "carrefours.json", {
        "seuil": r["seuil"], "cibles": r["cibles"],
        "top": [fiche(i, score[i]) for i in top[:30]],
        "nuage": [[*np.round(xyz[i]).astype(int).tolist(), round(100 * float(score[i]), 3)] for i in top],
        "sens": par_sens, "robustesse": r["robustesse"],
    })
